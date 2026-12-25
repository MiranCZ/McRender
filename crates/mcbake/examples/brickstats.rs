//! Measure the real 8^3 brick occupancy of Minecraft terrain, to check M1's
//! memory plan before the traversal kernel is written against it.
//!
//! The plan's ~451 MiB budget for a 2048x384x2048 window came from estimated
//! occupancy. This measures it, and reports how much the Y range -- the biggest
//! single lever -- actually buys.
//!
//!     cargo run --release -p mcbake --example brickstats -- worlds/alpha

use mcbake::{bake_window, VoxelGrid};

const B: u32 = 8; // brick edge

struct Counts {
    empty: u64,
    uniform: u64,
    mixed: u64,
    /// Occupied voxels inside mixed bricks: what the popcount-compacted array stores.
    mixed_voxels: u64,
    /// Of those, the ones with at least one air face-neighbour. A camera outside
    /// the terrain can never see a fully-enclosed voxel, so the rest is dead
    /// weight for a scenery renderer.
    shell_voxels: u64,
    /// Distinct materials per mixed brick, summed -- drives the local-palette win.
    palette_sum: u64,
    palette_max: usize,
}

fn analyse(grid: &VoxelGrid) -> Counts {
    let nb = [
        grid.dims[0].div_ceil(B),
        grid.dims[1].div_ceil(B),
        grid.dims[2].div_ceil(B),
    ];
    let mut c = Counts {
        empty: 0, uniform: 0, mixed: 0, mixed_voxels: 0,
        shell_voxels: 0, palette_sum: 0, palette_max: 0,
    };
    let solid = |x: i64, y: i64, z: i64| -> bool {
        if x < 0 || y < 0 || z < 0 {
            return false;
        }
        let (x, y, z) = (x as u32, y as u32, z as u32);
        if x >= grid.dims[0] || y >= grid.dims[1] || z >= grid.dims[2] {
            return false;
        }
        grid.get(x, y, z) != 0
    };

    for by in 0..nb[1] {
        for bz in 0..nb[2] {
            for bx in 0..nb[0] {
                let mut first: Option<u16> = None;
                let mut uniform = true;
                let mut occupied = 0u64;
                let mut shell = 0u64;
                let mut mats = std::collections::HashSet::new();

                for y in 0..B {
                    for z in 0..B {
                        for x in 0..B {
                            let (wx, wy, wz) = (bx * B + x, by * B + y, bz * B + z);
                            if wx >= grid.dims[0] || wy >= grid.dims[1] || wz >= grid.dims[2] {
                                continue;
                            }
                            let v = grid.get(wx, wy, wz);
                            if v != 0 {
                                occupied += 1;
                                mats.insert(v);
                                let (ix, iy, iz) = (wx as i64, wy as i64, wz as i64);
                                let enclosed = solid(ix - 1, iy, iz)
                                    && solid(ix + 1, iy, iz)
                                    && solid(ix, iy - 1, iz)
                                    && solid(ix, iy + 1, iz)
                                    && solid(ix, iy, iz - 1)
                                    && solid(ix, iy, iz + 1);
                                if !enclosed {
                                    shell += 1;
                                }
                            }
                            match first {
                                None => first = Some(v),
                                Some(f) if f != v => uniform = false,
                                _ => {}
                            }
                        }
                    }
                }

                match (occupied, uniform) {
                    (0, _) => c.empty += 1,
                    // A brick of one material, air or not, needs no storage:
                    // the id goes in the top-level index.
                    (_, true) => c.uniform += 1,
                    _ => {
                        c.mixed += 1;
                        c.mixed_voxels += occupied;
                        c.shell_voxels += shell;
                        c.palette_sum += mats.len() as u64;
                        c.palette_max = c.palette_max.max(mats.len());
                    }
                }
            }
        }
    }
    c
}

fn report(label: &str, grid: &VoxelGrid, c: &Counts) {
    let total = c.empty + c.uniform + c.mixed;
    let mib = |b: u64| b as f64 / (1024.0 * 1024.0);

    // Plan's scheme: 64-byte occupancy mask + popcount-compacted u16 materials,
    // for mixed bricks only. Plus one u32 of top-level index per brick slot.
    let brick_bytes = c.mixed * 64 + c.mixed_voxels * 2;
    let index_bytes = total * 4;
    // Dense occupancy pyramid: 1 bit per voxel plus ~1/7 for the upper levels.
    let voxels = grid.dims[0] as u64 * grid.dims[1] as u64 * grid.dims[2] as u64;
    let pyramid_bytes = voxels / 8 * 8 / 7;

    println!(
        "\n{label}  ({}x{}x{}, {:.2}e9 voxels)",
        grid.dims[0], grid.dims[1], grid.dims[2], voxels as f64 / 1e9
    );
    println!(
        "  bricks  {total:>9}   empty {:>5.1}%   uniform {:>5.1}%   mixed {:>5.1}%",
        100.0 * c.empty as f64 / total as f64,
        100.0 * c.uniform as f64 / total as f64,
        100.0 * c.mixed as f64 / total as f64,
    );
    println!(
        "  mixed bricks avg fill {:.0}%  ({} occupied voxels)",
        100.0 * c.mixed_voxels as f64 / (c.mixed.max(1) * 512) as f64,
        c.mixed_voxels
    );
    println!(
        "  memory  bricks {:>7.1} MiB + index {:>6.1} MiB + pyramid {:>6.1} MiB = {:>7.1} MiB",
        mib(brick_bytes),
        mib(index_bytes),
        mib(pyramid_bytes),
        mib(brick_bytes + index_bytes + pyramid_bytes)
    );
    println!(
        "  dense equivalent {:.1} MiB  ->  {:.1}x saving",
        mib(voxels * 2),
        voxels as f64 * 2.0 / (brick_bytes + index_bytes + pyramid_bytes) as f64
    );

    // Extrapolate to M1's target: brick/material cost scales with area, the
    // pyramid is dense so it scales with volume.
    let scale = (2048.0 / grid.dims[0] as f64) * (2048.0 / grid.dims[2] as f64);
    let proj_pyramid = 2048u64 * grid.dims[1] as u64 * 2048 / 8 * 8 / 7;
    let proj = (brick_bytes + index_bytes) as f64 * scale + proj_pyramid as f64;
    // What the two candidate optimisations would actually buy.
    let avg_pal = c.palette_sum as f64 / c.mixed.max(1) as f64;
    let shell_frac = c.shell_voxels as f64 / c.mixed_voxels.max(1) as f64;
    let shell_bytes = c.mixed * 64 + c.shell_voxels * 2;
    // 4 bits/voxel + a 16-entry local palette, for shell voxels only.
    let both_bytes = c.mixed * 64 + c.mixed * 32 + c.shell_voxels / 2;
    println!(
        "  visible shell {:.1}% of occupied   avg {:.1} materials/brick (max {})",
        100.0 * shell_frac, avg_pal, c.palette_max
    );
    println!(
        "  shell-only {:.1} MiB   shell + 4-bit local palette {:.1} MiB",
        mib(shell_bytes + index_bytes + pyramid_bytes),
        mib(both_bytes + index_bytes + pyramid_bytes)
    );
    let proj_both = (both_bytes + index_bytes) as f64
        * ((2048.0 / grid.dims[0] as f64) * (2048.0 / grid.dims[2] as f64))
        + (2048u64 * grid.dims[1] as u64 * 2048 / 8 * 8 / 7) as f64;
    println!(
        "  projected at 2048x{}x2048: {:.0} MiB  ({:.1}% of the 5.5 GiB budget)",
        grid.dims[1],
        mib(proj as u64),
        100.0 * proj / (5.5 * 1024.0 * 1024.0 * 1024.0)
    );
    println!(
        "  projected with both optimisations: {:.0} MiB  ({:.1}% of budget)",
        mib(proj_both as u64),
        100.0 * proj_both / (5.5 * 1024.0 * 1024.0 * 1024.0)
    );
}

fn main() -> anyhow::Result<()> {
    let save = std::env::args().nth(1).unwrap_or_else(|| "worlds/alpha".into());
    let path = std::path::Path::new(&save);
    let center = [264, -120];
    let assets = mcassets::Assets::load(
        std::path::Path::new("assets/generated"),
        mcassets::DEFAULT_VERSION,
        None,
        0,
    )?;

    // The Y range is the biggest lever: everything below the surface is solid
    // rock that a scenery shot never sees.
    for (label, y) in [
        ("plan default    ", (-64, 200)),
        ("surface band    ", (40, 200)),
    ] {
        let (grid, _) = bake_window(path, center, 512, y, &assets)?;
        let c = analyse(&grid);
        report(&format!("{label} y {}..{}", y.0, y.1), &grid, &c);
    }
    Ok(())
}
