//! Generate one window twice and say which blocks came out different.
//!
//! `scenic` promises that a seed reproduces its picture, and the generator
//! underneath has more than one way to break that. This is the instrument for
//! finding out which: the counts are per material, so the culprit feature is
//! usually obvious from the list.
//!
//!     cargo run --release -p mcpumpkin --example determinism -- [seed] [extent] [x,z]

use anyhow::Result;
use std::collections::HashMap;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let seed: i64 = args.next().map_or(Ok(777), |s| s.parse())?;
    let extent: u32 = args.next().map_or(Ok(256), |s| s.parse())?;
    let center = match args.next() {
        Some(s) => {
            let (x, z) = s.split_once(',').ok_or_else(|| anyhow::anyhow!("centre is x,z"))?;
            [x.parse()?, z.parse()?]
        }
        None => [0, 0],
    };
    let assets = mcassets::Assets::load(
        std::path::Path::new("assets/generated"),
        mcassets::DEFAULT_VERSION,
        None,
        0,
    )?;
    let names: HashMap<u16, String> = assets
        .block_names()
        .map(|n| (assets.material_for(n, &HashMap::new()), n.to_string()))
        .collect();
    let name = |m: u16| names.get(&m).cloned().unwrap_or_else(|| format!("material {m}"));

    let bake = || mcpumpkin::World::new(seed).window(center, extent, (-64, 320), &assets, &|_, _| {});
    let (a, b) = (bake(), bake());

    // Comparable between processes, which is where a thread schedule or a
    // per-process hash seed would show even if two bakes in one process agree.
    let print = a.data.iter().chain(&a.biomes).fold(0xcbf2_9ce4_8422_2325u64, |h, &v| {
        (h ^ v as u64).wrapping_mul(0x100_0000_01b3)
    });
    let solid = a.data.iter().filter(|&&m| m != mcassets::AIR).count();
    println!("fingerprint {print:016x}, {:.1}% occupied", 100.0 * solid as f64 / a.data.len() as f64);

    let mut pairs: HashMap<(u16, u16), (usize, [i32; 3])> = HashMap::new();
    let [w, _, d] = a.dims;
    for y in 0..a.dims[1] {
        for z in 0..d {
            for x in 0..w {
                let i = mcbake::VoxelGrid::index(a.dims, x, y, z);
                if a.data[i] != b.data[i] {
                    let at = [a.min[0] + x as i32, a.min[1] + y as i32, a.min[2] + z as i32];
                    pairs.entry((a.data[i], b.data[i])).or_insert((0, at)).0 += 1;
                }
            }
        }
    }
    let mut rows: Vec<_> = pairs.into_iter().collect();
    rows.sort_by_key(|r| std::cmp::Reverse(r.1 .0));
    let total: usize = rows.iter().map(|r| r.1 .0).sum();
    let biomes = a.biomes.iter().zip(&b.biomes).filter(|(x, y)| x != y).count();
    println!("seed {seed}, {extent} blocks around {},{}: {total} voxels and {biomes} biome cells differ", center[0], center[1]);
    for ((x, y), (n, at)) in rows.iter().take(30) {
        println!("  {n:6}  {} -> {}  e.g. {at:?}", name(*x), name(*y));
    }
    Ok(())
}
