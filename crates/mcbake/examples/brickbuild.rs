//! Build the real sparse brick volume and report what it costs, versus the
//! dense grid it replaces and the plan's estimate.
//!
//!     cargo run --release -p mcbake --example brickbuild -- worlds/alpha

use mcbake::{bake_window, brick::BrickVolume};

fn main() -> anyhow::Result<()> {
    let save = std::env::args().nth(1).unwrap_or_else(|| "worlds/alpha".into());
    let path = std::path::Path::new(&save);
    let mib = |b: usize| b as f64 / (1024.0 * 1024.0);
    let assets = mcassets::Assets::load(
        std::path::Path::new("assets/generated"),
        mcassets::DEFAULT_VERSION,
        None,
        0,
    )?;

    for extent in [512u32, 1024, 2048] {
        let t = std::time::Instant::now();
        let (grid, _) = bake_window(path, [-488, -232], extent, (-64, 200), &assets)?;
        let bake_s = t.elapsed().as_secs_f32();

        let t = std::time::Instant::now();
        let (vol, st) = BrickVolume::build(&grid, &assets.occluders(), &assets.water_mask(), &assets.emissive_mask());
        let build_s = t.elapsed().as_secs_f32();

        println!(
            "\n{extent}x{}x{extent}   bake {bake_s:.2}s  brick build {build_s:.2}s",
            grid.dims[1]
        );
        println!(
            "  solid {:.1}M   shell {:.1}M ({:.1}%)   bricks stored {}/{} ({:.1}%)",
            st.solid_voxels as f64 / 1e6,
            st.shell_voxels as f64 / 1e6,
            100.0 * st.shell_voxels as f64 / st.solid_voxels.max(1) as f64,
            st.bricks_stored,
            st.bricks_total,
            100.0 * st.bricks_stored as f64 / st.bricks_total as f64,
        );
        println!(
            "  pool {:.1} MiB + index {:.1} MiB = {:.1} MiB",
            mib(vol.pool.len() * 4),
            mib(vol.index.len() * 4),
            mib(st.bytes),
        );
        println!(
            "  dense was {:.1} MiB  ->  {:.1}x smaller   ({:.2}% of a 5.5 GiB budget)",
            mib(grid.bytes()),
            grid.bytes() as f64 / st.bytes as f64,
            100.0 * st.bytes as f64 / (5.5 * 1024.0 * 1024.0 * 1024.0),
        );
    }
    Ok(())
}
