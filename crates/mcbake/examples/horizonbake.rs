//! Time and size the horizon ring at a few extents, so its default is chosen
//! from a measurement rather than a guess.
//!
//!     cargo run --release -p mcbake --example horizonbake -- worlds/alpha

use mcbake::horizon;

fn main() -> anyhow::Result<()> {
    let save = std::env::args().nth(1).unwrap_or_else(|| "worlds/alpha".into());
    let path = std::path::Path::new(&save);
    let assets = mcassets::Assets::load(
        std::path::Path::new("assets/generated"),
        mcassets::DEFAULT_VERSION,
        None,
        0,
    )?;

    println!("{:>7}  {:>6}  {:>8}  {:>10}  {:>9}  {:>8}", "extent", "cells", "bake", "resolved", "buffer", "max y");
    for extent in [4096u32, 8192, 16384] {
        let t = std::time::Instant::now();
        let f = horizon::bake_horizon(path, [0, 0], extent, 4, &assets)?;
        let secs = t.elapsed().as_secs_f32();
        let words = f.to_words().len();
        println!(
            "{extent:>7}  {:>6}  {secs:>7.2}s  {:>9.1}%  {:>7.1}M  {:>8.0}",
            f.dims,
            100.0 * f.resolved() as f32 / f.cells() as f32,
            words as f32 * 4.0 / (1024.0 * 1024.0),
            f.max_y(),
        );
    }
    Ok(())
}
