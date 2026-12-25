//! Find a scenic window from the heightmaps a save already carries.
//!
//! A mediocre location under a great renderer loses to a great location under a
//! mediocre one, so this is high leverage for its size. It complements the
//! viewer's map: scout picks which window to bake, the map moves within one.
//!
//! Needs no asset tables and no jar -- a survey classifies terrain from
//! heightmaps alone, so this runs on a fresh checkout.
//!
//!     cargo run --release -p mcbake --example scout -- worlds/alpha

use mcbake::{survey, BakeOptions, Phase};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Prints a line per completed tenth, so a survey of a large save shows progress
/// without a line per region.
struct Ticker {
    last: AtomicUsize,
}

impl mcbake::BakeSink for Ticker {
    fn at(&self, phase: Phase) {
        let Phase::Regions { done, total, .. } = phase else { return };
        if total == 0 {
            return;
        }
        let tenth = done * 10 / total;
        if tenth > self.last.swap(tenth, Ordering::Relaxed) {
            eprintln!("  {done}/{total} regions");
        }
    }
}

fn main() -> anyhow::Result<()> {
    let save = std::env::args().nth(1).unwrap_or_else(|| "worlds/alpha".into());
    let path = std::path::Path::new(&save);

    let t = std::time::Instant::now();
    let ticker = Ticker { last: AtomicUsize::new(0) };
    let map = survey::survey(path, &BakeOptions { sink: Some(&ticker), census: false })?;
    let elapsed = t.elapsed().as_secs_f32();

    let [x0, z0, x1, z1] = map.world_bounds();
    eprintln!(
        ":: surveyed {} chunks in {elapsed:.2}s   x {x0}..{x1}  z {z0}..{z1}",
        map.resolved(),
    );

    // A 16-chunk half-window is a 512-block bake, the viewer's default extent.
    let best = survey::score_windows(&map, 16, 4);
    println!("{:>8} {:>8}  {:>7} {:>7} {:>7}   flag", "x", "z", "relief", "water", "score");
    for c in best.iter().take(8) {
        println!(
            "{:>8} {:>8}  {:>7.1} {:>6.0}% {:>7.1}   --center {},{}",
            c.center[0],
            c.center[1],
            c.relief,
            c.water * 100.0,
            c.score,
            c.center[0],
            c.center[1],
        );
    }
    if best.is_empty() {
        println!("(no window is fully enough generated to score)");
    }
    Ok(())
}
