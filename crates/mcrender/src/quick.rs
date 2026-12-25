//! `pregen --pumpkin`: a world without Minecraft's server.
//!
//! The same kind of save, from Pumpkin's rewrite of the generator instead of
//! Mojang's own. It needs no Java, no download and no EULA, and is not the same
//! world; docs/USAGE.md has the difference measured.

use crate::{
    pregen::{Progress, PUMPKIN_TASK},
    server::{listen_for_stop, Options},
};
use anyhow::{bail, ensure, Context, Result};
use mcanvil::paths::{region_dir, region_files, save_root, Dimension};
use mcpumpkin::World;
use std::{
    io::{IsTerminal, Write},
    path::Path,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

/// Generate the world `o` asks for. Its shape, pattern, heap and EULA answer are
/// the server's business and mean nothing here.
pub fn run(o: &Options) -> Result<()> {
    let dir = std::path::absolute(&o.outdir)?;
    // Over an existing world this would replace some region files and leave the
    // rest, and there is no telling whose world it is.
    ensure!(
        !holds_a_world(&dir),
        "{} already holds a world; pick another name, or delete it first",
        dir.display()
    );
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;

    let cancel = Arc::new(AtomicBool::new(false));
    if !std::io::stdin().is_terminal() {
        listen_for_stop(Arc::clone(&cancel));
    }

    let center = o.center.unwrap_or([0, 0]);
    let seed = mcpumpkin::seed_from_text(&o.seed);
    println!(
        ":: generating with Pumpkin, radius {} blocks around {},{} (seed {seed})",
        o.radius, center[0], center[1]
    );
    let path = dir.join("pregen.log");
    let log = std::fs::File::create(&path)
        .with_context(|| format!("creating {}", path.display()))?;
    // Before the first chunk, so that a world cut short still says what it is.
    write_task(&dir, o, center, seed, 0)?;

    let started = Instant::now();
    let total = World::save_chunks(o.radius);
    let written = World::new(seed).save(
        &dir.join("world"),
        center,
        o.radius,
        &|done| {
            let p = Progress::of(done, total, started.elapsed());
            let _ = writeln!(&log, "{}", p.line());
            println!("   {:.2}%", p.percent);
        },
        &|| cancel.load(Ordering::Relaxed),
    )?;
    write_task(&dir, o, center, seed, written)?;

    if written < total {
        bail!("generation did not finish, it was stopped; {written} of {total} chunks were written");
    }
    let _ = writeln!(&log, "{}", crate::pregen::finished_line(written, started.elapsed()));
    println!("   {written} chunks in {}", crate::convergence::human(started.elapsed()));
    println!(":: world at {}", dir.join("world").display());
    Ok(())
}

fn holds_a_world(dir: &Path) -> bool {
    region_dir(&save_root(dir), Dimension::Overworld)
        .and_then(|d| region_files(&d).ok())
        .is_some_and(|files| !files.is_empty())
}

/// What the launcher shows about the world, in the form Chunky records a task.
fn write_task(dir: &Path, o: &Options, [x, z]: [i32; 2], seed: i64, chunks: usize) -> Result<()> {
    let text = format!(
        "world=minecraft:overworld\ncenter-x={x}\ncenter-z={z}\nradius={}\nshape=square\n\
         chunks={chunks}\nseed={seed}\nrevision={}\n",
        o.radius,
        mcpumpkin::PUMPKIN_REV
    );
    let path = dir.join(PUMPKIN_TASK);
    std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(outdir: &Path) -> Options {
        Options {
            seed: "12345".into(),
            radius: 32,
            center: Some([200, -300]),
            shape: "square".into(),
            pattern: "region".into(),
            accept_eula: false,
            xmx: "8G".into(),
            outdir: outdir.into(),
        }
    }

    /// All the way round: generated, listed with what was asked for, logged so
    /// that the launcher's progress reads it, and never written over.
    #[test]
    fn a_pumpkin_world_is_generated_once_and_says_what_it_is() {
        let dir = std::env::temp_dir().join(format!("mcrender-quick-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let o = options(&dir);
        run(&o).unwrap();

        let task = crate::pregen::read_task(&dir).unwrap();
        assert!(task.pumpkin);
        assert_eq!(task.bounds(), [168, -332, 232, -268]);
        assert_eq!(task.chunks as usize, World::save_chunks(o.radius));

        let log = std::fs::read_to_string(dir.join("pregen.log")).unwrap();
        let last = log.lines().last().unwrap();
        assert_eq!(crate::pregen::parse_finished(last).unwrap().0, task.chunks);
        assert!(log.lines().any(|l| crate::pregen::parse_running(l).is_some()), "{log}");

        let regions = region_dir(&dir.join("world"), Dimension::Overworld).unwrap();
        let (mut full, mut solid) = (0, 0);
        for (_, _, path) in region_files(&regions).unwrap() {
            let (chunks, skipped) = mcanvil::region::Region::open(&path).unwrap().chunks().unwrap();
            assert!(skipped.is_empty(), "{:?}", skipped[0]);
            full += chunks.len();
            solid += chunks.iter().flat_map(|c| &c.sections)
                .filter(|s| s.block_states.as_ref().is_some_and(|b| !b.is_uniform_air()))
                .count();
        }
        assert_eq!(full, World::save_chunks(o.radius));
        assert!(solid > full * 6, "{solid} sections with blocks in {full} chunks");

        let again = run(&o).unwrap_err().to_string();
        assert!(again.contains("already holds a world"), "{again}");
        let server = crate::server::run(&o);
        assert!(format!("{:#}", server.unwrap_err()).contains("--pumpkin"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
