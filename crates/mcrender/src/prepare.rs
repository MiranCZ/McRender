//! Turning a save plus a window into everything the renderer needs.
//!
//! Kept out of `main` because the launcher performs exactly the same steps the
//! `view` and `shoot` commands do: one bake path, whether the parameters came
//! from a command line or from a panel.

use crate::job::{BakeReporter, Sink};
use crate::preset::WorldRef;
use anyhow::Result;
use mcbake::BakeOptions;

/// What a bake hands the rest of the program once the dense grid is gone.
pub(crate) struct Prepared {
    pub vol: mcbake::brick::BrickVolume,
    /// Suggested start position, above the window's centre.
    pub camera: [f32; 3],
    pub region_hash: u64,
    /// What the bake saw on the way through, including the blocks it had to
    /// drop. The launcher is the only thing that reads it.
    pub stats: mcbake::BakeStats,
    pub map: mcbake::MapData,
    /// The horizon ring, already packed for the GPU. Empty when none was asked
    /// for, which the shader reads as "no ring" rather than as an error.
    pub horizon: Vec<u32>,
}

/// Bake a window and reduce it to the sparse brick volume the renderer consumes.
/// The dense grid is an intermediate that never reaches the GPU.
pub(crate) fn prepare(
    save: &str,
    center: [i32; 2],
    extent: u32,
    y: (i32, i32),
    horizon_extent: u32,
    horizon_cell: u32,
    cache: &std::path::Path,
    assets: &mcassets::Assets,
) -> Result<Prepared> {
    prepare_with(save, center, extent, y, horizon_extent, horizon_cell, cache, assets, None)
}

/// [`prepare`], reporting to a launcher and stoppable from one.
#[allow(clippy::too_many_arguments)]
pub(crate) fn prepare_with(
    save: &str,
    center: [i32; 2],
    extent: u32,
    y: (i32, i32),
    horizon_extent: u32,
    horizon_cell: u32,
    cache: &std::path::Path,
    assets: &mcassets::Assets,
    sink: Option<&Sink>,
) -> Result<Prepared> {
    let reporter = sink.map(BakeReporter);
    let opts = BakeOptions {
        sink: reporter.as_ref().map(|r| r as &dyn mcbake::BakeSink),
        // Only when a launcher is watching. The CLI's own output has nowhere to
        // put the answer, and `shoot` in a loop should not pay for it.
        census: sink.is_some(),
    };
    let t = std::time::Instant::now();
    let (grid, stats) =
        mcbake::bake_window_with(std::path::Path::new(save), center, extent, y, assets, &opts)?;
    let bake = t.elapsed().as_secs_f32();
    if stats.chunks_used == 0 {
        match &stats.failure {
            Some(why) => anyhow::bail!(
                "none of the {} chunks in the requested window could be read: {why}",
                stats.chunks_failed
            ),
            None => anyhow::bail!("no chunks in the requested window"),
        }
    }

    let camera = mcbake::suggest_camera(&grid);
    let dense = grid.bytes();

    // Plants do not count as the map's surface: a meadow coloured block-by-block
    // by its tall grass is noise, and the eye expects the ground under it. A
    // block made entirely of thin quads is exactly that family.
    let surface: Vec<bool> = assets
        .materials
        .iter()
        .map(|m| m.flags & mcassets::material::FLAG_QUADS_ONLY == 0)
        .collect();
    if let Some(s) = sink {
        s.at("building the map", None);
    }
    let map = mcbake::MapData::build(&grid, &surface);

    if let Some(s) = sink {
        s.at("packing bricks", None);
    }
    let t = std::time::Instant::now();
    let (vol, bs) = mcbake::brick::BrickVolume::build(&grid, &assets.occluders(), &assets.water_mask(), &assets.emissive_mask());
    drop(grid);

    eprintln!(
        "bake {bake:.2}s + brick {:.2}s   {} chunks   shell {:.1}M of {:.1}M solid ({:.1}%)\n\
         bricks {}/{} stored   {:.1} MiB  (dense would be {:.0} MiB, {:.0}x)   {} emitters",
        t.elapsed().as_secs_f32(),
        stats.chunks_used,
        bs.shell_voxels as f64 / 1e6,
        bs.solid_voxels as f64 / 1e6,
        100.0 * bs.shell_voxels as f64 / bs.solid_voxels.max(1) as f64,
        bs.bricks_stored,
        bs.bricks_total,
        bs.bytes as f64 / (1024.0 * 1024.0),
        dense as f64 / (1024.0 * 1024.0),
        dense as f64 / bs.bytes as f64,
        bs.emitters,
    );

    let horizon =
        prepare_horizon(save, center, extent, horizon_extent, horizon_cell, cache, assets, sink);
    Ok(Prepared { vol, camera, region_hash: stats.region_hash, stats, map, horizon })
}

/// Survey the world beyond the window into the heightfield the shader marches.
///
/// A ring covers up to a hundred times the chunks the voxel window does, so the
/// result is cached on disk: the workflow is run, look, adjust, run again, and
/// re-surveying gigabytes of region files each time would dominate startup. A
/// failure here is not fatal -- the renderer simply goes back to ending at the
/// window edge, which is what it did before the ring existed.
#[allow(clippy::too_many_arguments)]
fn prepare_horizon(
    save: &str,
    center: [i32; 2],
    extent: u32,
    horizon_extent: u32,
    horizon_cell: u32,
    cache: &std::path::Path,
    assets: &mcassets::Assets,
    sink: Option<&Sink>,
) -> Vec<u32> {
    use mcbake::horizon;
    if horizon_extent == 0 {
        return horizon::HorizonField::empty_words();
    }

    let path = std::path::Path::new(save);
    let reporter = sink.map(BakeReporter);
    let t = std::time::Instant::now();
    // A key that could not see the region files is not a key: it would be the
    // same number for every world at this geometry. Bake uncached rather than
    // risk serving another save's ring.
    let file = match horizon::cache_key(path, &assets.version, center, horizon_extent, horizon_cell) {
        Ok(key) => Some(cache.join("horizon").join(format!("{key:016x}.bin"))),
        Err(e) => {
            eprintln!("horizon: not caching ({e:#})");
            None
        }
    };

    let cached = file.as_deref().and_then(horizon::load_cached);
    let hit = cached.is_some();
    let field = match cached {
        Some(f) => Some(f),
        None => match horizon::bake_horizon_with(
            path,
            center,
            horizon_extent,
            horizon_cell,
            assets,
            &BakeOptions {
                sink: reporter.as_ref().map(|r| r as &dyn mcbake::BakeSink),
                // The ring resolves the same block names the window already
                // counted, and counting them twice would double the report.
                census: false,
            },
        ) {
            Ok(f) => {
                if let Some(file) = &file {
                    if let Err(e) = horizon::save_cached(&f, file) {
                        eprintln!("horizon: could not cache ({e})");
                    }
                }
                Some(f)
            }
            Err(e) => {
                eprintln!("horizon: skipped ({e})");
                None
            }
        },
    };

    let Some(mut field) = field else {
        return horizon::HorizonField::empty_words();
    };
    // Everything the path tracer already renders properly is removed from the
    // ring, so a coarse copy can never paint over the real thing.
    field.punch(center, extent);
    let words = field.to_words();
    eprintln!(
        "horizon {:.2}s{}   {} cells of {} blocks   {:.1}% resolved   {:.1} MiB",
        t.elapsed().as_secs_f32(),
        if hit { " (cached)" } else { "" },
        field.dims,
        field.cell,
        100.0 * field.resolved() as f32 / field.cells() as f32,
        words.len() as f32 * 4.0 / (1024.0 * 1024.0),
    );
    words
}

pub(crate) fn world_ref(
    save: &str,
    center: [i32; 2],
    extent: u32,
    y: (i32, i32),
    horizon_extent: u32,
    hash: u64,
) -> WorldRef {
    WorldRef {
        save: save.to_string(),
        center,
        extent,
        y: [y.0, y.1],
        horizon_extent,
        region_hash: format!("{hash:016x}"),
    }
}
