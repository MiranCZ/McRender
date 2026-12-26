//! Reduce a save's region files into a dense voxel window for the renderer.
//!
//! The dense grid is an intermediate that never reaches the GPU: [`brick`] turns
//! it into a sparse shell volume first. Reduction is the point. A 128-chunk
//! radius is ~6.5e9 block slots, about 13 GB dense, which is why nothing
//! downstream ever sees a chunk.
//!
//! Materials come from the compiled asset table, so a voxel id carries the
//! block's full render state -- its element list, textures per face, tint source --
//! rather than one of forty debug colours.

pub mod brick;
pub mod lights;
pub mod cache;
pub mod fluid;
pub mod horizon;
pub mod survey;
pub mod water;

use anyhow::{Context, Result};
use mcanvil::{
    paths::{region_dir, region_files, save_root, Dimension},
    region::{Region, Skipped},
};
use mcassets::Assets;
use rayon::prelude::*;
use std::{
    collections::BTreeSet,
    path::Path,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Mutex, OnceLock,
    },
};

/// Edge of one biome cell, in blocks. Minecraft itself stores biomes per 4x4x4
/// cell, so sampling the tint any finer would invent detail that is not there.
pub const BIOME_CELL: u32 = 4;

pub struct VoxelGrid {
    /// World-space coordinate of voxel (0,0,0).
    pub min: [i32; 3],
    pub dims: [u32; 3],
    /// Material ids, `0` = air. Indexed by [`VoxelGrid::index`].
    pub data: Vec<u16>,
    /// Biome id per [`BIOME_CELL`]-block column, x fastest. Sampled at the
    /// surface: cave biomes below ground never colour anything a camera sees.
    pub biomes: Vec<u16>,
    pub biome_dims: [u32; 2],
}

impl VoxelGrid {
    /// A grid with no biome data, for tests and synthetic scenes. Every column
    /// resolves to biome 0.
    pub fn dense(min: [i32; 3], dims: [u32; 3], data: Vec<u16>) -> Self {
        let biome_dims = [dims[0].div_ceil(BIOME_CELL), dims[2].div_ceil(BIOME_CELL)];
        Self {
            min,
            dims,
            data,
            biomes: vec![0; (biome_dims[0] * biome_dims[1]) as usize],
            biome_dims,
        }
    }

    /// x fastest, then z, then y. Horizontal locality matters most here: rays in
    /// a scenery shot travel mostly near-horizontally.
    #[inline]
    pub fn index(dims: [u32; 3], x: u32, y: u32, z: u32) -> usize {
        (y as usize * dims[2] as usize + z as usize) * dims[0] as usize + x as usize
    }

    pub fn get(&self, x: u32, y: u32, z: u32) -> u16 {
        self.data[Self::index(self.dims, x, y, z)]
    }

    pub fn bytes(&self) -> usize {
        self.data.len() * 2
    }

    /// Draw what the blocks at `from` show in the ones around them, where there
    /// is room: a banner is two blocks tall and takes up one. What is outside
    /// the window is left out.
    pub fn spill(&mut self, mut from: Vec<[u32; 3]>, assets: &Assets) {
        // Two can want the same cell, and which one has it may not depend on
        // which chunk was read first.
        from.sort_unstable();
        for at in from {
            for &(by, part) in assets.spills(self.get(at[0], at[1], at[2])) {
                let to: [u32; 3] = std::array::from_fn(|i| at[i].wrapping_add_signed(by[i]));
                if (0..3).any(|i| to[i] >= self.dims[i]) {
                    continue;
                }
                let i = Self::index(self.dims, to[0], to[1], to[2]);
                if let Some(m) = assets.with_spill(self.data[i], part) {
                    self.data[i] = m;
                }
            }
        }
    }

    pub fn non_air(&self) -> usize {
        self.data.par_iter().filter(|&&v| v != 0).count()
    }
}

/// Per-column surface summary of a baked window. The top-down map is drawn from
/// this, and click-to-place-camera reads its heights. Derived from the dense
/// grid because that is the one moment the whole window exists column-complete;
/// the brick volume that survives to the GPU has already dropped buried voxels.
pub struct MapData {
    /// World-space coordinate of column (0,0), same convention as [`VoxelGrid`].
    pub min: [i32; 3],
    /// Columns in x, z.
    pub dims: [u32; 2],
    /// World y of the surface voxel per column, [`MapData::EMPTY`] where the
    /// column has none (void, or outside the pregenerated area). x fastest.
    pub height: Vec<i32>,
    /// Material id of that surface voxel.
    pub top: Vec<u16>,
    /// Biome id per [`BIOME_CELL`]-block cell, copied from the grid.
    pub biomes: Vec<u16>,
    pub biome_dims: [u32; 2],
}

impl MapData {
    pub const EMPTY: i32 = i32::MIN;

    /// `seen` is [`Assets::from_above`]: what each material counts as here, with
    /// 0 for the plants. A meadow coloured by every blade of tall grass is one
    /// block of height noise per blade, and the eye expects the ground under it
    /// -- which is also what Minecraft's own maps show.
    pub fn build(grid: &VoxelGrid, seen: &[u16]) -> Self {
        let [w, h, d] = grid.dims;
        let mut height = vec![Self::EMPTY; (w * d) as usize];
        let mut top = vec![0u16; (w * d) as usize];
        height
            .par_chunks_mut(w as usize)
            .zip(top.par_chunks_mut(w as usize))
            .enumerate()
            .for_each(|(z, (hrow, trow))| {
                for x in 0..w {
                    for y in (0..h).rev() {
                        let m = grid.get(x, y, z as u32);
                        let m = seen.get(m as usize).copied().unwrap_or(m);
                        if m == 0 {
                            continue;
                        }
                        hrow[x as usize] = grid.min[1] + y as i32;
                        trow[x as usize] = m;
                        break;
                    }
                }
            });
        Self {
            min: grid.min,
            dims: [w, d],
            height,
            top,
            biomes: grid.biomes.clone(),
            biome_dims: grid.biome_dims,
        }
    }

    /// Biome at world x,z, clamped to the window.
    pub fn biome_at(&self, wx: i32, wz: i32) -> u16 {
        let q = |w: i32, min: i32, dim: u32| ((w - min).max(0) as u32 / BIOME_CELL).min(dim - 1);
        let (x, z) = (q(wx, self.min[0], self.biome_dims[0]), q(wz, self.min[2], self.biome_dims[1]));
        self.biomes[(z * self.biome_dims[0] + x) as usize]
    }

    /// Surface height at world x,z, or None outside the window or over a hole.
    pub fn height_at(&self, wx: i32, wz: i32) -> Option<i32> {
        let (x, z) = (wx - self.min[0], wz - self.min[2]);
        if x < 0 || z < 0 || x >= self.dims[0] as i32 || z >= self.dims[1] as i32 {
            return None;
        }
        let h = self.height[(z as u32 * self.dims[0] + x as u32) as usize];
        (h != Self::EMPTY).then_some(h)
    }
}

pub struct BakeStats {
    pub chunks_used: usize,
    pub chunks_partial: usize,
    pub chunks_failed: usize,
    /// Why the first of `chunks_failed` could not be read. They nearly always
    /// share one reason, and it is the whole diagnosis: a format this does not
    /// know looks exactly like an empty world without it.
    pub failure: Option<String>,
    pub voxels: usize,
    pub non_air: usize,
    /// Content hash of the region files this window read. See [`hash_regions`].
    pub region_hash: u64,
    /// Voxels whose block the asset table did not know, so they baked as air.
    /// Zero unless [`BakeOptions::census`] asked for them.
    pub unknown_voxels: usize,
    /// A capped sample of the distinct names behind `unknown_voxels`.
    pub unknown_names: Vec<String>,
}

use cache::fnv1a;

/// Hash the region files a window covers, by content.
///
/// Vanilla worldgen is not deterministic run to run even at a fixed seed and
/// version -- chunk population order, MC-55596 -- so `(seed, version)` does not
/// identify a world. The generated save is the artifact, and this is the number
/// that names it in an exported image's provenance.
///
/// Sorted by region coordinate first: `region_files` returns whatever order the
/// directory yields, and a hash that depends on that would differ between runs
/// over the identical save.
fn hash_regions(files: &[(i32, i32, std::path::PathBuf)], opts: &BakeOptions<'_>) -> u64 {
    // The second full read of every region file in a bake, and the one nobody
    // expects, so it gets a phase of its own rather than looking like a hang
    // after the chunk loop has visibly finished.
    let done = AtomicUsize::new(0);
    let total = files.len();
    opts.at(Phase::Hashing { done: 0, total });

    let mut per: Vec<(i32, i32, u64)> = files
        .par_iter()
        .map(|(rx, rz, path)| {
            let h = std::fs::read(path).map(|b| fnv1a(&b)).unwrap_or(0);
            opts.at(Phase::Hashing { done: done.fetch_add(1, Ordering::Relaxed) + 1, total });
            (*rx, *rz, h)
        })
        .collect();
    per.sort_unstable();

    // Fold the per-file digests through the same hash, coordinates included, so
    // a file that moved is a different world even if its bytes did not change.
    let mut combined = Vec::with_capacity(per.len() * 16);
    for (rx, rz, fh) in per {
        combined.extend_from_slice(&rx.to_le_bytes());
        combined.extend_from_slice(&rz.to_le_bytes());
        combined.extend_from_slice(&fh.to_le_bytes());
    }
    fnv1a(&combined)
}

/// Biome name in the middle of a 4x4x4 cell of `chunk`, given the surface height of that cell.
///
/// `cell_x`/`cell_z` are 0..3 within the chunk. A column with no solid block at
/// all falls back to the first section that carries biome data, which is what
/// the ragged edge of a pregeneration run looks like.
pub(crate) fn chunk_biome(
    chunk: &mcanvil::chunk::Chunk,
    cell_x: usize,
    surface_y: i32,
    cell_z: usize,
) -> Option<String> {
    let y = if surface_y == i32::MIN { chunk.min_y() + 64 } else { surface_y };
    let sec_y = y.div_euclid(16);
    let section = chunk
        .sections
        .iter()
        .find(|s| s.y as i32 == sec_y && s.biomes.is_some())
        .or_else(|| chunk.sections.iter().find(|s| s.biomes.is_some()))?;
    let b = section.biomes.as_ref()?;
    b.at(cell_x * 4 + 2, y.rem_euclid(16) as usize, cell_z * 4 + 2).map(str::to_string)
}

/// How far along a bake is.
///
/// Regions are the only unit whose total is known before any file is opened: a
/// chunk count needs the region header, a region count needs only the directory
/// listing. Everything else here is a named phase with no denominator, which is
/// honest about what can be measured rather than inventing a percentage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Regions { done: usize, total: usize, chunks: usize },
    /// Counting occupancy over the whole dense grid.
    Scanning,
    /// Re-reading the region files to name the world for provenance.
    Hashing { done: usize, total: usize },
}

/// Where a bake reports to, and how it is stopped.
///
/// `Sync` because rayon calls it from every core at once.
pub trait BakeSink: Sync {
    fn at(&self, phase: Phase);

    /// Polled between regions. A bake nobody is waiting for should stop touching
    /// gigabytes rather than run to completion into a dropped receiver.
    fn cancelled(&self) -> bool {
        false
    }
}

/// How many distinct unknown block names are worth keeping.
///
/// A save from a far-off version or a modpack can present hundreds, and what
/// communicates is the voxel count plus a handful of examples -- not a list
/// nobody will read to the end of.
const CENSUS_NAMES: usize = 24;

/// Blocks the asset table did not know, counted while the bake resolves them.
///
/// Off unless asked for. The count is the answer to "how much of this world is
/// missing"; the names are a sample that says *what* is missing, which is what
/// tells someone they are pointing a 26.2 table at a 1.20 save.
#[derive(Default)]
pub struct Census {
    lost_voxels: AtomicUsize,
    names: Mutex<BTreeSet<String>>,
    /// Closes once `names` is full, so the steady-state cost of a world that is
    /// wholly unknown stays one relaxed load rather than a lock per section.
    full: AtomicBool,
}

impl Census {
    fn saw(&self, name: &str) {
        if self.full.load(Ordering::Relaxed) {
            return;
        }
        let Ok(mut names) = self.names.lock() else { return };
        if names.len() >= CENSUS_NAMES {
            self.full.store(true, Ordering::Relaxed);
            return;
        }
        names.insert(name.to_string());
    }

    fn lost(&self, n: usize) {
        self.lost_voxels.fetch_add(n, Ordering::Relaxed);
    }

    fn finish(self) -> (usize, Vec<String>) {
        let names = self.names.into_inner().unwrap_or_default();
        (self.lost_voxels.load(Ordering::Relaxed), names.into_iter().collect())
    }
}

/// The hooks a bake will use if it is given them. The CLI passes none, which is
/// what keeps [`bake_window`] exactly the function it was.
#[derive(Default, Clone, Copy)]
pub struct BakeOptions<'a> {
    pub sink: Option<&'a dyn BakeSink>,
    /// Count blocks the asset table did not know. The cost when on is one bool
    /// load inside a branch the voxel loop already takes, plus a lock per
    /// *novel* name.
    pub census: bool,
}

impl BakeOptions<'_> {
    fn at(&self, phase: Phase) {
        if let Some(s) = self.sink {
            s.at(phase);
        }
    }

    fn cancelled(&self) -> bool {
        self.sink.is_some_and(|s| s.cancelled())
    }
}

/// Bake a window centred on `center_xz`, `extent_xz` blocks across horizontally
/// and spanning `y_range` vertically.
pub fn bake_window(
    save: &Path,
    center_xz: [i32; 2],
    extent_xz: u32,
    y_range: (i32, i32),
    assets: &Assets,
) -> Result<(VoxelGrid, BakeStats)> {
    bake_window_with(save, center_xz, extent_xz, y_range, assets, &BakeOptions::default())
}

/// [`bake_window`], reporting progress and honouring cancellation.
pub fn bake_window_with(
    save: &Path,
    center_xz: [i32; 2],
    extent_xz: u32,
    y_range: (i32, i32),
    assets: &Assets,
    opts: &BakeOptions<'_>,
) -> Result<(VoxelGrid, BakeStats)> {
    let root = save_root(save);
    let dir = region_dir(&root, Dimension::Overworld)
        .with_context(|| format!("no overworld region dir under {}", root.display()))?;

    let half = extent_xz as i32 / 2;
    let min = [center_xz[0] - half, y_range.0, center_xz[1] - half];
    let dims = [extent_xz, (y_range.1 - y_range.0) as u32, extent_xz];
    let total = dims[0] as usize * dims[1] as usize * dims[2] as usize;
    let max = [min[0] + dims[0] as i32, min[2] + dims[2] as i32];

    let biome_dims = [dims[0].div_ceil(BIOME_CELL), dims[2].div_ceil(BIOME_CELL)];
    let mut biomes = vec![u16::MAX; (biome_dims[0] * biome_dims[1]) as usize];
    let biome_base = biomes.as_mut_ptr() as usize;

    let mut data = vec![0u16; total];

    let used = AtomicUsize::new(0);
    let partial = AtomicUsize::new(0);
    let failed = AtomicUsize::new(0);
    let failure = OnceLock::new();

    // Only regions overlapping the window are worth opening.
    let wanted: Vec<_> = region_files(&dir)?
        .into_iter()
        .filter(|(rx, rz, _)| {
            let (x0, z0) = (rx * 512, rz * 512);
            x0 < max[0] && x0 + 512 > min[0] && z0 < max[1] && z0 + 512 > min[2]
        })
        .collect();

    // Chunks write disjoint columns, so the grid is filled in parallel through a
    // raw base pointer rather than by locking or by per-chunk allocation.
    let base = data.as_mut_ptr() as usize;

    let reaching: Mutex<Vec<[u32; 3]>> = Mutex::default();

    let counting = opts.census.then(Census::default);
    let census = counting.as_ref();

    let regions_done = AtomicUsize::new(0);
    let regions_total = wanted.len();
    opts.at(Phase::Regions { done: 0, total: regions_total, chunks: 0 });

    wanted.par_iter().for_each(|(_, _, path)| {
        // Rayon cannot break out of a `for_each`, so a cancelled bake pays one
        // relaxed load per remaining region -- microseconds against the
        // gigabytes it stops reading.
        if opts.cancelled() {
            return;
        }
        let report = || {
            let done = regions_done.fetch_add(1, Ordering::Relaxed) + 1;
            opts.at(Phase::Regions {
                done,
                total: regions_total,
                chunks: used.load(Ordering::Relaxed),
            });
        };
        let region = match Region::open(path) {
            Ok(r) => r,
            Err(e) => {
                failed.fetch_add(1, Ordering::Relaxed);
                let _ = failure.set(format!("{e:#}"));
                report();
                return;
            }
        };
        let Ok(present) = region.present() else {
            report();
            return;
        };

        present.par_iter().for_each(|&(cx, cz)| {
            let chunk = match region.read_chunk(cx, cz) {
                Ok(c) => c,
                Err(Skipped::NotFull(_)) => {
                    partial.fetch_add(1, Ordering::Relaxed);
                    return;
                }
                Err(Skipped::Absent) => return,
                Err(Skipped::Failed(e)) => {
                    failed.fetch_add(1, Ordering::Relaxed);
                    let _ = failure.set(format!("{e:#}"));
                    return;
                }
            };

            let cx_world = chunk.x_pos * 16;
            let cz_world = chunk.z_pos * 16;
            if cx_world + 16 <= min[0]
                || cx_world >= max[0]
                || cz_world + 16 <= min[2]
                || cz_world >= max[1]
            {
                return;
            }

            // Highest solid block per column of this chunk, which is where the
            // biome that colours the surface is read from.
            let mut top = [i32::MIN; 256];

            for section in &chunk.sections {
                let Some(bs) = &section.block_states else { continue };
                if bs.is_uniform_air() {
                    continue;
                }
                let sec_y = section.y as i32 * 16;
                if sec_y + 16 <= min[1] || sec_y >= min[1] + dims[1] as i32 {
                    continue;
                }

                // Resolve the palette once per section, not once per voxel: a
                // section is 4096 voxels drawn from at most a few dozen states.
                let palette: Vec<u16> = bs
                    .palette
                    .iter()
                    .map(|b| assets.material_for(&b.name, &b.properties))
                    .collect();

                // A block the table has never heard of also resolves to air, and
                // downstream the two are indistinguishable: a save from another
                // Minecraft renders with holes where its blocks were, and nothing
                // says so. `is_air` is what separates the two causes.
                let unknown: Option<Vec<bool>> = census.map(|c| {
                    let flags: Vec<bool> = bs
                        .palette
                        .iter()
                        .zip(&palette)
                        .map(|(b, &m)| m == mcassets::AIR && !b.is_air())
                        .collect();
                    for (b, _) in bs.palette.iter().zip(&flags).filter(|(_, &u)| u) {
                        c.saw(&b.name);
                    }
                    flags
                });
                let mut lost = 0usize;
                let spills = palette.iter().any(|&m| !assets.spills(m).is_empty());

                for (i, &p) in bs.indices().iter().enumerate() {
                    let mat = palette[p as usize];
                    if mat == mcassets::AIR {
                        // One bool load, in a branch the loop already takes.
                        if let Some(u) = &unknown {
                            lost += u[p as usize] as usize;
                        }
                        continue;
                    }
                    let (lx, lz) = (i & 15, (i >> 4) & 15);
                    let wy_abs = sec_y + (i >> 8) as i32;
                    let t = &mut top[lz * 16 + lx];
                    *t = (*t).max(wy_abs);

                    let wx = cx_world + lx as i32 - min[0];
                    let wy = wy_abs - min[1];
                    let wz = cz_world + lz as i32 - min[2];
                    if wx < 0
                        || wy < 0
                        || wz < 0
                        || wx >= dims[0] as i32
                        || wy >= dims[1] as i32
                        || wz >= dims[2] as i32
                    {
                        continue;
                    }

                    let off = VoxelGrid::index(dims, wx as u32, wy as u32, wz as u32);
                    // SAFETY: chunks cover disjoint columns, and the bounds check
                    // above keeps `off` inside the allocation.
                    unsafe {
                        *(base as *mut u16).add(off) = mat;
                    }
                    if spills && !assets.spills(mat).is_empty() {
                        if let Ok(mut r) = reaching.lock() {
                            r.push([wx as u32, wy as u32, wz as u32]);
                        }
                    }
                }
                // Flushed per section rather than per voxel: one atomic add
                // against 4096 iterations.
                if let Some(c) = census.filter(|_| lost > 0) {
                    c.lost(lost);
                }
            }

            // One biome per 4x4 cell, matching Minecraft's own storage. Sampling
            // at the surface rather than at a fixed height keeps a deep valley
            // from being coloured by whatever biome sits at that altitude.
            for cell_z in 0..4usize {
                for cell_x in 0..4usize {
                    let (bx, bz) = (cx_world + cell_x as i32 * 4, cz_world + cell_z as i32 * 4);
                    let (gx, gz) = (bx - min[0], bz - min[2]);
                    if gx < 0 || gz < 0 {
                        continue;
                    }
                    let (cx4, cz4) = (gx as u32 / BIOME_CELL, gz as u32 / BIOME_CELL);
                    if cx4 >= biome_dims[0] || cz4 >= biome_dims[1] {
                        continue;
                    }
                    let surface = top[(cell_z * 4 + 2) * 16 + cell_x * 4 + 2];
                    let Some(name) = chunk_biome(&chunk, cell_x, surface, cell_z) else {
                        continue;
                    };
                    let Some(id) = assets.biomes.id(&name) else { continue };
                    let off = (cz4 * biome_dims[0] + cx4) as usize;
                    // SAFETY: as above, chunks own disjoint cells of this grid.
                    unsafe {
                        *(biome_base as *mut u16).add(off) = id;
                    }
                }
            }
            used.fetch_add(1, Ordering::Relaxed);
        });
        report();
    });

    anyhow::ensure!(!opts.cancelled(), "bake cancelled");

    // Cells with no chunk keep the sentinel; resolve them to biome 0 so the tint
    // texture never samples out of range.
    for b in biomes.iter_mut() {
        if *b == u16::MAX {
            *b = 0;
        }
    }

    let (unknown_voxels, unknown_names) = counting.map(Census::finish).unwrap_or_default();

    let mut grid = VoxelGrid { min, dims, data, biomes, biome_dims };
    grid.spill(reaching.into_inner().unwrap_or_default(), assets);
    opts.at(Phase::Scanning);
    let non_air = grid.non_air();
    let region_hash = hash_regions(&wanted, opts);
    let stats = BakeStats {
        chunks_used: used.load(Ordering::Relaxed),
        chunks_partial: partial.load(Ordering::Relaxed),
        chunks_failed: failed.load(Ordering::Relaxed),
        failure: failure.into_inner(),
        voxels: total,
        non_air,
        region_hash,
        unknown_voxels,
        unknown_names,
    };
    Ok((grid, stats))
}

/// Where the camera should start: above the highest non-air voxel at the
/// window's centre.
pub fn suggest_camera(grid: &VoxelGrid) -> [f32; 3] {
    let cx = grid.dims[0] / 2;
    let cz = grid.dims[2] / 2;
    let top = (0..grid.dims[1])
        .rev()
        .find(|&y| grid.get(cx, y, cz) != 0)
        .unwrap_or(grid.dims[1] / 2);
    [
        grid.min[0] as f32 + cx as f32,
        grid.min[1] as f32 + top as f32 + 18.0,
        grid.min[2] as f32 + cz as f32,
    ]
}

/// Every material but air is a solid cube, which is what the fixtures below mean.
#[cfg(test)]
fn cubes(n: usize) -> Vec<bool> {
    let mut v = vec![true; n];
    v[0] = false;
    v
}

/// No material is water, which is what most fixtures below mean.
#[cfg(test)]
fn no_water(n: usize) -> Vec<mcassets::material::Body> {
    vec![mcassets::material::Body::ROCK; n]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The count is the answer to "how much of this world is missing"; the names
    /// are a bounded sample of what it was.
    #[test]
    fn the_census_totals_voxels_and_samples_names() {
        let c = Census::default();
        c.saw("create:cogwheel");
        c.saw("create:cogwheel");
        c.saw("biomesoplenty:maple_leaves");
        c.lost(1000);
        c.lost(24);

        let (voxels, names) = c.finish();
        assert_eq!(voxels, 1024);
        assert_eq!(names, ["biomesoplenty:maple_leaves", "create:cogwheel"]);
    }

    /// A modded save can present hundreds of unknown names, and a report has room
    /// for a few. The cap is what keeps the lock off the hot path once a world
    /// turns out to be wholly unknown.
    #[test]
    fn the_name_sample_is_capped() {
        let c = Census::default();
        for i in 0..CENSUS_NAMES * 4 {
            c.saw(&format!("mod:block{i:04}"));
        }
        let (_, names) = c.finish();
        assert_eq!(names.len(), CENSUS_NAMES);
    }

    /// Nothing unknown means nothing to say, not an empty warning.
    #[test]
    fn an_untouched_census_reports_nothing() {
        assert_eq!(Census::default().finish(), (0, Vec::new()));
    }

    #[test]
    fn map_reads_the_surface_under_plants_and_marks_empty_columns() {
        let dims = [4u32, 8, 2];
        let mut data = vec![0u16; 4 * 8 * 2];
        // Column (0,0): ground (1) to y=3. Column (1,0): same ground, with a
        // plant (3) on top at y=4. Column (2,0): water (2) over ground.
        // Column (3,0): nothing. Row z=1: flat ground at y=1.
        for (x, h) in [(0u32, 4u32), (1, 4), (2, 2)] {
            for y in 0..h {
                data[VoxelGrid::index(dims, x, y, 0)] = 1;
            }
        }
        data[VoxelGrid::index(dims, 1, 4, 0)] = 3;
        for y in 2..5 {
            data[VoxelGrid::index(dims, 2, y, 0)] = 2;
        }
        for x in 0..4 {
            data[VoxelGrid::index(dims, x, 0, 1)] = 1;
            data[VoxelGrid::index(dims, x, 1, 1)] = 1;
        }
        let grid = VoxelGrid::dense([-10, 60, 20], dims, data);

        // Material 3 is a plant: never the surface. Water (2) is.
        let map = MapData::build(&grid, &[0, 1, 2, 0]);
        assert_eq!(map.height_at(-10, 20), Some(63), "plain ground column");
        assert_eq!(map.height_at(-9, 20), Some(63), "plant is skipped, ground read");
        assert_eq!(map.top[1], 1, "top material under the plant is the ground");
        assert_eq!(map.height_at(-8, 20), Some(64), "water surface counts");
        assert_eq!(map.top[2], 2);
        assert_eq!(map.height_at(-7, 20), None, "empty column");
        assert_eq!(map.height_at(-11, 20), None, "outside the window");
        assert_eq!(map.height_at(-10, 21), Some(61), "second row indexes by z");
    }

    #[test]
    fn index_is_x_fastest() {
        let d = [4, 3, 2];
        assert_eq!(VoxelGrid::index(d, 0, 0, 0), 0);
        assert_eq!(VoxelGrid::index(d, 1, 0, 0), 1);
        assert_eq!(VoxelGrid::index(d, 0, 0, 1), 4);
        assert_eq!(VoxelGrid::index(d, 0, 1, 0), 8);
        assert_eq!(VoxelGrid::index(d, 3, 2, 1), 8 * 2 + 4 + 3);
    }
}

#[cfg(test)]
mod brick_tests {
    use super::{brick::BrickVolume, cubes, no_water, VoxelGrid};
    use mcassets::material::Body;

    /// A voxel is buried only behind something a ray cannot get through.
    ///
    /// Occupancy was that test only while every block filled its cell. Once leaf
    /// litter, snow layers and cut-out leaves let a ray past, the block under one
    /// is still visible, and dropping it opens a hole the ray falls straight
    /// through -- which reads as missing ground under the leaf litter.
    #[test]
    fn a_voxel_under_a_see_through_block_stays_in_the_shell() {
        let dims = [16u32, 16, 16];
        let mut data = vec![0u16; 16 * 16 * 16];
        // Solid fill up to y=11, with material 2 as the top layer's cover.
        for z in 0..16 {
            for x in 0..16 {
                for y in 0..12 {
                    data[VoxelGrid::index(dims, x, y, z)] = 1;
                }
                data[VoxelGrid::index(dims, x, 12, z)] = 2;
            }
        }
        let grid = VoxelGrid::dense([0, 0, 0], dims, data);

        // Material 2 fills its cell: the layer beneath is buried.
        let opaque = vec![false, true, true];
        let (vol, _) = BrickVolume::build(&grid, &opaque, &no_water(3), &[]);
        assert_eq!(vol.material_at(8, 11, 8), 0, "covered by a solid neighbour");

        // Material 2 is a thin plate or a cut-out: the layer beneath is visible.
        let see_through = vec![false, true, false];
        let (vol, _) = BrickVolume::build(&grid, &see_through, &no_water(3), &[]);
        assert_eq!(vol.material_at(8, 11, 8), 1, "visible through the cover");
        // Only the one layer under it, not the whole column.
        assert_eq!(vol.material_at(8, 10, 8), 0, "still buried under solid rock");
    }

    /// Water burial is asymmetric: water buries water, but buries nothing else.
    ///
    /// A refracted ray marches through the lake with `skip_water`, so the bed
    /// has to be in the shell; the lake's own interior stays unreachable (rays
    /// stop at the surface or skip water entirely) and stays droppable.
    #[test]
    fn water_reveals_its_floor_but_buries_its_depths() {
        let dims = [8u32, 8, 8];
        let mut data = vec![0u16; 8 * 8 * 8];
        // Stone (1) y=0..3, water (2) y=3..6, air above.
        for z in 0..8 {
            for x in 0..8 {
                for y in 0..3 {
                    data[VoxelGrid::index(dims, x, y, z)] = 1;
                }
                for y in 3..6 {
                    data[VoxelGrid::index(dims, x, y, z)] = 2;
                }
            }
        }
        let grid = VoxelGrid::dense([0, 0, 0], dims, data);
        let occludes = vec![false, true, false];
        let water = [Body::AIR, Body::ROCK, Body::WATER];
        let (vol, _) = BrickVolume::build(&grid, &occludes, &water, &[]);

        assert_eq!(vol.material_at(4, 5, 4), 2, "water surface survives");
        assert_eq!(vol.material_at(4, 4, 4), 0, "interior water is buried");
        assert_eq!(vol.material_at(4, 2, 4), 1, "the bed survives under water");
        assert_eq!(vol.material_at(4, 1, 4), 0, "stone under stone stays buried");
    }

    /// A fence in a lake: no surface of the water round it can be reached, but
    /// the fence can, by the ray that marches through the water.
    #[test]
    fn a_block_standing_in_water_buries_water_and_is_kept() {
        let dims = [8u32, 8, 8];
        let mut data = vec![1u16; 8 * 8 * 8];
        data[VoxelGrid::index(dims, 4, 4, 4)] = 2;
        let grid = VoxelGrid::dense([0, 0, 0], dims, data);
        let (vol, _) = BrickVolume::build(&grid, &[false; 3], &[Body::AIR, Body::WATER, Body::SOAKED], &[]);

        assert_eq!(vol.material_at(4, 4, 4), 2, "the fence survives");
        assert_eq!(vol.material_at(4, 5, 4), 0, "the water round it is buried");
    }

    /// Out-of-bounds neighbours never bury, so an ocean sliced by the bake
    /// window keeps its vertical wall of water at the boundary -- the same
    /// behaviour the symmetric rule had.
    #[test]
    fn boundary_water_wall_survives() {
        let dims = [8u32, 8, 8];
        let mut data = vec![0u16; 8 * 8 * 8];
        for z in 0..8 {
            for x in 0..8 {
                for y in 0..6 {
                    data[VoxelGrid::index(dims, x, y, z)] = 2;
                }
            }
        }
        let grid = VoxelGrid::dense([0, 0, 0], dims, data);
        let occludes = vec![false, false, false];
        let water = [Body::AIR, Body::ROCK, Body::WATER];
        let (vol, _) = BrickVolume::build(&grid, &occludes, &water, &[]);

        assert_eq!(vol.material_at(0, 3, 4), 2, "window-edge water wall survives");
        assert_eq!(vol.material_at(4, 3, 4), 0, "mid-ocean water is buried");
    }

    /// A solid cube: only its surface should survive shell extraction, and the
    /// CPU lookup must agree with the dense grid everywhere on that surface.
    #[test]
    fn shell_extraction_keeps_the_surface_and_drops_the_core() {
        let dims = [16u32, 16, 16];
        let mut data = vec![0u16; 16 * 16 * 16];
        for y in 4..12 {
            for z in 4..12 {
                for x in 4..12 {
                    data[VoxelGrid::index(dims, x, y, z)] = 7;
                }
            }
        }
        let grid = VoxelGrid::dense([0, 0, 0], dims, data);
        let (vol, stats) = BrickVolume::build(&grid, &cubes(16), &no_water(16), &[]);

        // An 8^3 cube has 512 voxels; the 6^3 core is enclosed.
        assert_eq!(stats.solid_voxels, 8 * 8 * 8);
        assert_eq!(stats.shell_voxels, 8 * 8 * 8 - 6 * 6 * 6);

        // Surface voxels keep their material; the core reports empty.
        assert_eq!(vol.material_at(4, 4, 4), 7, "corner is shell");
        assert_eq!(vol.material_at(4, 8, 8), 7, "face centre is shell");
        assert_eq!(vol.material_at(7, 7, 7), 0, "core is dropped");
        assert_eq!(vol.material_at(0, 0, 0), 0, "air stays air");
    }

    /// The light list holds exactly the emissive *shell* voxels, in world
    /// coordinates: a glowstone walled inside a build cannot light anything a
    /// ray can reach, so it must not be in the list either.
    #[test]
    fn the_light_list_is_the_emissive_shell_in_world_coords() {
        let dims = [16u32, 16, 16];
        let mut data = vec![0u16; 16 * 16 * 16];
        // A 3x3x3 block of glowstone (5): one voxel is fully enclosed.
        for y in 4..7 {
            for z in 4..7 {
                for x in 4..7 {
                    data[VoxelGrid::index(dims, x, y, z)] = 5;
                }
            }
        }
        let grid = VoxelGrid::dense([10, -4, 20], dims, data);
        let mut emissive = vec![false; 16];
        emissive[5] = true;
        let (vol, stats) = BrickVolume::build(&grid, &cubes(16), &no_water(16), &emissive);

        assert_eq!(stats.emitters, 27 - 1, "the centre voxel is buried");
        assert_eq!(vol.emitters.len(), stats.emitters);
        assert!(vol.emitters.iter().all(|&(_, m)| m == 5));
        // World coordinates carry the grid origin.
        assert!(vol.emitters.contains(&([10 + 4, -4 + 4, 20 + 4], 5)));
        assert!(!vol.emitters.contains(&([10 + 5, -4 + 5, 20 + 5], 5)), "centre excluded");

        // A non-emissive mask leaves the list empty without touching the shell.
        let (vol2, s2) = BrickVolume::build(&grid, &cubes(16), &no_water(16), &[]);
        assert_eq!(s2.emitters, 0);
        assert_eq!(s2.shell_voxels, stats.shell_voxels);
        assert_eq!(vol2.material_at(4, 4, 4), 5);
    }

    /// The popcount rank walk must agree with the dense grid for every shell
    /// voxel, across brick boundaries and with several materials interleaved.
    #[test]
    fn material_lookup_matches_dense_grid_on_the_shell() {
        let dims = [24u32, 24, 24];
        let mut data = vec![0u16; 24 * 24 * 24];
        // A lumpy heightfield, which is what real terrain looks like.
        for z in 0..24u32 {
            for x in 0..24u32 {
                let h = 6 + ((x * 7 + z * 13) % 9);
                for y in 0..h {
                    data[VoxelGrid::index(dims, x, y, z)] = 1 + ((x + y + z) % 5) as u16;
                }
            }
        }
        let grid = VoxelGrid::dense([-8, -8, -8], dims, data);
        let (vol, _) = BrickVolume::build(&grid, &cubes(16), &no_water(16), &[]);

        let solid = |x: i64, y: i64, z: i64| {
            (0..24).contains(&x)
                && (0..24).contains(&y)
                && (0..24).contains(&z)
                && grid.get(x as u32, y as u32, z as u32) != 0
        };

        let mut checked = 0;
        for z in 0..24u32 {
            for y in 0..24u32 {
                for x in 0..24u32 {
                    let dense = grid.get(x, y, z);
                    let (i, j, k) = (x as i64, y as i64, z as i64);
                    let shell = dense != 0
                        && !(solid(i - 1, j, k)
                            && solid(i + 1, j, k)
                            && solid(i, j - 1, k)
                            && solid(i, j + 1, k)
                            && solid(i, j, k - 1)
                            && solid(i, j, k + 1));
                    let got = vol.material_at(x, y, z);
                    if shell {
                        assert_eq!(got, dense, "shell voxel {x},{y},{z}");
                        checked += 1;
                    } else {
                        assert_eq!(got, 0, "non-shell voxel {x},{y},{z} should be absent");
                    }
                }
            }
        }
        assert!(checked > 500, "only {checked} shell voxels checked");
    }

    /// Any ray entering from outside meets a shell voxel first, so the shell mask
    /// is a sufficient occupancy structure. Verified by marching the dense grid
    /// and confirming the first solid cell hit is always present in the volume.
    #[test]
    fn first_solid_voxel_along_any_entering_ray_is_in_the_shell() {
        let dims = [20u32, 20, 20];
        let mut data = vec![0u16; 20 * 20 * 20];
        for z in 2..18 {
            for y in 2..14 {
                for x in 2..18 {
                    data[VoxelGrid::index(dims, x, y, z)] = 3;
                }
            }
        }
        let grid = VoxelGrid::dense([0, 0, 0], dims, data);
        let (vol, _) = BrickVolume::build(&grid, &cubes(16), &no_water(16), &[]);

        // Straight rays down every column from above the terrain.
        for z in 0..20u32 {
            for x in 0..20u32 {
                let first = (0..20).rev().find(|&y| grid.get(x, y, z) != 0);
                if let Some(y) = first {
                    assert_ne!(
                        vol.material_at(x, y, z),
                        0,
                        "first solid voxel from above at {x},{y},{z} was dropped"
                    );
                }
            }
        }
    }
}
