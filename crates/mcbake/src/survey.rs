//! A whole save at one cell per chunk, for choosing which window to bake.
//!
//! Deliberately a different thing from [`crate::MapData`], not a coarser one:
//! that is per block column over the baked window and needs the compiled asset
//! table, this is per chunk over the entire save and needs no assets at all.
//! Conflating them would drag a 90 MiB atlas into the step whose whole purpose
//! is to run *before* one has been compiled.
//!
//! It reads heightmaps rather than block data. A chunk deserialized as
//! [`mcanvil::chunk::ChunkSurface`] never constructs its section palettes, which
//! is the difference between a survey that is worth running on a 15 GB save and
//! one that is not.

use crate::{cache, BakeOptions, Phase};
use anyhow::{Context, Result};
use mcanvil::{
    chunk::ChunkSurface,
    paths::{region_dir, region_files, save_root, Dimension},
    region::{Region, Skipped},
};
use rayon::prelude::*;
use std::{
    path::Path,
    sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    },
};

/// Stops at the surface of a fluid.
const MOTION_BLOCKING: &str = "MOTION_BLOCKING";
/// Ignores fluids entirely, so it is the bed of a lake rather than its surface.
const OCEAN_FLOOR: &str = "OCEAN_FLOOR";

const CACHE_MAGIC: u32 = 0x4d43_5330; // "MCS0"
const CACHE_VERSION: u32 = 1;

/// One cell per chunk, over whatever area the save actually has generated.
pub struct SurveyMap {
    /// Chunk coordinates of cell (0,0).
    pub min: [i32; 2],
    /// Cells in x and z. Not square: a save is whatever shape it was generated.
    pub dims: [u32; 2],
    /// Mean surface height per chunk, [`SurveyMap::EMPTY`] where no full chunk
    /// exists. `i16` because Minecraft's own range is -64..320 and the map is
    /// millions of cells on a large save.
    pub height: Vec<i16>,
    /// Highest minus lowest column, saturated at 255: a 384-block cliff and a
    /// 255-block cliff are the same answer to the question being asked.
    pub relief: Vec<u8>,
    /// How much of the chunk is under a fluid, 0..=255.
    pub water: Vec<u8>,
}

impl SurveyMap {
    /// No full chunk here. Far below the world floor, so it can never be
    /// confused with real terrain.
    pub const EMPTY: i16 = i16::MIN;

    pub fn cells(&self) -> usize {
        self.dims[0] as usize * self.dims[1] as usize
    }

    fn index(&self, cx: i32, cz: i32) -> Option<usize> {
        let (x, z) = (cx - self.min[0], cz - self.min[1]);
        if x < 0 || z < 0 || x >= self.dims[0] as i32 || z >= self.dims[1] as i32 {
            return None;
        }
        Some(z as usize * self.dims[0] as usize + x as usize)
    }

    /// Chunk-space bounds as world blocks, `[x0, z0, x1, z1]`.
    pub fn world_bounds(&self) -> [i32; 4] {
        [
            self.min[0] * 16,
            self.min[1] * 16,
            (self.min[0] + self.dims[0] as i32) * 16,
            (self.min[1] + self.dims[1] as i32) * 16,
        ]
    }

    /// Whether a chunk resolved at all.
    pub fn at(&self, cx: i32, cz: i32) -> Option<(i16, u8, u8)> {
        let i = self.index(cx, cz)?;
        (self.height[i] != Self::EMPTY).then(|| (self.height[i], self.relief[i], self.water[i]))
    }

    pub fn resolved(&self) -> usize {
        self.height.iter().filter(|&&h| h != Self::EMPTY).count()
    }
}

/// Per-chunk statistics, computed from heightmaps alone.
struct ChunkStat {
    coord: [i32; 2],
    height: i16,
    relief: u8,
    water: u8,
}

/// Reduce one chunk's heightmaps to the three numbers a map cell holds.
///
/// Returns `None` when the chunk carries no heightmaps, which is not an error --
/// it is what a chunk written by something other than vanilla worldgen looks
/// like, and the cell simply stays empty.
fn stat(chunk: &ChunkSurface) -> Option<ChunkStat> {
    let solid = chunk.heights(OCEAN_FLOOR)?;
    // A save that stopped writing MOTION_BLOCKING still gets height and relief;
    // only the water fraction goes away.
    let surface = chunk.heights(MOTION_BLOCKING);

    let mut sum = 0i64;
    let (mut lo, mut hi) = (i32::MAX, i32::MIN);
    let mut wet = 0u32;
    for (i, &h) in solid.iter().enumerate() {
        sum += h as i64;
        lo = lo.min(h);
        hi = hi.max(h);
        // Fluid where the motion-blocking surface stands above the floor that
        // ignores fluids. Measured against a real chunk rather than assumed --
        // see `dump_chunk`'s decoded heightmap dump.
        if surface.as_ref().is_some_and(|s| s[i] > h) {
            wet += 1;
        }
    }

    Some(ChunkStat {
        coord: [chunk.x_pos, chunk.z_pos],
        height: (sum / 256).clamp(i16::MIN as i64 + 1, i16::MAX as i64) as i16,
        relief: (hi - lo).clamp(0, 255) as u8,
        water: (wet * 255 / 256) as u8,
    })
}

/// Survey every generated chunk in a save.
pub fn survey(save: &Path, opts: &BakeOptions<'_>) -> Result<SurveyMap> {
    let root = save_root(save);
    let dir = region_dir(&root, Dimension::Overworld)
        .with_context(|| format!("no overworld region dir under {}", root.display()))?;
    let files = region_files(&dir)?;
    anyhow::ensure!(!files.is_empty(), "{} has no region files", dir.display());

    let done = AtomicUsize::new(0);
    let failure = OnceLock::new();
    let total = files.len();
    opts.at(Phase::Regions { done: 0, total, chunks: 0 });

    // Collected per region rather than written into a shared grid: the extent is
    // not known until every region has been read, and a region is at most 1024
    // small structs.
    let per_region: Vec<Vec<ChunkStat>> = files
        .par_iter()
        .map(|(_, _, path)| {
            if opts.cancelled() {
                return Vec::new();
            }
            let mut out = Vec::new();
            if let Ok(region) = Region::open(path) {
                if let Ok(present) = region.present() {
                    for (cx, cz) in present {
                        // One bad chunk never kills a survey, the same rule the
                        // bake follows.
                        match region.read_surface(cx, cz) {
                            Ok(c) => out.extend(stat(&c)),
                            Err(Skipped::Failed(e)) => {
                                let _ = failure.set(format!("{e:#}"));
                            }
                            Err(_) => {}
                        }
                    }
                }
            }
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            opts.at(Phase::Regions { done: n, total, chunks: out.len() });
            out
        })
        .collect();

    anyhow::ensure!(!opts.cancelled(), "survey cancelled");

    let stats: Vec<ChunkStat> = per_region.into_iter().flatten().collect();
    if stats.is_empty() {
        match failure.into_inner() {
            Some(why) => anyhow::bail!("could not read any chunk in {}: {why}", dir.display()),
            None => anyhow::bail!("{} has no fully generated chunks", dir.display()),
        }
    }

    let (mut x0, mut z0, mut x1, mut z1) = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
    for s in &stats {
        x0 = x0.min(s.coord[0]);
        z0 = z0.min(s.coord[1]);
        x1 = x1.max(s.coord[0]);
        z1 = z1.max(s.coord[1]);
    }
    let dims = [(x1 - x0 + 1) as u32, (z1 - z0 + 1) as u32];

    let mut map = SurveyMap {
        min: [x0, z0],
        dims,
        height: vec![SurveyMap::EMPTY; (dims[0] * dims[1]) as usize],
        relief: vec![0; (dims[0] * dims[1]) as usize],
        water: vec![0; (dims[0] * dims[1]) as usize],
    };
    for s in &stats {
        let Some(i) = map.index(s.coord[0], s.coord[1]) else { continue };
        map.height[i] = s.height;
        map.relief[i] = s.relief;
        map.water[i] = s.water;
    }
    Ok(map)
}

/// A window worth baking, as [`score_windows`] ranks them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Candidate {
    /// Centre in world blocks, ready to hand to `--center`.
    pub center: [i32; 2],
    pub score: f32,
    pub relief: f32,
    pub water: f32,
}

/// Rank square windows by how interesting they look.
///
/// A mediocre location under a great renderer loses to a great location under a
/// mediocre one, so this is high leverage for its size. Moved out of the scout
/// example so it can be tested against a map with known contents rather than
/// eyeballed on stdout.
pub fn score_windows(map: &SurveyMap, half_chunks: i32, stride: i32) -> Vec<Candidate> {
    let half = half_chunks.max(1);
    let stride = stride.max(1);
    let mut out = Vec::new();

    let mut cz = map.min[1] + half;
    while cz + half < map.min[1] + map.dims[1] as i32 {
        let mut cx = map.min[0] + half;
        while cx + half < map.min[0] + map.dims[0] as i32 {
            let (mut n, mut relief, mut water, mut height) = (0u32, 0f32, 0f32, 0f32);
            for z in cz - half..=cz + half {
                for x in cx - half..=cx + half {
                    let Some((h, r, w)) = map.at(x, z) else { continue };
                    n += 1;
                    relief += r as f32;
                    water += w as f32 / 255.0;
                    height += h as f32;
                }
            }
            // Require the window to be essentially fully generated: a half-empty
            // one scores well on relief simply by having a cliff at its edge.
            let want = ((2 * half + 1) * (2 * half + 1)) as u32;
            if n * 10 >= want * 9 {
                let (relief, water, height) =
                    (relief / n as f32, water / n as f32, height / n as f32);
                // Some water is worth a great deal and all water is worth
                // nothing, so the bonus peaks at roughly a shoreline.
                let shore = 1.0 - (water - 0.28).abs() / 0.28;
                out.push(Candidate {
                    center: [cx * 16 + 8, cz * 16 + 8],
                    score: relief * 0.45 + shore.max(0.0) * 24.0 + height * 0.02,
                    relief,
                    water,
                });
            }
            cx += stride;
        }
        cz += stride;
    }
    out.sort_by(|a, b| b.score.total_cmp(&a.score));
    out
}

// ---------------------------------------------------------------------------
// Disk cache
// ---------------------------------------------------------------------------

/// Keyed on the region files' identity, so an edited world re-surveys and a
/// second run over an untouched one does not.
pub fn cache_key(save: &Path) -> Result<u64> {
    let root = save_root(save);
    let identity = cache::region_identity(&root)
        .with_context(|| format!("no overworld region dir under {}", root.display()))?;
    let mut h = cache::Fnv::new();
    h.eat(b"survey");
    h.eat(&CACHE_VERSION.to_le_bytes());
    h.eat(&identity.to_le_bytes());
    Ok(h.finish())
}

pub fn load_cached(path: &Path) -> Option<SurveyMap> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 24 {
        return None;
    }
    let w = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    if w(0) != CACHE_MAGIC || w(1) != CACHE_VERSION {
        return None;
    }
    let min = [w(2) as i32, w(3) as i32];
    let dims = [w(4), w(5)];
    let n = dims[0] as usize * dims[1] as usize;
    // 2 bytes of height plus one each of relief and water.
    if bytes.len() != 24 + n * 4 {
        return None;
    }
    let h0 = 24;
    let height = (0..n)
        .map(|i| i16::from_le_bytes([bytes[h0 + i * 2], bytes[h0 + i * 2 + 1]]))
        .collect();
    let r0 = h0 + n * 2;
    Some(SurveyMap {
        min,
        dims,
        height,
        relief: bytes[r0..r0 + n].to_vec(),
        water: bytes[r0 + n..r0 + 2 * n].to_vec(),
    })
}

pub fn save_cached(map: &SurveyMap, path: &Path) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut out = Vec::with_capacity(24 + map.cells() * 4);
    for v in [CACHE_MAGIC, CACHE_VERSION, map.min[0] as u32, map.min[1] as u32, map.dims[0], map.dims[1]]
    {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for h in &map.height {
        out.extend_from_slice(&h.to_le_bytes());
    }
    out.extend_from_slice(&map.relief);
    out.extend_from_slice(&map.water);
    std::fs::write(path, out).with_context(|| format!("writing {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(dims: [u32; 2]) -> SurveyMap {
        let n = (dims[0] * dims[1]) as usize;
        SurveyMap {
            min: [-2, -3],
            dims,
            height: vec![64; n],
            relief: vec![1; n],
            water: vec![0; n],
        }
    }

    #[test]
    fn a_cache_round_trip_preserves_the_map() {
        let dir = std::env::temp_dir().join(format!("mcbake-survey-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("s.bin");

        let mut m = flat([5, 4]);
        m.height[7] = SurveyMap::EMPTY;
        m.relief[3] = 200;
        m.water[9] = 255;

        save_cached(&m, &path).unwrap();
        let back = load_cached(&path).expect("round trip");
        assert_eq!(back.min, m.min);
        assert_eq!(back.dims, m.dims);
        assert_eq!(back.height, m.height);
        assert_eq!(back.relief, m.relief);
        assert_eq!(back.water, m.water);
        assert_eq!(back.at(-2, -3), Some((64, 1, 0)));

        // A truncated file is a miss, not a panic.
        std::fs::write(&path, [0u8; 8]).unwrap();
        assert!(load_cached(&path).is_none());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn cells_outside_the_map_resolve_to_nothing() {
        let m = flat([3, 3]);
        assert!(m.at(-2, -3).is_some());
        assert!(m.at(0, -1).is_some());
        assert!(m.at(-3, -3).is_none(), "west of the map");
        assert!(m.at(1, -3).is_none(), "east of the map");
        assert!(m.at(-2, 0).is_none(), "south of the map");
        assert_eq!(m.world_bounds(), [-32, -48, 16, 0]);
    }

    /// The whole point of scoring: pick the interesting place, not the flat one.
    #[test]
    fn scoring_prefers_relief_and_a_shoreline_over_a_featureless_plain() {
        let dims = [24u32, 8];
        let n = (dims[0] * dims[1]) as usize;
        let mut m = SurveyMap {
            min: [0, 0],
            dims,
            height: vec![64; n],
            relief: vec![0; n],
            water: vec![0; n],
        };
        // A cliffy, part-flooded strip on the east side.
        for z in 0..dims[1] {
            for x in 16..dims[0] {
                let i = (z * dims[0] + x) as usize;
                m.relief[i] = 40;
                m.water[i] = if x % 4 == 0 { 255 } else { 0 };
            }
        }

        let best = score_windows(&m, 3, 2).first().copied().expect("a candidate");
        assert!(best.center[0] >= 16 * 16, "picked the flat half: {best:?}");
        assert!(best.relief > 30.0, "{best:?}");
    }

    /// A window hanging off the generated area scores on its own emptiness
    /// otherwise -- the edge reads as a cliff.
    #[test]
    fn a_mostly_ungenerated_window_is_not_a_candidate() {
        let dims = [9u32, 9];
        let n = (dims[0] * dims[1]) as usize;
        let mut m = SurveyMap {
            min: [0, 0],
            dims,
            height: vec![SurveyMap::EMPTY; n],
            relief: vec![0; n],
            water: vec![0; n],
        };
        // One resolved chunk in the middle of nothing.
        m.height[(4 * 9 + 4) as usize] = 70;

        assert!(score_windows(&m, 3, 1).is_empty());
    }
}
