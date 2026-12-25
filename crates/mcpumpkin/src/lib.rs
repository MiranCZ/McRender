//! Minecraft worldgen in-process, via Pumpkin, straight into the bake's types.
//!
//! The pregen path writes a save and reads it back. For a world rendered once
//! and thrown away that is gigabytes of region files nobody keeps, and most of
//! them exist only to feed the far horizon -- which is a heightfield, not
//! blocks. So the two halves are produced differently here:
//!
//! - the voxel window is generated chunk by chunk to the features stage and
//!   written into a [`VoxelGrid`] without touching the disk;
//! - the horizon ring comes from Pumpkin's surface-height estimator, which needs
//!   no chunks at all. It reads low by a roughly constant offset, so it is
//!   calibrated against the window's real surface before use (see
//!   [`Calibration`]).
//!
//! What this is not: vanilla. Pumpkin targets vanilla parity but is its own
//! implementation, and its block survival rules are reduced here (see
//! [`portal`]). The horizon's colour is a per-biome stand-in for the surface
//! block, because the estimator yields a height and nothing above it.

mod portal;
mod save;

pub use save::seed_from_text;

use mcassets::Assets;
use mcbake::{horizon::HorizonField, MapData, VoxelGrid, BIOME_CELL};
use pumpkin_config::lighting::LightingEngineConfig;
use pumpkin_data::{dimension::Dimension, Block, BlockStateId};
use pumpkin_util::world_seed::Seed;
use pumpkin_world::{
    biome::BiomeSupplier,
    chunk_system::{generation::generate_single_chunk_with_radius, Cache, Chunk, StagedChunkEnum},
    generation::{
        generator::{VanillaGenerator, WorldGenerator},
        get_world_gen,
        noise::router::{
            multi_noise_sampler::MultiNoiseSampler,
            surface_height_sampler::{SurfaceHeightEstimateSampler, SurfaceHeightSamplerBuilderOptions},
        },
    },
    ProtoChunk,
};
use rayon::prelude::*;
use std::{
    collections::HashMap,
    sync::atomic::{AtomicUsize, Ordering},
};

/// The Pumpkin revision this was written against, for provenance.
pub const PUMPKIN_REV: &str = "07c5eb10";

pub struct World {
    gen: Box<WorldGenerator>,
}

/// Where the estimator's heights sit relative to the real surface.
///
/// The estimator answers "where does terrain density first turn positive",
/// stepping a whole noise cell at a time, so it lands below the top block by a
/// fairly stable amount (measured: median 15, p90 22 over 1600 columns). The
/// offset is measured per world from the window rather than hardcoded, and
/// separately under canopy, because the save-based ring this replaces took its
/// height from the top of the trees.
#[derive(Clone, Copy, Debug)]
pub struct Calibration {
    pub ground: f32,
    pub canopy: f32,
    pub samples: usize,
}

impl Default for Calibration {
    fn default() -> Self {
        Self { ground: 16.0, canopy: 6.0, samples: 0 }
    }
}

impl World {
    pub fn new(seed: i64) -> Self {
        Self { gen: get_world_gen(Seed(seed as u64), Dimension::OVERWORLD, false, Vec::new(), String::new()) }
    }

    fn noise(&self) -> &VanillaGenerator {
        match self.gen.as_ref() {
            WorldGenerator::Noise(g) => g,
            _ => unreachable!("the overworld generator is always the noise generator"),
        }
    }

    pub fn sea_level(&self) -> i32 {
        self.noise().settings.sea_level
    }

    /// Estimated surface heights on an `n` x `n` lattice spanning
    /// `center ± extent/2`, row-major, offset by the default calibration. Costs
    /// microseconds per sample, so whole candidate windows can be compared
    /// before any of them is generated.
    pub fn sketch(&self, center: [i32; 2], extent: u32, n: u32) -> Vec<f32> {
        let g = self.noise();
        let mut est = estimator(g);
        let step = extent as f32 / n.max(2) as f32;
        let x0 = center[0] as f32 - extent as f32 / 2.0;
        let z0 = center[1] as f32 - extent as f32 / 2.0;
        let ground = Calibration::default().ground;
        (0..n * n)
            .map(|i| {
                let (x, z) = (x0 + (i % n) as f32 * step, z0 + (i / n) as f32 * step);
                est.estimate_height(x as i32, z as i32) as f32 + ground
            })
            .collect()
    }

    /// One chunk with everything but the features that spill over its borders.
    fn terrain(&self, cx: i32, cz: i32) -> Chunk {
        // Radius 1 because the surface stage reads its neighbours' biomes.
        generate_single_chunk_with_radius(&self.gen, &portal::Portal, cx, cz, StagedChunkEnum::Carvers, 1)
    }

    /// Run the features of every chunk from `lo` to `hi` inclusive.
    ///
    /// `chunks` is a row-major grid whose first chunk is `grid.0` and which is
    /// `grid.1` wide. It has to hold the range and one ring around it.
    fn features(
        &self,
        chunks: &mut [Option<Chunk>],
        grid: ([i32; 2], usize),
        lo: [i32; 2],
        hi: [i32; 2],
        progress: &dyn Fn(f32),
    ) {
        let at = |cx: i32, cz: i32| (cz - grid.0[1]) as usize * grid.1 + (cx - grid.0[0]) as usize;
        // Nine phases on a 3x3 lattice: centres in one phase are three chunks
        // apart, so their neighbourhoods never overlap and can run in parallel.
        let lighting = LightingEngineConfig::Default;
        let total = ((hi[0] - lo[0] + 1) * (hi[1] - lo[1] + 1)) as f32;
        let mut done = 0usize;
        for phase in 0..9 {
            let (px, pz) = (phase % 3, phase / 3);
            let mut caches: Vec<Cache> = Vec::new();
            for cz in lo[1]..=hi[1] {
                for cx in lo[0]..=hi[0] {
                    if cx.rem_euclid(3) != px || cz.rem_euclid(3) != pz {
                        continue;
                    }
                    let mut cache = Cache::new(cx - 1, cz - 1, 3);
                    // Pumpkin indexes a cache x-major: dx * size + dz.
                    for dx in -1..=1 {
                        for dz in -1..=1 {
                            cache.chunks.push(chunks[at(cx + dx, cz + dz)].take().expect("chunk taken twice"));
                        }
                    }
                    caches.push(cache);
                }
            }
            caches.par_iter_mut().for_each(|c| {
                assert!(c.advance(StagedChunkEnum::Features, &self.gen, &portal::Portal, &lighting));
            });
            done += caches.len();
            for cache in caches {
                let (x0, z0) = (cache.x, cache.z);
                for (i, c) in cache.chunks.into_iter().enumerate() {
                    let (dx, dz) = ((i / 3) as i32, (i % 3) as i32);
                    chunks[at(x0 + dx, z0 + dz)] = Some(c);
                }
            }
            progress(done as f32 / total);
        }
    }

    /// Generate the window `center ± extent/2` and bake it.
    ///
    /// Features need their neighbours: a tree rooted in one chunk puts leaves in
    /// the next, so a chunk is only finished once all eight neighbours have run
    /// their features too. Pumpkin's single-chunk helper does not do that -- it
    /// runs the centre alone and drops whatever spills over -- so the area is
    /// driven here in two passes over a two-chunk apron: terrain for everything,
    /// then features for the window plus one ring.
    pub fn window(
        &self,
        center: [i32; 2],
        extent: u32,
        y: (i32, i32),
        assets: &Assets,
        progress: &(dyn Fn(&str, f32) + Sync),
    ) -> VoxelGrid {
        let half = extent as i32 / 2;
        let min = [center[0] - half, y.0, center[1] - half];
        let dims = [extent, (y.1 - y.0) as u32, extent];
        let c0 = [min[0].div_euclid(16), min[2].div_euclid(16)];
        let c1 = [(min[0] + extent as i32 - 1).div_euclid(16), (min[2] + extent as i32 - 1).div_euclid(16)];

        const APRON: i32 = 2;
        let g0 = [c0[0] - APRON, c0[1] - APRON];
        let gw = (c1[0] - c0[0] + 1 + 2 * APRON) as usize;
        let gh = (c1[1] - c0[1] + 1 + 2 * APRON) as usize;
        let at = |cx: i32, cz: i32| (cz - g0[1]) as usize * gw + (cx - g0[0]) as usize;

        let done = AtomicUsize::new(0);
        let total = gw * gh;
        let mut chunks: Vec<Option<Chunk>> = (0..total)
            .into_par_iter()
            .map(|i| {
                let (cx, cz) = (g0[0] + (i % gw) as i32, g0[1] + (i / gw) as i32);
                let c = self.terrain(cx, cz);
                let n = done.fetch_add(1, Ordering::Relaxed) + 1;
                if n.is_multiple_of(64) {
                    progress("terrain", n as f32 / total as f32);
                }
                Some(c)
            })
            .collect();

        self.features(
            &mut chunks,
            (g0, gw),
            [c0[0] - 1, c0[1] - 1],
            [c1[0] + 1, c1[1] + 1],
            &|f| progress("features", f),
        );

        let table = StateTable::new(assets);
        let mut data = vec![0u16; dims[0] as usize * dims[1] as usize * dims[2] as usize];
        let biome_dims = [dims[0].div_ceil(BIOME_CELL), dims[2].div_ceil(BIOME_CELL)];
        let mut biomes = vec![0u16; (biome_dims[0] * biome_dims[1]) as usize];
        // Window chunks own disjoint columns of both outputs, the same contract
        // `bake_window` writes under.
        let (base, bbase) = (data.as_mut_ptr() as usize, biomes.as_mut_ptr() as usize);
        progress("baking", 0.0);

        let window: Vec<(i32, i32)> =
            (c0[1]..=c1[1]).flat_map(|cz| (c0[0]..=c1[0]).map(move |cx| (cx, cz))).collect();
        window.par_iter().for_each(|&(cx, cz)| {
            let Some(chunk) = chunks[at(cx, cz)].as_ref() else { return };
            let p: &ProtoChunk = chunk.get_proto_chunk();
            let (height, bottom) = (p.height() as i32, p.bottom_y() as i32);
            let mut top = [i32::MIN; 256];
            for ly in 0..height {
                let wy = bottom + ly;
                for lz in 0..16 {
                    for lx in 0..16 {
                        let mat = table.get(p.get_block_state_raw(lx, ly, lz));
                        if mat == mcassets::AIR {
                            continue;
                        }
                        top[(lz * 16 + lx) as usize] = wy;
                        let (gx, gy, gz) = (cx * 16 + lx - min[0], wy - min[1], cz * 16 + lz - min[2]);
                        if gx < 0 || gy < 0 || gz < 0 || gx >= dims[0] as i32 || gy >= dims[1] as i32 || gz >= dims[2] as i32 {
                            continue;
                        }
                        let off = VoxelGrid::index(dims, gx as u32, gy as u32, gz as u32);
                        // SAFETY: disjoint columns, bounds checked above.
                        unsafe { *(base as *mut u16).add(off) = mat };
                    }
                }
            }
            // Biome at the surface of each 4x4 cell, as the save-based bake does.
            for cell in 0..16i32 {
                let (bx, bz) = (cell % 4, cell / 4);
                let (gx, gz) = (cx * 16 + bx * 4 - min[0], cz * 16 + bz * 4 - min[2]);
                if gx < 0 || gz < 0 {
                    continue;
                }
                let (qx, qz) = (gx as u32 / BIOME_CELL, gz as u32 / BIOME_CELL);
                if qx >= biome_dims[0] || qz >= biome_dims[1] {
                    continue;
                }
                let sy = top[((bz * 4 + 2) * 16 + bx * 4 + 2) as usize].clamp(bottom, bottom + height - 1);
                let biome = p.get_biome((cx * 16 + bx * 4) >> 2, sy >> 2, (cz * 16 + bz * 4) >> 2);
                let id = assets.biomes.id(biome.registry_id).unwrap_or(0);
                // SAFETY: as above.
                unsafe { *(bbase as *mut u16).add((qz * biome_dims[0] + qx) as usize) = id };
            }
        });

        VoxelGrid { min, dims, data, biomes, biome_dims }
    }

    /// Measure the estimator against the real surface of a baked window.
    ///
    /// Water columns are left out: there the map's top is the water surface and
    /// the estimate is the sea floor, and the horizon handles water by sea level
    /// rather than by offset anyway.
    pub fn calibrate(&self, map: &MapData, assets: &Assets) -> Calibration {
        let none = HashMap::new();
        let water = assets.material_for("water", &none);
        let leaves: Vec<u16> = LEAVES.iter().map(|n| assets.material_for(n, &none)).collect();

        let g = self.noise();
        let mut est = estimator(g);
        let (mut ground, mut canopy) = (Vec::new(), Vec::new());
        const STEP: usize = 8;
        for z in (0..map.dims[1] as usize).step_by(STEP) {
            for x in (0..map.dims[0] as usize).step_by(STEP) {
                let i = z * map.dims[0] as usize + x;
                let (h, top) = (map.height[i], map.top[i]);
                if h == MapData::EMPTY || top == water {
                    continue;
                }
                let e = est.estimate_height(map.min[0] + x as i32, map.min[2] + z as i32);
                let d = (h - e) as f32;
                if leaves.contains(&top) {
                    canopy.push(d);
                } else {
                    ground.push(d);
                }
            }
        }
        let mut c = Calibration { samples: ground.len() + canopy.len(), ..Calibration::default() };
        if ground.len() >= 32 {
            c.ground = median(&mut ground);
        }
        if canopy.len() >= 32 {
            c.canopy = (median(&mut canopy) - c.ground).max(0.0);
        }
        c
    }

    /// The horizon ring around `center`, from the estimator alone.
    ///
    /// Same geometry as [`mcbake::horizon::bake_horizon_with`], so the field
    /// drops into the same upload path; only the source of each cell differs.
    pub fn horizon(&self, center: [i32; 2], extent: u32, cell: u32, assets: &Assets, cal: &Calibration) -> HorizonField {
        let cell = cell.clamp(1, 16).next_power_of_two();
        let dims = (extent / cell).max(1).next_power_of_two();
        let span = (dims * cell) as i32;
        let min = [(center[0] - span / 2).div_euclid(16) * 16, (center[1] - span / 2).div_euclid(16) * 16];

        let g = self.noise();
        let sea = g.settings.sea_level;
        let none = HashMap::new();
        let water = assets.material_for("water", &none);
        let mut surface_mats: HashMap<&str, u16> = HashMap::new();
        for b in SURFACES.iter().map(|s| s.1).chain(["grass_block"]) {
            surface_mats.insert(b, assets.material_for(b, &none));
        }

        // Sample first, shade after smoothing: colour and the water test both
        // depend on the smoothed height, not on the raw terrace.
        let n = dims as usize;
        let samples: Vec<(f32, f32, u16, &'static str)> = (0..dims)
            .into_par_iter()
            .flat_map_iter(|gz| {
                let mut est = estimator(g);
                let mut climate = MultiNoiseSampler::generate(&g.base_router.multi_noise);
                let z = min[1] + (gz * cell) as i32 + cell as i32 / 2;
                (0..dims)
                    .map(|gx| {
                        let x = min[0] + (gx * cell) as i32 + cell as i32 / 2;
                        let ground = est.estimate_height(x, z) as f32 + cal.ground;
                        let biome = g.biome_supplier.biome(x >> 2, (ground as i32).max(sea) >> 2, z >> 2, &mut climate);
                        let (_, canopy) = surface_for(biome.registry_id);
                        let lift = if canopy { cal.canopy } else { 0.0 };
                        (ground, lift, assets.biomes.id(biome.registry_id).unwrap_or(0), biome.registry_id)
                    })
                    .collect::<Vec<_>>()
            })
            .collect();

        // The estimator searches a whole noise cell at a time, so every height
        // it returns is a multiple of 8 (all 1600 columns of the measurement).
        // Left alone that is terraces with 8-block walls; a blur about one
        // step wide turns them back into slopes. Biome edges get the same
        // treatment for the canopy lift, which would otherwise be a step too.
        let sigma = (8.0 / cell as f32).max(1.0);
        let ground = blur(&samples.iter().map(|s| s.0).collect::<Vec<_>>(), n, sigma);
        let lift = blur(&samples.iter().map(|s| s.1).collect::<Vec<_>>(), n, sigma);

        let (height, color): (Vec<f32>, Vec<u32>) = (0..n * n)
            .into_par_iter()
            .map(|i| {
                let (_, _, biome_id, biome) = samples[i];
                let (h, mat, wet) = if ground[i] < sea as f32 {
                    // Water blocks fill up to sea level - 1, so their top face
                    // is the plane at sea level.
                    (sea as f32, water, true)
                } else {
                    let (block, _) = surface_for(biome);
                    (ground[i] + lift[i] + 1.0, surface_mats[block], false)
                };
                let c = mcbake::horizon::column_color(assets, mat as usize, biome_id);
                let mut packed = mcbake::horizon::pack_color(c);
                if wet {
                    packed |= mcbake::horizon::FLAG_CELL_WATER;
                }
                (h, packed)
            })
            .unzip();
        HorizonField { min, dims, cell, height, color, hole: [0.0; 4] }
    }
}

fn estimator(g: &VanillaGenerator) -> SurfaceHeightEstimateSampler<'_> {
    let shape = &g.settings.shape;
    let opts = SurfaceHeightSamplerBuilderOptions::new(
        shape.min_y as i32,
        shape.max_y() as i32,
        shape.vertical_cell_block_count() as usize,
    );
    SurfaceHeightEstimateSampler::generate(&g.base_router.surface_estimator, &opts)
}

/// Separable Gaussian over an `n` x `n` row-major grid, clamping at the edges.
fn blur(src: &[f32], n: usize, sigma: f32) -> Vec<f32> {
    let r = (sigma * 3.0).ceil() as isize;
    let kernel: Vec<f32> = (-r..=r).map(|k| (-(k * k) as f32 / (2.0 * sigma * sigma)).exp()).collect();
    let norm: f32 = kernel.iter().sum();
    let pass = |src: &[f32], horizontal: bool| -> Vec<f32> {
        (0..n * n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % n) as isize, (i / n) as isize);
                let mut acc = 0.0;
                for (k, w) in (-r..=r).zip(&kernel) {
                    let (sx, sy) = if horizontal { ((x + k).clamp(0, n as isize - 1), y) } else { (x, (y + k).clamp(0, n as isize - 1)) };
                    acc += w * src[sy as usize * n + sx as usize];
                }
                acc / norm
            })
            .collect()
    };
    pass(&pass(src, true), false)
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(f32::total_cmp);
    v[v.len() / 2]
}

/// A state's properties by name, as a save spells them.
fn properties(id: BlockStateId) -> HashMap<String, String> {
    Block::from_state_id(id)
        .properties(id)
        .map(|p| p.to_props().into_iter().map(|p| (p.key().to_str().to_string(), p.value_str().to_string())).collect())
        .unwrap_or_default()
}

/// Block state id to material id, resolved once for every state Pumpkin knows.
/// A few tens of thousands of entries, against hundreds of millions of lookups.
struct StateTable(Vec<u16>);

impl StateTable {
    fn new(assets: &Assets) -> Self {
        let table = (0..BlockStateId::COUNT)
            .into_par_iter()
            .map(|raw| {
                let Some(id) = BlockStateId::new(raw) else { return mcassets::AIR };
                assets.material_for(Block::from_state_id(id).name, &properties(id))
            })
            .collect();
        Self(table)
    }

    #[inline]
    fn get(&self, id: BlockStateId) -> u16 {
        self.0[id.as_u16() as usize]
    }
}

const LEAVES: &[&str] = &[
    "oak_leaves",
    "spruce_leaves",
    "birch_leaves",
    "jungle_leaves",
    "acacia_leaves",
    "dark_oak_leaves",
    "mangrove_leaves",
    "cherry_leaves",
    "azalea_leaves",
    "flowering_azalea_leaves",
    "pale_oak_leaves",
];

/// The block a biome's surface mostly shows from a distance, and whether that
/// is a canopy rather than the ground. First match wins, so specific names
/// precede the substrings that would also catch them.
const SURFACES: &[(&str, &str, bool)] = &[
    ("pale_garden", "pale_oak_leaves", true),
    ("dappled_forest", "orange_poplar_leaves", true),
    ("dark_forest", "dark_oak_leaves", true),
    ("birch_forest", "birch_leaves", true),
    ("cherry_grove", "cherry_leaves", true),
    ("mangrove_swamp", "mangrove_leaves", true),
    ("jungle", "jungle_leaves", true),
    ("taiga", "spruce_leaves", true),
    ("windswept_forest", "spruce_leaves", true),
    ("forest", "oak_leaves", true),
    ("savanna", "grass_block", false),
    ("badlands", "red_sand", false),
    ("desert", "sand", false),
    ("beach", "sand", false),
    ("snowy", "snow_block", false),
    ("frozen", "snow_block", false),
    ("jagged_peaks", "snow_block", false),
    ("grove", "snow_block", false),
    ("ice_spikes", "snow_block", false),
    ("stony", "stone", false),
    ("gravelly", "gravel", false),
    ("mushroom", "mycelium", false),
];

fn surface_for(biome: &str) -> (&'static str, bool) {
    let b = biome.strip_prefix("minecraft:").unwrap_or(biome);
    SURFACES
        .iter()
        .find(|(k, _, _)| b.contains(k))
        .map(|&(_, block, canopy)| (block, canopy))
        .unwrap_or(("grass_block", false))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_blur_turns_a_terrace_into_a_slope_and_keeps_its_level() {
        let n = 32;
        let src: Vec<f32> = (0..n * n).map(|i| if i % n < n / 2 { 64.0 } else { 72.0 }).collect();
        let out = blur(&src, n, 2.0);
        let row: Vec<f32> = (0..n).map(|x| out[5 * n + x]).collect();
        assert!(row.windows(2).all(|w| w[1] - w[0] < 2.5), "still a wall: {row:?}");
        assert!((row[0] - 64.0).abs() < 1e-3 && (row[n - 1] - 72.0).abs() < 1e-3);
    }

    #[test]
    fn specific_biomes_win_over_the_substrings_that_contain_them() {
        assert_eq!(surface_for("dark_forest"), ("dark_oak_leaves", true));
        assert_eq!(surface_for("dappled_forest"), ("orange_poplar_leaves", true));
        assert_eq!(surface_for("birch_forest"), ("birch_leaves", true));
        assert_eq!(surface_for("old_growth_spruce_taiga"), ("spruce_leaves", true));
        assert_eq!(surface_for("minecraft:desert"), ("sand", false));
        assert_eq!(surface_for("plains"), ("grass_block", false));
        assert_eq!(surface_for("eroded_badlands"), ("red_sand", false));
    }
}
