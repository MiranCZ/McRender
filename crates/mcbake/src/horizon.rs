//! A coarse 2.5D heightfield of the world far outside the voxel window.
//!
//! The voxel bubble is bounded by RAM: a dense grid costs `extent^2 * y_range`
//! block slots, so the window stops within a couple of kilometres and the world
//! visibly ends there. A heightfield costs one column instead of a column of
//! blocks -- six bytes against five hundred -- so the same memory reaches ten
//! times further, which is enough for atmospheric haze to close the horizon on
//! its own rather than for terrain to stop mid-air.
//!
//! What it gives up is everything a height cannot express: overhangs, caves,
//! anything under the surface. At the distances this covers, one block is a
//! fraction of a pixel and none of that is visible.

use crate::cache::{region_identity, Fnv};
use crate::{chunk_biome, BakeOptions, MapData, Phase};
use anyhow::{Context, Result};
use mcanvil::{
    paths::{region_dir, region_files, save_root, Dimension},
    region::Region,
};
use mcassets::{material, Assets};
use rayon::prelude::*;
use std::{
    path::Path,
    sync::atomic::{AtomicUsize, Ordering},
};

/// Height of a cell no column resolved. Far below any real terrain, so a
/// `ray.y <= height` test simply never fires and the marcher skips the cell --
/// no separate emptiness test on the hot path.
pub const NO_DATA: f32 = -1.0e30;

/// Fixed header size, in u32 words: eight scalars, then [`MAX_LEVELS`] mip
/// offsets, then the hole rectangle. Sized for the largest grid so the leaf data
/// always starts at the same offset -- at 4096 cells the offsets alone reach
/// word 21, so a tighter header would have the two collide silently.
pub const HEADER_WORDS: usize = 32;

/// A 2048-cell ring needs 12; the cap only bounds the header.
const MAX_LEVELS: usize = 16;

/// A column standing more than this far above its cell's median is not terrain,
/// it is a floating island or a spire. Taking it would raise the whole cell and,
/// worse, raise the mip level above it, forcing the marcher to descend over a
/// wide area for one column of stone.
const OUTLIER_RISE: f32 = 24.0;

/// Fraction of the ring's half-extent at which terrain starts fading into haze.
/// The ring has to end somewhere; ending it with a dissolve rather than a cut is
/// what keeps the fix independent of whether the fog knob happens to be up.
const FADE_FROM: f32 = 0.82;

const CACHE_MAGIC: u32 = 0x4d43_4830; // "MCH0"
/// A ring stores baked colours, not material ids, so it goes stale whenever the
/// colour a material resolves to moves. Bumped when models became element lists
/// and a block's colour started coming from the face its top element declares,
/// again when tints were decoded as the window's are, and again when blocks
/// 26.4.1 saves by name alone got their default properties back, and when water
/// with a plant in it became water.
const CACHE_VERSION: u32 = 8;

/// Surface heights and colours on a square grid of `cell`-block cells.
pub struct HorizonField {
    /// World x,z of cell (0,0).
    pub min: [i32; 2],
    /// Cells per side. Always a power of two, so the mip chain is exact.
    pub dims: u32,
    /// Blocks per cell.
    pub cell: u32,
    /// World Y of the *top* of the surface block, so it is the plane a ray
    /// intersects rather than the block's own coordinate. [`NO_DATA`] if none.
    pub height: Vec<f32>,
    /// The voxel window [`punch`] cleared, as min x, min z, max x, max z. The
    /// marcher jumps this interval outright instead of stepping across cells it
    /// knows are blank -- at the default window that is two thousand blocks of
    /// nothing, and the step budget is better spent on terrain.
    pub hole: [f32; 4],
    /// Gamma-2.0 encoded rgb in the low three bytes, flags in the high byte.
    /// Gamma 2.0 rather than sRGB because a storage buffer gets no hardware
    /// decode, and squaring in the shader is an exact inverse of the square
    /// root here -- an sRGB round trip through eight bits would not be.
    pub color: Vec<u32>,
}

/// Set on a cell whose surface is mostly water, so the shader can give it the
/// same Fresnel sky mix the voxel water gets instead of a flat blue.
pub const FLAG_CELL_WATER: u32 = 1 << 24;

/// Linear rgb in the ring's own encoding; see [`HorizonField::color`].
pub fn pack_color(c: [f32; 3]) -> u32 {
    c.iter().enumerate().fold(0, |p, (i, v)| {
        p | ((v.clamp(0.0, 1.0).sqrt() * 255.0 + 0.5) as u32) << (i * 8)
    })
}

fn unpack_color(p: u32) -> [f32; 3] {
    std::array::from_fn(|i| ((p >> (i * 8) & 0xff) as f32 / 255.0).powi(2))
}

/// How far outside the voxel window [`HorizonField::stitch`] reaches, in blocks.
/// Long enough that a correction of a few tens of blocks reads as a hillside.
const STITCH_REACH: f32 = 160.0;

impl HorizonField {
    pub fn cells(&self) -> usize {
        self.dims as usize * self.dims as usize
    }

    /// Highest surface anywhere, for the marcher's "ray is above everything and
    /// climbing" early out.
    pub fn max_y(&self) -> f32 {
        self.height.par_iter().copied().reduce(|| NO_DATA, f32::max)
    }

    pub fn resolved(&self) -> usize {
        self.height.par_iter().filter(|h| **h != NO_DATA).count()
    }

    /// Bend a ring that was *estimated* to meet the voxel window it surrounds.
    ///
    /// A surveyed ring is made of the same columns as the window and needs none
    /// of this. An estimated one is right only on average: at any one point of
    /// the border it can stand tens of blocks above or below the terrain it is
    /// supposed to continue, which shows as a flat-coloured slab behind the last
    /// real block. So each cell near the window takes the error measured at the
    /// closest point of the border, fading to nothing over [`STITCH_REACH`], and
    /// its colour fades from the border's the same way.
    ///
    /// Run it before [`punch`](Self::punch): the error is read from ring cells
    /// inside the window. Returns the mean height gap along the border, before
    /// and after.
    pub fn stitch(&mut self, map: &MapData, assets: &Assets, water: u16, sea: f32) -> (f32, f32) {
        let (n, cell) = (self.dims as i32, self.cell as i32);
        let lo = [map.min[0], map.min[2]];
        let hi = [lo[0] + map.dims[0] as i32 - 1, lo[1] + map.dims[1] as i32 - 1];
        let water_rgb = |x: i32, z: i32| column_color(assets, water as usize, map.biome_at(x, z));

        // The border as the ring should see it: averaged over a patch that grows
        // with distance, so one tree at the edge does not become a long ridge.
        let border = |x: i32, z: i32, r: i32| {
            let (mut h, mut rgb, mut land, mut k) = (0.0f32, [0.0f32; 3], 0.0f32, 0.0f32);
            for i in 0..25 {
                let px = (x + (i % 5 - 2) * r / 2).clamp(lo[0], hi[0]);
                let pz = (z + (i / 5 - 2) * r / 2).clamp(lo[1], hi[1]);
                let c = ((pz - lo[1]) as u32 * map.dims[0] + (px - lo[0]) as u32) as usize;
                if map.height[c] == MapData::EMPTY {
                    continue;
                }
                h += map.height[c] as f32 + 1.0;
                k += 1.0;
                if map.top[c] != water {
                    let s = column_color(assets, map.top[c] as usize, map.biome_at(px, pz));
                    (0..3).for_each(|j| rgb[j] += s[j]);
                    land += 1.0;
                }
            }
            (k > 0.0).then(|| (h / k, (land > 0.0).then(|| rgb.map(|v| v / land))))
        };

        let raw = self.height.clone();
        let raw_at = |x: i32, z: i32| {
            let (cx, cz) = ((x - self.min[0]).div_euclid(cell), (z - self.min[1]).div_euclid(cell));
            let inside = cx >= 0 && cz >= 0 && cx < n && cz < n;
            inside.then(|| raw[(cz * n + cx) as usize]).filter(|&h| h != NO_DATA)
        };

        let min = self.min;
        let (sum_before, sum_after, count) = self
            .height
            .par_iter_mut()
            .zip(&mut self.color)
            .enumerate()
            .map(|(i, (height, color))| {
                let none = (0.0f64, 0.0f64, 0usize);
                let x = min[0] + (i as i32 % n) * cell + cell / 2;
                let z = min[1] + (i as i32 / n) * cell + cell / 2;
                let (ex, ez) = (x.clamp(lo[0], hi[0]), z.clamp(lo[1], hi[1]));
                let d = (((x - ex).pow(2) + (z - ez).pow(2)) as f32).sqrt();
                if d == 0.0 || d >= STITCH_REACH || *height == NO_DATA {
                    return none;
                }
                let Some((real, land)) = border(ex, ez, 4 + d as i32 / 4) else { return none };
                let Some(guess) = raw_at(ex, ez) else { return none };
                let t = 1.0 - d / STITCH_REACH;
                let w = t * t * (3.0 - 2.0 * t);

                let before = *height;
                let h = before + (real - guess) * w;
                let was_wet = *color & FLAG_CELL_WATER != 0;
                if h <= sea + 0.5 {
                    *height = sea;
                    if !was_wet {
                        *color = pack_color(water_rgb(ex, ez)) | FLAG_CELL_WATER;
                    }
                } else {
                    *height = h;
                    if let Some(land) = land {
                        // A cell lifted out of the water has no land colour of
                        // its own to blend from.
                        let own = if was_wet { land } else { unpack_color(*color) };
                        *color = pack_color(std::array::from_fn(|j| own[j] + (land[j] - own[j]) * w));
                    } else if was_wet {
                        *height = sea;
                    }
                }
                if d <= cell as f32 {
                    ((before - real).abs() as f64, (*height - real).abs() as f64, 1)
                } else {
                    none
                }
            })
            .reduce(|| (0.0, 0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1, a.2 + b.2));
        let k = count.max(1) as f64;
        ((sum_before / k) as f32, (sum_after / k) as f32)
    }

    /// Blank every cell lying wholly inside the voxel window.
    ///
    /// Without this the ring is a second, coarser copy of terrain the path
    /// tracer already renders properly, and any ray that leaves the voxel volume
    /// through its top or bottom face -- or gets truncated by `max_dist` inside
    /// it -- would paint flat heightfield colour over the real thing. Cells that
    /// merely straddle the boundary keep their data: they are partly outside,
    /// and their heights are what makes the seam continuous.
    pub fn punch(&mut self, center_xz: [i32; 2], extent_xz: u32) {
        let half = extent_xz as i32 / 2;
        let (lo_x, lo_z) = (center_xz[0] - half, center_xz[1] - half);
        let (hi_x, hi_z) = (lo_x + extent_xz as i32, lo_z + extent_xz as i32);
        let cell = self.cell as i32;

        for cz in 0..self.dims {
            let z0 = self.min[1] + cz as i32 * cell;
            if z0 < lo_z || z0 + cell > hi_z {
                continue;
            }
            for cx in 0..self.dims {
                let x0 = self.min[0] + cx as i32 * cell;
                if x0 < lo_x || x0 + cell > hi_x {
                    continue;
                }
                self.height[(cz * self.dims + cx) as usize] = NO_DATA;
            }
        }
        self.hole = [lo_x as f32, lo_z as f32, hi_x as f32, hi_z as f32];
    }

    /// Pack into the single storage buffer the shader reads: header, then leaf
    /// cells, then a maximum-height mip chain.
    ///
    /// The chain is what makes a near-horizon ray affordable. Such a ray runs
    /// for kilometres just above the canopy, so a flat march would test every
    /// cell it crosses; against a max pyramid it skips whole regions in one
    /// step and only descends where terrain can actually reach it.
    pub fn to_words(&self) -> Vec<u32> {
        let n = self.dims as usize;
        let levels = (self.dims.trailing_zeros() as usize + 1).min(MAX_LEVELS);

        // Level 0's maxima are the leaf heights themselves; the chain stores 1..L.
        let mut mips: Vec<Vec<f32>> = Vec::with_capacity(levels);
        mips.push(Vec::new());
        let mut prev = self.height.clone();
        let mut pn = n;
        for _ in 1..levels {
            let cn = pn / 2;
            let mut cur = vec![NO_DATA; cn * cn];
            for z in 0..cn {
                for x in 0..cn {
                    let a = prev[(z * 2) * pn + x * 2];
                    let b = prev[(z * 2) * pn + x * 2 + 1];
                    let c = prev[(z * 2 + 1) * pn + x * 2];
                    let d = prev[(z * 2 + 1) * pn + x * 2 + 1];
                    cur[z * cn + x] = a.max(b).max(c).max(d);
                }
            }
            mips.push(cur.clone());
            prev = cur;
            pn = cn;
        }

        let leaf_off = HEADER_WORDS;
        let mut offs = vec![0u32; levels];
        let mut at = leaf_off + n * n * 2;
        for (l, m) in mips.iter().enumerate().skip(1) {
            offs[l] = at as u32;
            at += m.len();
        }

        let half_blocks = (self.dims * self.cell) as f32 * 0.5;
        let mut w = vec![0u32; HEADER_WORDS];
        w[0] = self.min[0] as u32;
        w[1] = self.min[1] as u32;
        w[2] = self.dims;
        w[3] = self.cell;
        w[4] = levels as u32;
        w[5] = self.max_y().to_bits();
        w[6] = (half_blocks * FADE_FROM).to_bits();
        w[7] = half_blocks.to_bits();
        w[8..8 + levels].copy_from_slice(&offs);
        for (i, v) in self.hole.iter().enumerate() {
            w[8 + MAX_LEVELS + i] = v.to_bits();
        }

        w.reserve(at - HEADER_WORDS);
        for (h, c) in self.height.iter().zip(&self.color) {
            // Still water stands eight ninths of a block high.
            let h = if c & FLAG_CELL_WATER != 0 && *h != NO_DATA { h - 1.0 / 9.0 } else { *h };
            w.push(h.to_bits());
            w.push(*c);
        }
        for m in mips.iter().skip(1) {
            w.extend(m.iter().map(|h| h.to_bits()));
        }
        debug_assert_eq!(w.len(), at);
        w
    }

    /// The buffer bound when there is no ring at all. `dims == 0` is the
    /// shader's skip test, and a full-size header means it is never an
    /// out-of-bounds read that has to be relied on to return zero.
    pub fn empty_words() -> Vec<u32> {
        vec![0u32; HEADER_WORDS]
    }
}

/// Header words that say where a [`FarSun`] table is: its offset, its size along
/// x and z in the halves of a word, and the blocks per entry.
const FAR_SUN: usize = 8 + MAX_LEVELS + 4;

/// The shadow the ring throws on the window.
///
/// All of the ring stands to one side of the window, so along the sun's bearing
/// its shadow over any point is a single height: what is below is dark, what is
/// above is lit. One table of those heights per position of the sun answers every
/// shadow ray that leaves the window, without a ray.
pub struct FarSun {
    heights: Vec<f32>,
    min: [f32; 2],
    dims: usize,
    cell: f32,
    max_y: f32,
    /// The window's corner and floor, and how the table lies over it.
    window: [f32; 3],
    size: [usize; 2],
    step: f32,
    /// Where in the ring's words it goes.
    pub offset: usize,
}

impl FarSun {
    /// Entries along the longer side of the window. What casts these shadows is
    /// far off, and so are their edges soft.
    const SIDE: f32 = 128.0;

    /// Makes room for the table at the end of the packed `ring`, or returns
    /// `None` if there is no ring.
    pub fn new(ring: &mut Vec<u32>, min: [i32; 3], dims: [u32; 3]) -> Option<Self> {
        if ring[2] == 0 {
            return None;
        }
        let n = ring[2] as usize;
        let heights = (0..n * n).map(|i| f32::from_bits(ring[HEADER_WORDS + i * 2])).collect();
        let step = (dims[0].max(dims[2]) as f32 / Self::SIDE).max(ring[3] as f32);
        let size = [dims[0], dims[2]].map(|d| (d as f32 / step).ceil() as usize);
        let offset = ring.len();
        ring[FAR_SUN] = offset as u32;
        ring[FAR_SUN + 1] = (size[0] | size[1] << 16) as u32;
        ring[FAR_SUN + 2] = step.to_bits();
        let floor = min[1] as f32 - 16.0;
        ring.extend(std::iter::repeat_n([floor.to_bits(), 1f32.to_bits()], size[0] * size[1]).flatten());
        Some(Self {
            heights,
            min: [ring[0] as i32 as f32, ring[1] as i32 as f32],
            dims: n,
            cell: ring[3] as f32,
            max_y: f32::from_bits(ring[5]),
            window: [min[0] as f32, floor, min[2] as f32],
            size,
            step,
            offset,
        })
    }

    /// For a sun towards `sun` with a disc `radius` radians across the half: the
    /// height of the shadow at every entry, and half the height its edge takes.
    pub fn table(&self, sun: [f32; 3], radius: f32) -> Vec<[f32; 2]> {
        let flat = sun[0].hypot(sun[2]);
        let [x0, floor, z0] = self.window;
        // A sun straight up casts nothing this far, and one that is down no light.
        if sun[1] <= 0.0 || flat < 1e-3 {
            return vec![[floor, 1.0]; self.size[0] * self.size[1]];
        }
        let (dir, rise) = ([sun[0] / flat, sun[2] / flat], sun[1] / flat);
        (0..self.size[0] * self.size[1])
            .into_par_iter()
            .map(|i| {
                let at = [x0 + ((i % self.size[0]) as f32 + 0.5) * self.step, z0 + ((i / self.size[0]) as f32 + 0.5) * self.step];
                let (mut high, mut far) = (floor, 0.0f32);
                let mut s = self.cell * 0.5;
                // Until even the tallest thing there is would shade nothing new.
                while self.max_y - s * rise > high {
                    let c = [0, 1].map(|k| (at[k] + dir[k] * s - self.min[k]) / self.cell);
                    if c.iter().any(|c| *c < 0.0 || *c >= self.dims as f32) {
                        break;
                    }
                    let h = self.heights[c[1] as usize * self.dims + c[0] as usize] - s * rise;
                    if h > high {
                        (high, far) = (h, s);
                    }
                    s += self.cell;
                }
                [high, (far * radius * (1.0 + rise * rise)).max(0.5)]
            })
            .collect()
    }
}

/// Survey `extent_blocks` of world around `center_xz` into `cell`-block columns.
///
/// `extent_blocks` is rounded up so the grid is a power of two, and the origin is
/// snapped to a chunk so every cell lies inside exactly one chunk -- which is
/// what lets chunks write the grid in parallel without locking.
pub fn bake_horizon(
    save: &Path,
    center_xz: [i32; 2],
    extent_blocks: u32,
    cell: u32,
    assets: &Assets,
) -> Result<HorizonField> {
    bake_horizon_with(save, center_xz, extent_blocks, cell, assets, &BakeOptions::default())
}

/// [`bake_horizon`], reporting progress and honouring cancellation.
///
/// A ring at the default 8192 blocks surveys a couple of hundred region files,
/// which on a large save is minutes -- it needs the same progress the window
/// bake does, and for the same reason.
pub fn bake_horizon_with(
    save: &Path,
    center_xz: [i32; 2],
    extent_blocks: u32,
    cell: u32,
    assets: &Assets,
    opts: &BakeOptions<'_>,
) -> Result<HorizonField> {
    let cell = cell.clamp(1, 16).next_power_of_two();
    let dims = (extent_blocks / cell).max(1).next_power_of_two();
    let span = (dims * cell) as i32;

    let root = save_root(save);
    let dir = region_dir(&root, Dimension::Overworld)
        .with_context(|| format!("no overworld region dir under {}", root.display()))?;

    // Snapped to a chunk so a ring cell never straddles two chunks.
    let min = [
        (center_xz[0] - span / 2).div_euclid(16) * 16,
        (center_xz[1] - span / 2).div_euclid(16) * 16,
    ];
    let max = [min[0] + span, min[1] + span];

    let mut height = vec![NO_DATA; (dims * dims) as usize];
    let mut color = vec![0u32; (dims * dims) as usize];

    let seen = assets.from_above();
    let is_water: Vec<bool> =
        assets.materials.iter().map(|m| m.flags & material::FLAG_WATER != 0).collect();

    let wanted: Vec<_> = region_files(&dir)?
        .into_iter()
        .filter(|(rx, rz, _)| {
            let (x0, z0) = (rx * 512, rz * 512);
            x0 < max[0] && x0 + 512 > min[0] && z0 < max[1] && z0 + 512 > min[1]
        })
        .collect();

    // Same disjoint-write contract as `bake_window`: one chunk owns whole cells.
    let hbase = height.as_mut_ptr() as usize;
    let cbase = color.as_mut_ptr() as usize;
    let per_chunk = 16 / cell as usize;

    let done = AtomicUsize::new(0);
    let total = wanted.len();
    opts.at(Phase::Regions { done: 0, total, chunks: 0 });

    wanted.par_iter().for_each(|(_, _, path)| {
        if opts.cancelled() {
            return;
        }
        let report = || {
            let done = done.fetch_add(1, Ordering::Relaxed) + 1;
            opts.at(Phase::Regions { done, total, chunks: 0 });
        };
        let Ok(region) = Region::open(path) else {
            report();
            return;
        };
        let Ok((chunks, _)) = region.chunks() else {
            report();
            return;
        };

        chunks.par_iter().for_each(|chunk| {
            let (cx0, cz0) = (chunk.x_pos * 16, chunk.z_pos * 16);
            if cx0 + 16 <= min[0] || cx0 >= max[0] || cz0 + 16 <= min[1] || cz0 >= max[1] {
                return;
            }

            // Topmost qualifying block per column. Taking a maximum makes this
            // independent of the order sections appear in the NBT, which is not
            // specified to be sorted.
            let mut top_y = [i32::MIN; 256];
            let mut top_mat = [0u16; 256];
            for section in &chunk.sections {
                let Some(bs) = &section.block_states else { continue };
                if bs.is_uniform_air() {
                    continue;
                }
                let pal: Vec<u16> = bs
                    .palette
                    .iter()
                    .map(|b| seen[assets.material_for(&b.name, &b.properties) as usize])
                    .collect();
                let base = section.y as i32 * 16;
                for (i, &p) in bs.indices().iter().enumerate() {
                    let m = pal[p as usize];
                    if m == 0 {
                        continue;
                    }
                    let y = base + (i >> 8) as i32;
                    let col = i & 0xff;
                    if y > top_y[col] {
                        top_y[col] = y;
                        top_mat[col] = m;
                    }
                }
            }

            // Biome per 4x4 cell, as the voxel bake does -- resolving it per
            // column would repeat the same section search 256 times.
            let biome_ids: Vec<u16> = (0..16)
                .map(|i| {
                    let (bx, bz) = (i % 4, i / 4);
                    let sy = top_y[(bz * 4 + 1) * 16 + bx * 4 + 1];
                    chunk_biome(chunk, bx, sy, bz)
                        .and_then(|n| assets.biomes.id(&n))
                        .unwrap_or(0)
                })
                .collect();

            for lz in 0..per_chunk {
                for lx in 0..per_chunk {
                    let gx = (cx0 - min[0]) as usize / cell as usize + lx;
                    let gz = (cz0 - min[1]) as usize / cell as usize + lz;
                    if gx >= dims as usize || gz >= dims as usize {
                        continue;
                    }

                    let mut hs: Vec<f32> = Vec::with_capacity(16);
                    let mut cols: Vec<usize> = Vec::with_capacity(16);
                    for oz in 0..cell as usize {
                        for ox in 0..cell as usize {
                            let col = (lz * cell as usize + oz) * 16 + lx * cell as usize + ox;
                            if top_y[col] == i32::MIN {
                                continue;
                            }
                            hs.push(top_y[col] as f32);
                            cols.push(col);
                        }
                    }
                    if hs.is_empty() {
                        continue;
                    }

                    let mut sorted = hs.clone();
                    sorted.sort_by(f32::total_cmp);
                    let median = sorted[sorted.len() / 2];

                    let mut top = f32::MIN;
                    let mut rgb = [0.0f32; 3];
                    let mut kept = 0.0f32;
                    let mut water = 0.0f32;
                    for (&h, &col) in hs.iter().zip(&cols) {
                        if h > median + OUTLIER_RISE {
                            continue;
                        }
                        top = top.max(h);
                        let mat = top_mat[col] as usize;
                        let c = column_color(
                            assets,
                            mat,
                            biome_ids[(col / 16 / 4) * 4 + (col % 16) / 4],
                        );
                        rgb[0] += c[0];
                        rgb[1] += c[1];
                        rgb[2] += c[2];
                        kept += 1.0;
                        if is_water.get(mat).copied().unwrap_or(false) {
                            water += 1.0;
                        }
                    }
                    if kept == 0.0 {
                        continue;
                    }

                    let mut packed = pack_color(rgb.map(|v| v / kept));
                    if water * 2.0 > kept {
                        packed |= FLAG_CELL_WATER;
                    }

                    let idx = gz * dims as usize + gx;
                    // The surface plane is the top of the block, not the block.
                    unsafe {
                        *(hbase as *mut f32).add(idx) = top + 1.0;
                        *(cbase as *mut u32).add(idx) = packed;
                    }
                }
            }
        });
        report();
    });

    anyhow::ensure!(!opts.cancelled(), "horizon survey cancelled");
    Ok(HorizonField { min, dims, cell, height, color, hole: [0.0; 4] })
}

/// Linear albedo of a surface material under a biome: the mean sprite colour,
/// tinted only where the block's up face is.
///
/// Water is the exception. Its sprite is never seen, neither here nor in the
/// window, where the biome colour alone is what the depths look like.
pub fn column_color(assets: &Assets, mat: usize, biome: u16) -> [f32; 3] {
    let c = assets.avg_color.get(mat).copied().unwrap_or([1.0; 3]);
    let Some(m) = assets.materials.get(mat) else { return c };
    let up = assets.geom.face(m.geom.face_base, 1);
    if !up.is_some_and(|f| f.tinted) {
        return c;
    }
    let tint = assets.tint(m, biome);
    if m.tint_source == material::TINT_WATER {
        return tint;
    }
    std::array::from_fn(|i| c[i] * tint[i])
}

// ---------------------------------------------------------------------------
// Disk cache
// ---------------------------------------------------------------------------

/// A ring covers up to two orders of magnitude more chunks than the voxel
/// window, so re-surveying it on every run would dominate startup. The key
/// covers the geometry, the region files' identity and the version whose
/// textures coloured it, so an edited world re-bakes and a moved camera does not.
///
/// Fails rather than degrades when the save has no regions to identify. A key
/// over the geometry alone would be the same number for every world at that
/// geometry, so two saves would share one cache file and an edited world would
/// never invalidate -- both silent, and both worse than not caching.
pub fn cache_key(
    save: &Path,
    mc_version: &str,
    min: [i32; 2],
    dims: u32,
    cell: u32,
) -> Result<u64> {
    let root = save_root(save);
    let identity = region_identity(&root)
        .with_context(|| format!("no overworld region dir under {}", root.display()))?;

    let mut h = Fnv::new();
    h.eat(save.to_string_lossy().as_bytes());
    h.eat(mc_version.as_bytes());
    h.eat(&min[0].to_le_bytes());
    h.eat(&min[1].to_le_bytes());
    h.eat(&dims.to_le_bytes());
    h.eat(&cell.to_le_bytes());
    h.eat(&identity.to_le_bytes());
    Ok(h.finish())
}

pub fn load_cached(path: &Path) -> Option<HorizonField> {
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() < 28 {
        return None;
    }
    let w = |i: usize| u32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
    if w(0) != CACHE_MAGIC || w(1) != CACHE_VERSION {
        return None;
    }
    let min = [w(2) as i32, w(3) as i32];
    let dims = w(4);
    let cell = w(5);
    let n = dims as usize * dims as usize;
    if bytes.len() != 24 + n * 8 {
        return None;
    }
    let mut height = Vec::with_capacity(n);
    let mut color = Vec::with_capacity(n);
    for i in 0..n {
        height.push(f32::from_bits(w(6 + i)));
    }
    for i in 0..n {
        color.push(w(6 + n + i));
    }
    Some(HorizonField { min, dims, cell, height, color, hole: [0.0; 4] })
}

pub fn save_cached(field: &HorizonField, path: &Path) -> Result<()> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }
    let mut out = Vec::with_capacity(24 + field.cells() * 8);
    for v in [
        CACHE_MAGIC,
        CACHE_VERSION,
        field.min[0] as u32,
        field.min[1] as u32,
        field.dims,
        field.cell,
    ] {
        out.extend_from_slice(&v.to_le_bytes());
    }
    for h in &field.height {
        out.extend_from_slice(&h.to_bits().to_le_bytes());
    }
    for c in &field.color {
        out.extend_from_slice(&c.to_le_bytes());
    }
    std::fs::write(path, out)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn field(dims: u32, cell: u32, height: Vec<f32>) -> HorizonField {
        let color = vec![0u32; height.len()];
        HorizonField { min: [0, 0], dims, cell, height, color, hole: [0.0; 4] }
    }

    #[test]
    fn the_mip_chain_carries_the_maximum_of_its_children() {
        // The marcher's whole correctness rests on this: if a level ever
        // reported less than the tallest thing under it, a ray would sail over
        // a ridge that is really there.
        let h = vec![
            1.0, 2.0, 3.0, 4.0, //
            5.0, 60.0, 7.0, 8.0, //
            9.0, 10.0, 11.0, 12.0, //
            13.0, 14.0, 15.0, 16.0,
        ];
        let w = field(4, 8, h).to_words();
        let levels = w[4] as usize;
        assert_eq!(levels, 3, "4 cells is levels 0,1,2");

        // Level 1 is 2x2; the cell covering (0,0)-(1,1) must carry the 60.
        let off1 = w[8 + 1] as usize;
        assert_eq!(f32::from_bits(w[off1]), 60.0);
        // Level 2 is the single root over everything.
        let off2 = w[8 + 2] as usize;
        assert_eq!(f32::from_bits(w[off2]), 60.0);
    }

    #[test]
    fn an_empty_cell_never_wins_a_maximum() {
        let h = vec![NO_DATA, NO_DATA, NO_DATA, 5.0];
        let w = field(2, 4, h).to_words();
        let off1 = w[8 + 1] as usize;
        assert_eq!(f32::from_bits(w[off1]), 5.0);

        // All-empty stays empty rather than becoming a floor at NO_DATA + eps.
        let w2 = field(2, 4, vec![NO_DATA; 4]).to_words();
        assert_eq!(f32::from_bits(w2[w2[8 + 1] as usize]), NO_DATA);
    }

    #[test]
    fn the_header_describes_where_everything_actually_is() {
        // The shader reads this layout by index with no bounds checking, so the
        // writer and the reader agreeing is load-bearing.
        let f = field(4, 8, vec![7.0; 16]);
        let w = f.to_words();
        assert_eq!(w[2], 4, "dims");
        assert_eq!(w[3], 8, "cell");
        assert_eq!(f32::from_bits(w[5]), 7.0, "max_y");
        // Leaf pairs start immediately after the header, height first.
        assert_eq!(f32::from_bits(w[HEADER_WORDS]), 7.0);
        // Half extent is dims*cell/2, and the fade starts inside it.
        assert_eq!(f32::from_bits(w[7]), 16.0);
        assert!(f32::from_bits(w[6]) < f32::from_bits(w[7]));
        // Every level offset lands inside the buffer.
        for l in 1..w[4] as usize {
            assert!((w[8 + l] as usize) < w.len(), "level {l} offset out of range");
        }
    }

    #[test]
    fn the_mip_offsets_cannot_run_into_the_hole_rectangle() {
        // Both live in the header, and the shader indexes each by a constant. A
        // 4096-cell grid needs thirteen offsets, which reaches word 20 -- where
        // an earlier layout kept the hole. Nothing would have failed loudly:
        // the ring would just have skipped the wrong rectangle.
        const { assert!(8 + MAX_LEVELS + 4 <= HEADER_WORDS, "hole overlaps the level offsets") };
        let largest = 1u32 << 15;
        assert!(
            (largest.trailing_zeros() as usize) < MAX_LEVELS,
            "a grid this big would need more levels than the header holds"
        );
    }

    #[test]
    fn the_hole_rectangle_survives_into_the_header() {
        let mut f = field(8, 4, vec![70.0; 64]);
        f.punch([16, 16], 16);
        let w = f.to_words();
        let at = 8 + MAX_LEVELS;
        assert_eq!(f32::from_bits(w[at]), 8.0);
        assert_eq!(f32::from_bits(w[at + 2]), 24.0);
        // An un-punched field must leave a rectangle the shader reads as absent.
        let w2 = field(8, 4, vec![70.0; 64]).to_words();
        assert!(f32::from_bits(w2[at + 2]) <= f32::from_bits(w2[at]));
    }

    #[test]
    fn an_absent_ring_is_still_a_readable_buffer() {
        // `dims == 0` is the shader's skip test; it must be able to read that
        // word without relying on out-of-bounds behaviour.
        let w = HorizonField::empty_words();
        assert_eq!(w.len(), HEADER_WORDS);
        assert_eq!(w[2], 0);
    }

    #[test]
    fn punching_clears_the_window_but_keeps_the_cells_that_straddle_it() {
        // Cells wholly inside belong to the path tracer. Cells on the boundary
        // are partly outside, and they are what makes the seam continuous.
        let mut f = field(8, 4, vec![70.0; 64]); // 32 blocks across, min 0,0
        f.punch([16, 16], 16); // blocks 8..24 -> cells 2,3,4,5 fully inside
        let at = |x: usize, z: usize| f.height[z * 8 + x];
        assert_eq!(at(3, 3), NO_DATA, "wholly inside the window");
        assert_eq!(at(1, 3), 70.0, "outside the window");
        assert_eq!(at(2, 2), NO_DATA, "first fully covered cell");
        assert_eq!(at(6, 6), 70.0, "beyond the window");
    }

    #[test]
    fn the_ring_encoding_survives_a_round_trip() {
        for c in [[0.0, 0.5, 1.0], [0.02, 0.2, 0.7]] {
            let back = unpack_color(pack_color(c));
            assert!(c.iter().zip(back).all(|(a, b)| (a - b).abs() < 0.01), "{c:?} -> {back:?}");
        }
    }

    #[test]
    fn a_cache_round_trip_preserves_the_field() {
        let dir = std::env::temp_dir().join("mcrender-horizon-test");
        let path = dir.join("rt.bin");
        let f = field(4, 8, vec![1.0, 2.0, NO_DATA, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0]);
        save_cached(&f, &path).unwrap();
        let back = load_cached(&path).unwrap();
        assert_eq!(back.dims, f.dims);
        assert_eq!(back.cell, f.cell);
        assert_eq!(back.min, f.min);
        assert_eq!(back.height, f.height);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_truncated_cache_file_is_rejected_rather_than_trusted() {
        let dir = std::env::temp_dir().join("mcrender-horizon-test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("short.bin");
        std::fs::write(&path, [0u8; 12]).unwrap();
        assert!(load_cached(&path).is_none());
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn a_far_ridge_shades_the_window_up_to_the_sun_line() {
        // A 128 block ring, flat at 10 with a wall 60 high along its east side.
        let n = 32;
        let heights = (0..n * n).map(|i| if i % n >= 28 { 60.0 } else { 10.0 }).collect();
        let mut ring = field(n as u32, 4, heights);
        ring.punch([16, 16], 32);
        let mut words = ring.to_words();
        let bare = words.len();
        // The window is the 32 blocks in the south-west corner, floor at 0.
        let far = FarSun::new(&mut words, [0, 0, 0], [32, 64, 32]).expect("there is a ring");
        assert_eq!(far.offset, bare);
        assert_eq!(words.len(), bare + 8 * 8 * 2);

        // The sun due east, rising one block in two.
        let sun = [2.0, 1.0, 0.0].map(|v: f32| v / 5f32.sqrt());
        let t = far.table(sun, 0.005);
        // The wall begins at x = 112, so over x = 2 it shades up to 60 - 110 / 2.
        assert!((t[0][0] - 5.0).abs() <= 2.0, "{:?}", t[0]);
        assert!(t[7][0] > t[0][0] + 10.0, "nearer the wall the shadow is higher");
        // From the west there is nothing but the flat, which is below the window's
        // own ground at any distance worth the name.
        let west = far.table([-sun[0], sun[1], 0.0], 0.005);
        assert!(west.iter().all(|v| v[0] <= 10.0));
        // Nor does a sun that is down, or straight up, shade anything.
        for s in [[1.0, -0.1, 0.0], [0.0, 1.0, 0.0]] {
            assert!(far.table(s, 0.005).iter().all(|v| v[0] == -16.0));
        }
        assert!(FarSun::new(&mut HorizonField::empty_words(), [0; 3], [32; 3]).is_none());
    }
}
