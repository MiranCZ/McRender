//! Sparse brick volume: the M1 replacement for the dense grid.
//!
//! Two measured findings shaped this, both of which contradict the original plan.
//!
//! **Uniform-brick collapse does not work.** The plan assumed the solid
//! underground collapses to uniform bricks and is therefore free. Measured on
//! real terrain only 1.0-1.7% of bricks are uniform, because Minecraft's
//! underground is stone/deepslate/tuff/andesite/diorite/granite/clay/gravel
//! interleaved -- an 8^3 brick down there holds 4.0 distinct materials on
//! average. The mechanism never fires.
//!
//! **Only the shell matters, and it suffices for traversal too.** 6.6% of solid
//! voxels are reachable; the rest are buried. A DDA visits every cell along a
//! ray, so a ray entering terrain from outside always enters through a voxel a
//! ray could reach -- a shell voxel by definition. So one shell mask serves as
//! *both* the occupancy structure and the material index, and fully-enclosed
//! bricks need not exist at all.
//!
//! **Buried means "behind something a ray cannot get through", not "behind a
//! block".** Occupancy was the right test only while every block filled its
//! cell. Leaf litter is a plate 1/16 of a block thick, short grass is two
//! diagonal quads, and leaves are a cube with holes in the sprite -- a ray goes
//! straight past all three, and whatever it reaches next has to be recorded or
//! it falls through the ground. Measured on real terrain that is 371k voxels in
//! a 512-window, concentrated exactly under the forest floor. Widening the test
//! costs 0.8 points of shell (5.8% -> 6.6%, 99 -> 108 MiB) and *gains* speed,
//! because a ray falling through a hole marches until it leaves the volume.
//!
//! The degradation is bounded and stated: a camera *inside* terrain can see rays
//! escape through rock, because interior voxels are not recorded. This is an
//! exterior scenery renderer.
//!
//! The plan's four-level occupancy pyramid is absent for the same reason. Once
//! empty bricks simply have no index entry, the brick index *is* the coarse
//! occupancy level, and a measured 1.4 ms for a full screen of sky rays left the
//! extra levels nothing to earn.
//!
//! That measurement was of camera rays. Shadow rays at a low sun and bounce rays
//! skim hundreds of blocks of open air above terrain, one empty brick at a time,
//! so an empty entry now says how far away the nearest stored brick is and the
//! march jumps that far. It costs no memory: the bits were a sentinel before.

use crate::VoxelGrid;
use crate::fluid::{Fluids, FULL, SHAPED};
use mcassets::material::Body;
use rayon::prelude::*;
use std::collections::HashMap;

pub const BRICK: u32 = 8;

/// Set on an index entry with no shell voxels. The low bits are then the
/// Chebyshev distance, in bricks, to the nearest entry that has some: every
/// brick closer than that is empty too. Clear on a stored brick, whose entry is
/// a pool offset -- the pool would need 8 GiB to reach this bit.
pub const EMPTY: u32 = 1 << 31;

/// Cap on the stored distance, reached only by a volume with nothing in it.
const MAX_SKIP: u32 = 1 << 16;

pub struct BrickVolume {
    pub min: [i32; 3],
    pub dims: [u32; 3],
    pub brick_dims: [u32; 3],
    /// Carried through from the bake: one biome id per [`crate::BIOME_CELL`]
    /// column, which is what the renderer turns into a tint texture.
    pub biomes: Vec<u16>,
    pub biome_dims: [u32; 2],
    /// Per brick: word offset into `pool`, or [`EMPTY`] and a distance.
    pub index: Vec<u32>,
    /// Packed records: 16 words of shell mask, then materials as 2x u16 per word.
    /// After the last of them, from `shapes` on, two words per entry of the shape
    /// table that ids with [`SHAPED`] index: a material and its corner heights.
    pub pool: Vec<u32>,
    pub shapes: u32,
    /// World coordinate and material of every emissive shell voxel: the light
    /// list. Shell only -- a fully buried emitter cannot light anything a ray
    /// can reach. Deterministic order (brick index, z-y-x within).
    pub emitters: Vec<([i32; 3], u16)>,
}

pub struct BrickStats {
    pub bricks_total: usize,
    pub bricks_stored: usize,
    pub shell_voxels: usize,
    pub solid_voxels: usize,
    pub bytes: usize,
    pub emitters: usize,
}

#[inline]
fn bit_set(bits: &mut [u32], i: usize) {
    bits[i >> 5] |= 1 << (i & 31);
}

#[inline]
pub fn voxel_bit(x: u32, y: u32, z: u32) -> usize {
    // z-major within a brick so the in-shader index maths stays trivial.
    ((z * BRICK + y) * BRICK + x) as usize
}

/// Write into every empty entry its Chebyshev distance to the nearest stored
/// brick. Two raster passes over the 26-neighbourhood, half of it each, which is
/// exact for this metric. Bricks outside the volume count as empty: a ray that
/// jumps past the edge has left for good.
fn fill_distances(index: &mut [u32], bd: [u32; 3]) {
    let [w, h, d] = bd.map(|v| v as i32);
    let at = |x: i32, y: i32, z: i32| ((z * h + y) * w + x) as usize;
    let before: Vec<[i32; 3]> = (-1..=1)
        .flat_map(|z| (-1..=1).flat_map(move |y| (-1..=1).map(move |x| [x, y, z])))
        .take(13)
        .collect();
    for dir in [1, -1] {
        for i in 0..index.len() as i32 {
            let i = if dir == 1 { i } else { index.len() as i32 - 1 - i };
            if index[i as usize] & EMPTY == 0 {
                continue;
            }
            let (x, y, z) = (i % w, i / w % h, i / (w * h));
            let mut best = index[i as usize] & !EMPTY;
            for n in &before {
                let (nx, ny, nz) = (x + n[0] * dir, y + n[1] * dir, z + n[2] * dir);
                if nx < 0 || ny < 0 || nz < 0 || nx >= w || ny >= h || nz >= d {
                    continue;
                }
                let v = index[at(nx, ny, nz)];
                best = best.min(if v & EMPTY == 0 { 1 } else { (v & !EMPTY) + 1 });
            }
            index[i as usize] = EMPTY | best;
        }
    }
}

impl BrickVolume {
    /// `occludes` is indexed by material id: true where a ray that enters the
    /// voxel cannot leave it. See [`mcassets::material::MaterialRecord::occludes`].
    ///
    /// `bodies` marks the one asymmetry in the burial rule: water buries water
    /// (a lake's interior is unreachable, because rays either stop at the
    /// surface or skip water entirely), but buries nothing else -- the floor
    /// has to be there when a refracted ray arrives. A block standing in water
    /// buries like water, but is itself one of the things such a ray arrives at.
    /// A fluid with none above it leaves a gap at its top, so of its neighbours
    /// it buries only the one below.
    /// `emissive` marks the materials whose shell voxels are collected into the
    /// light list.
    pub fn build(
        grid: &VoxelGrid,
        occludes: &[bool],
        bodies: &[Body],
        emissive: &[bool],
    ) -> (Self, BrickStats) {
        let bd = [
            grid.dims[0].div_ceil(BRICK),
            grid.dims[1].div_ceil(BRICK),
            grid.dims[2].div_ceil(BRICK),
        ];
        let nbricks = (bd[0] * bd[1] * bd[2]) as usize;

        // Not "is a block here" but "does a block here stop the ray". Occupancy
        // was the right test only while every block filled its cell; a thin plate,
        // a cross or a cut-out sprite all let a ray past, and whatever is behind
        // has to be recorded or the ray tunnels through the ground. `v_water`
        // says whether the voxel being buried is itself water. `over` is for the
        // neighbour above it, which a gap at the top of does not matter to.
        let fluids = Fluids { grid, bodies };
        let blocks = |x: i64, y: i64, z: i64, v_water: bool, over: bool| -> bool {
            if x < 0 || y < 0 || z < 0 {
                return false;
            }
            let (x, y, z) = (x as u32, y as u32, z as u32);
            if x >= grid.dims[0] || y >= grid.dims[1] || z >= grid.dims[2] {
                return false;
            }
            let nb = grid.get(x, y, z) as usize;
            let body = bodies.get(nb).copied().unwrap_or(Body::AIR);
            if !over && body.liquid.is_some_and(|l| fluids.is_low([x, y, z].map(i64::from), l)) {
                return false;
            }
            occludes.get(nb).copied().unwrap_or(false)
                || (v_water && body.has_water())
        };

        // Build each brick independently, then concatenate. Parallel over bricks.
        type Built = (Vec<u32>, Vec<(u16, Option<u32>)>, Vec<([i32; 3], u16)>);
        let built: Vec<Option<Built>> = (0..nbricks)
            .into_par_iter()
            .map(|bi| {
                let bx = bi as u32 % bd[0];
                let by = (bi as u32 / bd[0]) % bd[1];
                let bz = bi as u32 / (bd[0] * bd[1]);

                let mut mask = vec![0u32; 16];
                let mut mats: Vec<(u16, Option<u32>)> = Vec::new();
                let mut ems: Vec<([i32; 3], u16)> = Vec::new();
                let mut any = false;

                // Iterate in the same order the popcount prefix will assume.
                for z in 0..BRICK {
                    for y in 0..BRICK {
                        for x in 0..BRICK {
                            let (wx, wy, wz) =
                                (bx * BRICK + x, by * BRICK + y, bz * BRICK + z);
                            if wx >= grid.dims[0] || wy >= grid.dims[1] || wz >= grid.dims[2] {
                                continue;
                            }
                            let m = grid.get(wx, wy, wz);
                            if m == 0 {
                                continue;
                            }
                            let (ix, iy, iz) = (wx as i64, wy as i64, wz as i64);
                            let body = bodies.get(m as usize).copied().unwrap_or(Body::AIR);
                            let vw = body.pure && body.has_water();
                            let shut = |gaps: bool| {
                                blocks(ix - 1, iy, iz, vw, !gaps)
                                    && blocks(ix + 1, iy, iz, vw, !gaps)
                                    && blocks(ix, iy - 1, iz, vw, !gaps)
                                    && blocks(ix, iy + 1, iz, vw, true)
                                    && blocks(ix, iy, iz - 1, vw, !gaps)
                                    && blocks(ix, iy, iz + 1, vw, !gaps)
                            };
                            let enclosed = shut(true);
                            if enclosed {
                                continue;
                            }
                            bit_set(&mut mask, voxel_bit(x, y, z));
                            // A block full of fluid is the cube its material says.
                            let shape = body.liquid.map(|l| fluids.shape([ix, iy, iz], l));
                            mats.push((m, shape.filter(|s| !body.pure || *s != FULL)));
                            // Lava under a ceiling can be looked at through the
                            // gap it leaves there, but lights nothing.
                            if emissive.get(m as usize) == Some(&true) && !shut(false) {
                                ems.push((
                                    [
                                        grid.min[0] + wx as i32,
                                        grid.min[1] + wy as i32,
                                        grid.min[2] + wz as i32,
                                    ],
                                    m,
                                ));
                            }
                            any = true;
                        }
                    }
                }
                any.then_some((mask, mats, ems))
            })
            .collect();

        let mut index = vec![EMPTY | MAX_SKIP; nbricks];
        let mut pool: Vec<u32> = Vec::new();
        let mut emitters: Vec<([i32; 3], u16)> = Vec::new();
        let mut shell_voxels = 0usize;
        let mut stored = 0usize;

        let mut table: Vec<[u32; 2]> = Vec::new();
        let mut seen: HashMap<[u32; 2], u16> = HashMap::new();

        for (bi, slot) in built.into_iter().enumerate() {
            let Some((mask, mats, ems)) = slot else { continue };
            let mats: Vec<u16> = mats
                .into_iter()
                .map(|(m, shape)| {
                    let Some(shape) = shape else { return m };
                    let entry = [m as u32, shape];
                    SHAPED | *seen.entry(entry).or_insert_with(|| {
                        table.push(entry);
                        (table.len() - 1) as u16
                    })
                })
                .collect();
            index[bi] = pool.len() as u32;
            pool.extend_from_slice(&mask);
            // Materials, two u16 per word.
            for pair in mats.chunks(2) {
                let lo = pair[0] as u32;
                let hi = *pair.get(1).unwrap_or(&0) as u32;
                pool.push(lo | (hi << 16));
            }
            shell_voxels += mats.len();
            emitters.extend(ems);
            stored += 1;
        }

        assert!(table.len() <= SHAPED as usize, "more fluid shapes than ids to give them");
        let shapes = pool.len() as u32;
        pool.extend(table.iter().flatten());
        assert!(pool.len() < EMPTY as usize, "brick pool overflows its offsets");
        fill_distances(&mut index, bd);

        let bytes = pool.len() * 4 + index.len() * 4;
        let stats = BrickStats {
            bricks_total: nbricks,
            bricks_stored: stored,
            shell_voxels,
            solid_voxels: grid.non_air(),
            bytes,
            emitters: emitters.len(),
        };

        (
            Self {
                min: grid.min,
                dims: grid.dims,
                brick_dims: bd,
                biomes: grid.biomes.clone(),
                biome_dims: grid.biome_dims,
                index,
                pool,
                shapes,
                emitters,
            },
            stats,
        )
    }

    /// How far each emitter can be seen, as eight 4-bit fractions: nibble `k` is
    /// the share of directions still open at `4 << k` blocks.
    ///
    /// Nearly every emitter in a landscape is cave lava that lights nothing
    /// outside its own cavern, and the light list gives a sampler no way to know
    /// it. This is that hint. It is only a hint -- a few dozen rays per light
    /// miss narrow openings -- so the shader may weigh by it but never exclude.
    pub fn emitter_reach(&self, occludes: &[bool]) -> Vec<u32> {
        // A lava ocean can list a million emitters; spend a bounded number of
        // rays on them, not a bounded number each.
        let rays = (4_000_000 / self.emitters.len().max(1)).clamp(8, 48);
        let golden = std::f32::consts::PI * (3.0 - 5f32.sqrt());
        let dirs: Vec<[f32; 3]> = (0..rays)
            .map(|i| {
                let y = 1.0 - 2.0 * (i as f32 + 0.5) / rays as f32;
                let r = (1.0 - y * y).sqrt();
                let a = golden * i as f32;
                [r * a.cos(), y, r * a.sin()]
            })
            .collect();
        self.emitters
            .par_iter()
            .map(|(pos, _)| {
                let cell = [0, 1, 2].map(|k| pos[k] - self.min[k]);
                let mut open = [0u32; 8];
                for d in &dirs {
                    let free = self.free_path(cell, *d, 512.0, occludes);
                    for (k, o) in open.iter_mut().enumerate() {
                        *o += (free >= (4u32 << k) as f32) as u32;
                    }
                }
                // Rounded up, so an opening one ray found is never written as none.
                open.iter().enumerate().fold(0, |w, (k, &o)| w | (o * 15).div_ceil(rays as u32) << (4 * k))
            })
            .collect()
    }

    /// Distance from the centre of `cell` along `d` to the first voxel that
    /// stops a ray, or infinity if there is none within `max` or the volume.
    fn free_path(&self, mut cell: [i32; 3], d: [f32; 3], max: f32, occludes: &[bool]) -> f32 {
        let delta = d.map(|v| if v.abs() < 1e-9 { f32::INFINITY } else { 1.0 / v.abs() });
        let mut next = delta.map(|v| v * 0.5);
        loop {
            let k = (0..3).min_by(|&a, &b| next[a].total_cmp(&next[b])).unwrap_or(0);
            let t = next[k];
            next[k] += delta[k];
            cell[k] += if d[k] > 0.0 { 1 } else { -1 };
            if t >= max || cell[k] < 0 || cell[k] >= self.dims[k] as i32 {
                return f32::INFINITY;
            }
            let m = self.material_at(cell[0] as u32, cell[1] as u32, cell[2] as u32);
            if occludes.get(m as usize).copied().unwrap_or(false) {
                return t;
            }
        }
    }

    /// CPU mirror of the shader lookup.
    pub fn material_at(&self, x: u32, y: u32, z: u32) -> u16 {
        self.fluid_at(x, y, z).map_or(0, |(m, _)| m)
    }

    /// The material of a stored voxel, and how high the fluid in it stands on
    /// average, if there is any.
    pub fn fluid_at(&self, x: u32, y: u32, z: u32) -> Option<(u16, f32)> {
        if x >= self.dims[0] || y >= self.dims[1] || z >= self.dims[2] {
            return None;
        }
        let (bx, by, bz) = (x / BRICK, y / BRICK, z / BRICK);
        let bi = ((bz * self.brick_dims[1] + by) * self.brick_dims[0] + bx) as usize;
        let off = self.index[bi];
        if off & EMPTY != 0 {
            return None;
        }
        let bit = voxel_bit(x % BRICK, y % BRICK, z % BRICK);
        let base = off as usize;
        let word = self.pool[base + (bit >> 5)];
        if word & (1 << (bit & 31)) == 0 {
            return None;
        }
        // Rank: how many shell voxels precede this one in the brick.
        let mut rank = 0u32;
        for w in 0..(bit >> 5) {
            rank += self.pool[base + w].count_ones();
        }
        rank += (word & ((1u32 << (bit & 31)) - 1)).count_ones();

        let id = self.id(base + 16, rank as usize);
        if id & SHAPED == 0 {
            return Some((id, 1.0));
        }
        let at = self.shapes as usize + (id & !SHAPED) as usize * 2;
        let corners = self.pool[at + 1].to_le_bytes();
        Some((self.pool[at] as u16, corners.map(f32::from).iter().sum::<f32>() / (4.0 * 255.0)))
    }

    fn id(&self, mats: usize, rank: usize) -> u16 {
        (self.pool[mats + rank / 2] >> (16 * (rank & 1))) as u16
    }

    /// The material of the `rank`th shell voxel in the list starting at `mats`.
    pub fn stored(&self, mats: usize, rank: usize) -> u16 {
        let id = self.id(mats, rank);
        if id & SHAPED == 0 {
            return id;
        }
        self.pool[self.shapes as usize + (id & !SHAPED) as usize * 2] as u16
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_empty_brick_knows_how_far_the_nearest_stored_one_is() {
        let bd = [7u32, 5, 6];
        let stored = [[1i32, 1, 1], [6, 4, 0], [2, 0, 5]];
        let at = |p: [i32; 3]| ((p[2] * 5 + p[1]) * 7 + p[0]) as usize;
        let mut index = vec![EMPTY | MAX_SKIP; 7 * 5 * 6];
        for (k, p) in stored.iter().enumerate() {
            index[at(*p)] = k as u32 * 40;
        }
        fill_distances(&mut index, bd);
        for z in 0..6 {
            for y in 0..5 {
                for x in 0..7 {
                    let p = [x, y, z];
                    let v = index[at(p)];
                    let near = stored
                        .iter()
                        .map(|s| (0..3).map(|k| (s[k] - p[k]).abs()).max().unwrap())
                        .min()
                        .unwrap();
                    if near == 0 {
                        assert_eq!(v & EMPTY, 0, "a stored brick keeps its offset");
                    } else {
                        assert_eq!(v, EMPTY | near as u32, "at {p:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn a_walled_in_light_reaches_nowhere_and_a_free_one_everywhere() {
        // Material 1 is stone, 2 is a lamp. One lamp in the open, one in a
        // closed 3-block room at the other end of the grid.
        let mut grid = VoxelGrid::dense([0, 0, 0], [96, 32, 32], vec![0; 96 * 32 * 32]);
        let mut set = |x: u32, y: u32, z: u32, m: u16| {
            let i = VoxelGrid::index(grid.dims, x, y, z);
            grid.data[i] = m;
        };
        for x in 60..65 {
            for y in 10..15 {
                for z in 10..15 {
                    let wall = [x == 60, x == 64, y == 10, y == 14, z == 10, z == 14].contains(&true);
                    set(x, y, z, wall as u16);
                }
            }
        }
        set(62, 12, 12, 2);
        set(10, 12, 12, 2);
        let occludes = [false, true, true];
        let (vol, _) = BrickVolume::build(&grid, &occludes, &[Body::ROCK; 3], &[false, false, true]);
        let reach = vol.emitter_reach(&occludes);
        assert_eq!(vol.emitters.len(), 2);
        for (e, r) in vol.emitters.iter().zip(&reach) {
            if e.0[0] == 10 {
                assert!(r >> 28 >= 13, "open air should be visible at 512 blocks: {r:08x}");
            } else {
                assert_eq!(*r, 0, "nothing leaves a sealed room");
            }
        }
    }

    #[test]
    fn a_volume_with_nothing_in_it_is_one_long_jump() {
        let mut index = vec![EMPTY | MAX_SKIP; 27];
        fill_distances(&mut index, [3, 3, 3]);
        assert!(index.iter().all(|&v| v == EMPTY | MAX_SKIP));
    }
}
