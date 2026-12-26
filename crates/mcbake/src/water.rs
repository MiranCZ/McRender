//! How open the water is at every point of its surface.
//!
//! Waves are made by wind, and how big they get depends on how far it has blown
//! across water before it arrives. That distance, the fetch, is what separates a
//! pond from an ocean, and unlike a count of the blocks in the body it also
//! gives a river the ripples of a river and a cove less swell than the sea it
//! opens onto. So the bake measures it, in all directions at once and averaged,
//! since nothing here says where the wind comes from.
//!
//! The result rides in bits the renderer already uploads: the alpha of the water
//! tint inside the window, the spare bits of each cell's colour in the ring.

use crate::brick::{voxel_bit, BrickVolume, BRICK, EMPTY};
use crate::horizon::{FLAG_CELL_WATER, HEADER_WORDS, NO_DATA};
use crate::BIOME_CELL;
use mcassets::material::Body;
use rayon::prelude::*;

/// Fetch past which water is as open as it gets, in blocks. Must match
/// `OPEN_MAX` in trace.wgsl.
pub const OPEN_MAX: f32 = 256.0;
/// Where a horizon cell keeps its openness: the 7 bits above its water flag.
pub const CELL_OPEN_SHIFT: u32 = 25;
/// Directions the fetch is averaged over.
const DIRS: usize = 16;
/// Blocks per cell of the grid the ring is measured on. Its own cells are finer
/// than anything seen from that far away needs.
const COARSE: i32 = 16;
/// How many cells inland a shore's value is carried, so that filtering between
/// cells does not read the land as calm water.
const SPILL: usize = 3;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Cell {
    Land,
    Water,
    /// Nothing is known here, so nothing says the water ends.
    Unknown,
}

struct Grid {
    min: [i32; 2],
    dims: [usize; 2],
    cell: i32,
    cells: Vec<Cell>,
}

/// The fetch as a fraction of a byte, on a log scale: the difference between 4
/// blocks and 8 shows as much as the one between 100 and 200.
fn encode(fetch: f32, top: f32) -> u32 {
    ((1.0 + fetch).ln() / (1.0 + OPEN_MAX).ln() * top + 0.5).clamp(0.0, top) as u32
}

/// Openness per [`BIOME_CELL`] column of the window, and written into the packed
/// `ring`. `bodies` and `occludes` are indexed by material id.
pub fn openness(vol: &BrickVolume, bodies: &[Body], occludes: &[bool], ring: &mut [u32]) -> Vec<u8> {
    let window = surface(vol, bodies, occludes);
    let ring_view = Ring::read(ring);

    // Wide enough past the window that its edge sees the water that goes on
    // outside, as far as that can matter.
    let margin = OPEN_MAX as usize / BIOME_CELL as usize;
    let dims = window.dims.map(|d| d + 2 * margin);
    let min = window.min.map(|m| m - (margin as i32 * window.cell));
    let cells = (0..dims[0] * dims[1])
        .into_par_iter()
        .map(|i| {
            let (x, z) = ((i % dims[0]).wrapping_sub(margin), (i / dims[0]).wrapping_sub(margin));
            if x < window.dims[0] && z < window.dims[1] {
                return window.cells[z * window.dims[0] + x];
            }
            let at = |k: usize, i: usize| min[k] + i as i32 * window.cell + window.cell / 2;
            ring_view.as_ref().map_or(Cell::Unknown, |r| r.at(at(0, i % dims[0]), at(1, i / dims[0])))
        })
        .collect();
    let fine = Grid { min, dims, cell: window.cell, cells };
    let open = spill(&fine, fetch(&fine));
    let out = (0..window.cells.len())
        .map(|i| {
            let (x, z) = (i % window.dims[0], i / window.dims[0]);
            encode(open[(z + margin) * dims[0] + x + margin], 255.0) as u8
        })
        .collect();

    if let Some(r) = ring_view {
        let span = (r.dims as i32 * r.cell) / COARSE;
        let side = span.max(1) as usize;
        let window_at = |x: i32, z: i32| {
            let c = [(x - window.min[0]).div_euclid(window.cell), (z - window.min[1]).div_euclid(window.cell)];
            let inside = (0..2).all(|k| c[k] >= 0 && (c[k] as usize) < window.dims[k]);
            inside.then(|| window.cells[c[1] as usize * window.dims[0] + c[0] as usize])
        };
        let cells = (0..side * side)
            .into_par_iter()
            .map(|i| {
                let (x, z) = ((i % side) as i32, (i / side) as i32);
                let (x, z) = (r.min[0] + x * COARSE + COARSE / 2, r.min[1] + z * COARSE + COARSE / 2);
                // The ring is blank where the window is.
                window_at(x, z).unwrap_or_else(|| r.at(x, z))
            })
            .collect();
        let coarse = Grid { min: r.min, dims: [side, side], cell: COARSE, cells };
        let open = spill(&coarse, fetch(&coarse));
        let (n, cell) = (r.dims, r.cell);
        ring[HEADER_WORDS..HEADER_WORDS + n * n * 2].par_chunks_mut(2).enumerate().for_each(|(i, leaf)| {
            if leaf[1] & FLAG_CELL_WATER == 0 {
                return;
            }
            let at = |k: usize| ((k as i32 * cell + cell / 2) as f32 / COARSE as f32) - 0.5;
            let v = encode(bilinear(&open, side, at(i % n), at(i / n)), 127.0);
            leaf[1] = leaf[1] & ((1 << CELL_OPEN_SHIFT) - 1) | v << CELL_OPEN_SHIFT;
        });
    }
    out
}

/// The water in the window as spans of each column, to look up whether a point
/// is under it. The shell alone cannot say: the inside of a lake is as absent
/// from it as the air is.
pub struct Pools {
    min: [i32; 3],
    dims: [u32; 3],
    spans: Vec<Span>,
}

#[derive(Clone, Copy)]
struct Span {
    column: u32,
    /// From the top of the block below, in blocks above the window's floor.
    low: u16,
    /// Up to the surface, in the same and [`Span::PARTS`] of a block.
    high: u16,
}

impl Span {
    const PARTS: f32 = 128.0;
}

impl Pools {
    pub fn new(vol: &BrickVolume, bodies: &[Body]) -> Self {
        let bd = vol.brick_dims;
        let mut spans: Vec<Span> = (0..bd[0] * bd[2])
            .into_par_iter()
            .flat_map_iter(|i| Self::brick_column(vol, bodies, i % bd[0], i / bd[0]))
            .collect();
        spans.sort_unstable_by_key(|s| (s.column, s.low));
        Self { min: vol.min, dims: vol.dims, spans }
    }

    /// The spans of 8x8 columns, walked down through whatever bricks are stored.
    fn brick_column(vol: &BrickVolume, bodies: &[Body], bx: u32, bz: u32) -> Vec<Span> {
        let bd = vol.brick_dims;
        let mut out = Vec::new();
        let mut open = [None::<u16>; (BRICK * BRICK) as usize];
        for by in (0..bd[1]).rev() {
            if vol.index[((bz * bd[1] + by) * bd[0] + bx) as usize] & EMPTY != 0 {
                continue;
            }
            for (c, high) in open.iter_mut().enumerate() {
                let (x, z) = (bx * BRICK + c as u32 % BRICK, bz * BRICK + c as u32 / BRICK);
                for y in (by * BRICK..(by + 1) * BRICK).rev() {
                    let Some((mat, level)) = vol.fluid_at(x, y, z) else { continue };
                    if bodies.get(mat as usize).is_some_and(Body::has_water) {
                        high.get_or_insert(((y as f32 + level) * Span::PARTS) as u16);
                    } else if let Some(high) = high.take() {
                        out.push(Span { column: z * vol.dims[0] + x, low: y as u16 + 1, high });
                    }
                }
            }
        }
        let left = open.iter().enumerate().filter_map(|(c, high)| {
            let (x, z) = (bx * BRICK + c as u32 % BRICK, bz * BRICK + c as u32 / BRICK);
            high.map(|high| Span { column: z * vol.dims[0] + x, low: 0, high })
        });
        out.extend(left);
        out
    }

    /// The height of the water's surface over a point that is in it.
    pub fn surface_over(&self, pos: [f32; 3]) -> Option<f32> {
        let at = [0, 1, 2].map(|k| pos[k] - self.min[k] as f32);
        if (0..3).any(|k| !(at[k] >= 0.0 && at[k] < self.dims[k] as f32)) {
            return None;
        }
        let column = at[2] as u32 * self.dims[0] + at[0] as u32;
        let first = self.spans.partition_point(|s| s.column < column);
        self.spans[first..]
            .iter()
            .take_while(|s| s.column == column)
            .find(|s| at[1] >= s.low as f32 && at[1] < s.high as f32 / Span::PARTS)
            .map(|s| s.high as f32 / Span::PARTS + self.min[1] as f32)
    }
}

/// The packed ring's water, read back out of the words the shader gets.
struct Ring {
    min: [i32; 2],
    dims: usize,
    cell: i32,
    cells: Vec<Cell>,
}

impl Ring {
    fn read(words: &[u32]) -> Option<Self> {
        let dims = *words.get(2)? as usize;
        if dims == 0 {
            return None;
        }
        let cells = words[HEADER_WORDS..HEADER_WORDS + dims * dims * 2]
            .par_chunks(2)
            .map(|leaf| match leaf {
                [_, c] if c & FLAG_CELL_WATER != 0 => Cell::Water,
                [h, _] if f32::from_bits(*h) == NO_DATA => Cell::Unknown,
                _ => Cell::Land,
            })
            .collect();
        Some(Self { min: [words[0] as i32, words[1] as i32], dims, cell: words[3] as i32, cells })
    }

    fn at(&self, x: i32, z: i32) -> Cell {
        let c = [(x - self.min[0]).div_euclid(self.cell), (z - self.min[1]).div_euclid(self.cell)];
        if c.iter().any(|&v| v < 0 || v as usize >= self.dims) {
            return Cell::Unknown;
        }
        self.cells[c[1] as usize * self.dims + c[0] as usize]
    }
}

/// What each column of the window is topped with, seen through the leaves and
/// plants that hang over it: a lake does not end under a branch.
fn surface(vol: &BrickVolume, bodies: &[Body], occludes: &[bool]) -> Grid {
    // Spread over the cell so that no straight stream or edge fools all four.
    const TAPS: [[u32; 2]; 4] = [[0, 1], [2, 0], [1, 3], [3, 2]];
    let dims = vol.biome_dims.map(|d| d as usize);
    let column = |x: u32, z: u32| {
        if x >= vol.dims[0] || z >= vol.dims[2] {
            return false;
        }
        for by in (0..vol.brick_dims[1]).rev() {
            let i = (z / BRICK * vol.brick_dims[1] + by) * vol.brick_dims[0] + x / BRICK;
            let off = vol.index[i as usize];
            if off & EMPTY != 0 {
                continue;
            }
            for y in (0..BRICK).rev() {
                let bit = voxel_bit(x % BRICK, y, z % BRICK);
                if vol.pool[off as usize + (bit >> 5)] >> (bit & 31) & 1 == 0 {
                    continue;
                }
                let m = vol.material_at(x, by * BRICK + y, z);
                if bodies.get(m as usize).is_some_and(Body::has_water) {
                    return true;
                }
                if occludes.get(m as usize) == Some(&true) {
                    return false;
                }
            }
        }
        false
    };
    let cells = (0..dims[0] * dims[1])
        .into_par_iter()
        .map(|i| {
            let (x, z) = ((i % dims[0]) as u32 * BIOME_CELL, (i / dims[0]) as u32 * BIOME_CELL);
            let wet = TAPS.iter().filter(|t| column(x + t[0], z + t[1])).count();
            if wet >= 2 { Cell::Water } else { Cell::Land }
        })
        .collect();
    Grid { min: [vol.min[0], vol.min[2]], dims, cell: BIOME_CELL as i32, cells }
}

/// Blocks of water the wind has crossed to reach each cell, averaged over
/// [`DIRS`] directions and capped at [`OPEN_MAX`]. 0 on land.
fn fetch(g: &Grid) -> Vec<f32> {
    let [w, h] = g.dims;
    let sum = (0..DIRS)
        .into_par_iter()
        .map(|d| {
            let a = (d as f32 + 0.5) / DIRS as f32 * std::f32::consts::TAU;
            let (dx, dz) = (a.cos(), a.sin());
            // One line of cells at a time, away from where the wind comes from:
            // what a cell gets is what the line before it had, one step further.
            let across = dx.abs() > dz.abs();
            let (lead, side) = if across { (dx, dz) } else { (dz, dx) };
            let (lines, len) = if across { (w, h) } else { (h, w) };
            let step = g.cell as f32 / lead.abs();
            let slide = side / lead.abs();
            let index = |line: usize, k: usize| if across { k * w + line } else { line * w + k };

            let mut out = vec![0.0f32; w * h];
            let mut prev = vec![OPEN_MAX; len];
            let mut cur = prev.clone();
            for n in 0..lines {
                let line = if lead > 0.0 { n } else { lines - 1 - n };
                for (k, here) in cur.iter_mut().enumerate() {
                    let i = index(line, k);
                    *here = match g.cells[i] {
                        Cell::Land => 0.0,
                        Cell::Unknown => OPEN_MAX,
                        Cell::Water => {
                            let from = k as f32 - slide;
                            let (lo, t) = (from.floor(), from - from.floor());
                            let at = |k: f32| {
                                if k < 0.0 || k >= len as f32 { OPEN_MAX } else { prev[k as usize] }
                            };
                            (at(lo) * (1.0 - t) + at(lo + 1.0) * t + step).min(OPEN_MAX)
                        }
                    };
                    out[i] = *here;
                }
                std::mem::swap(&mut prev, &mut cur);
            }
            out
        })
        .reduce_with(|mut a, b| {
            a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
            a
        });
    let mut out = sum.unwrap_or_default();
    out.iter_mut().zip(&g.cells).for_each(|(v, c)| {
        *v = if *c == Cell::Water { *v / DIRS as f32 } else { 0.0 };
    });
    out
}

/// Carry the water's values a little way inland. See [`SPILL`].
fn spill(g: &Grid, mut open: Vec<f32>) -> Vec<f32> {
    let [w, h] = g.dims;
    for _ in 0..SPILL {
        let old = open.clone();
        open.par_iter_mut().enumerate().filter(|(_, v)| **v == 0.0).for_each(|(i, v)| {
            let (x, z) = (i % w, i / w);
            let near = (z.saturating_sub(1)..(z + 2).min(h))
                .flat_map(|z| (x.saturating_sub(1)..(x + 2).min(w)).map(move |x| z * w + x))
                .map(|j| old[j])
                .filter(|v| *v > 0.0);
            let (sum, n) = near.fold((0.0, 0.0f32), |(s, n), v| (s + v, n + 1.0));
            *v = sum / n.max(1.0);
        });
    }
    open
}

fn bilinear(v: &[f32], side: usize, x: f32, z: f32) -> f32 {
    let clamp = |f: f32| f.clamp(0.0, side as f32 - 1.0);
    let at = |x: f32, z: f32| v[clamp(z) as usize * side + clamp(x) as usize];
    let (x0, z0) = (x.floor(), z.floor());
    let (tx, tz) = (x - x0, z - z0);
    let row = |z: f32| at(x0, z) * (1.0 - tx) + at(x0 + 1.0, z) * tx;
    row(z0) * (1.0 - tz) + row(z0 + 1.0) * tz
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VoxelGrid;

    /// A square world, `n` cells a side, wet where `wet` says so.
    fn grid(n: usize, wet: impl Fn(i32, i32) -> bool) -> Grid {
        let cells = (0..n * n)
            .map(|i| if wet((i % n) as i32, (i / n) as i32) { Cell::Water } else { Cell::Land })
            .collect();
        Grid { min: [0, 0], dims: [n, n], cell: 4, cells }
    }

    #[test]
    fn bigger_water_is_more_open() {
        let n = 200;
        let at = |r: i32| {
            let g = grid(n, |x, z| (x - 100).pow(2) + (z - 100).pow(2) <= r * r);
            fetch(&g)[100 * n + 100]
        };
        let (pond, lake, sea) = (at(1), at(10), at(80));
        assert!((4.0..10.0).contains(&pond), "pond {pond}");
        assert!((36.0..50.0).contains(&lake), "a lake 40 blocks across the radius is {lake}");
        assert_eq!(sea, OPEN_MAX);
    }

    #[test]
    fn a_river_is_calmer_than_a_lake_and_a_coast_than_the_sea() {
        let n = 200;
        let river = fetch(&grid(n, |x, _| (98..102).contains(&x)))[100 * n + 100];
        let lake = fetch(&grid(n, |x, z| (x - 100).abs() < 20 && (z - 100).abs() < 20))[100 * n + 100];
        assert!(river > 8.0 && river < lake, "river {river}, lake {lake}");

        let sea = fetch(&grid(n, |x, _| x >= 60));
        let (coast, open) = (sea[100 * n + 60], sea[100 * n + 160]);
        assert!(coast > OPEN_MAX * 0.4 && coast < OPEN_MAX * 0.65, "coast {coast}");
        assert_eq!(open, OPEN_MAX);
    }

    #[test]
    fn every_direction_counts_the_same() {
        // A round pool measured off centre reads the same on all four sides.
        let n = 101;
        let f = fetch(&grid(n, |x, z| (x - 50).pow(2) + (z - 50).pow(2) <= 400));
        let sides = [[62, 50], [38, 50], [50, 62], [50, 38]].map(|[x, z]| f[z * n + x]);
        assert!(sides.iter().all(|s| (s - sides[0]).abs() < 0.01), "{sides:?}");
    }

    #[test]
    fn the_shore_is_carried_inland_but_not_far() {
        let g = grid(40, |x, _| x < 20);
        let open = spill(&g, fetch(&g));
        assert!(open[20 * 40 + 20] > 1.0);
        assert_eq!(open[20 * 40 + 20 + SPILL], 0.0);
    }

    #[test]
    fn a_volume_is_read_through_its_leaves() {
        // 1 stone, 2 water, 3 leaves. A 32-block pool under a canopy, in stone.
        let dims = [64u32, 16, 64];
        let mut cells = vec![0u16; (dims[0] * dims[1] * dims[2]) as usize];
        for z in 0..64u32 {
            for x in 0..64u32 {
                let wet = (16..48).contains(&x) && (16..48).contains(&z);
                let mut set = |y: u32, m: u16| cells[((y * dims[2] + z) * dims[0] + x) as usize] = m;
                (0..4).for_each(|y| set(y, 1));
                set(4, if wet { 2 } else { 1 });
                set(9, 3);
            }
        }
        let grid = VoxelGrid::dense([0, 0, 0], dims, cells);
        let (occludes, water) = ([false, true, false, false], [Body::AIR, Body::ROCK, Body::WATER, Body::ROCK]);
        let (vol, _) = BrickVolume::build(&grid, &occludes, &water, &[false; 4]);
        let open = openness(&vol, &water, &occludes, &mut crate::horizon::HorizonField::empty_words());
        let w = vol.biome_dims[0] as usize;
        let mid = (OPEN_MAX + 1.0).powf(open[8 * w + 8] as f32 / 255.0) - 1.0;
        assert!((12.0..24.0).contains(&mid), "middle of a 32-block pool: {mid}");
        assert_eq!(open[0], 0, "dry land");
    }

    #[test]
    fn the_inside_of_a_lake_is_wet_and_the_cave_under_it_is_not() {
        // A stone floor, water four deep on it, and a cave below. Most of the
        // water is not in the shell, and neither is any of the cave.
        let dims = [24, 16, 24];
        let mut grid = crate::VoxelGrid::dense([100, -8, 100], dims, vec![0; 24 * 16 * 24]);
        for z in 0..24 {
            for x in 0..24 {
                for y in 0..12 {
                    let i = crate::VoxelGrid::index(dims, x, y, z);
                    grid.data[i] = match y {
                        0 | 6 | 7 => 1,
                        8.. => 2,
                        _ => 0,
                    };
                }
            }
        }
        let bodies = [Body::AIR, Body::ROCK, Body::WATER];
        let (vol, _) = BrickVolume::build(&grid, &[false, true, false], &bodies, &[false; 3]);
        assert_eq!(vol.material_at(12, 9, 12), 0, "the middle should be buried, or this proves nothing");
        let pools = Pools::new(&vol, &bodies);
        let over = |y: f32| pools.surface_over([112.5, y, 112.5]);
        let top = 4.0 - 1.0 / 9.0;
        for y in [0.1, 1.5, 3.8] {
            assert!((over(y).expect("under water") - top).abs() < 0.02, "{y}: {:?}", over(y));
        }
        for y in [-4.0, -0.5, 3.95, 6.0, 100.0] {
            assert_eq!(over(y), None, "{y} is dry");
        }
        assert_eq!(pools.surface_over([0.0, 1.0, 0.0]), None, "outside the window");
    }
}
