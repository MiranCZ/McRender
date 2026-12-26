//! The shape of water and lava.
//!
//! A fluid block is as tall as there is fluid in it, and its top slopes towards
//! its neighbours: each corner is the average of the four blocks that meet there,
//! by the game's own rules, so two blocks side by side always agree on the edge
//! they share. Under more of the same fluid a block is full, and needs none of
//! this -- which is nearly all of any sea, and why the shapes are a side table
//! rather than something every voxel carries.

use crate::VoxelGrid;
use mcassets::material::{Body, Liquid};

/// Set on a stored voxel whose low bits are an index into the shape table
/// rather than a material. Must match `SHAPED` in trace.wgsl.
pub const SHAPED: u16 = 1 << 15;

/// Four corners at the top of the cell.
pub const FULL: u32 = u32::MAX;

/// The fluid side of a grid: what each cell holds, and how high it stands.
pub struct Fluids<'a> {
    pub grid: &'a VoxelGrid,
    /// Per material id.
    pub bodies: &'a [Body],
}

impl Fluids<'_> {
    /// What is in a cell, or `None` outside the grid, where nothing is known.
    pub fn at(&self, p: [i64; 3]) -> Option<Body> {
        let inside = (0..3).all(|k| p[k] >= 0 && p[k] < self.grid.dims[k] as i64);
        inside.then(|| {
            let m = self.grid.get(p[0] as u32, p[1] as u32, p[2] as u32);
            self.bodies.get(m as usize).copied().unwrap_or(Body::AIR)
        })
    }

    /// Whether the fluid in a cell stops short of its top, having none above.
    pub fn is_low(&self, p: [i64; 3], liquid: Liquid) -> bool {
        self.at([p[0], p[1] + 1, p[2]]).is_some_and(|b| b.liquid != Some(liquid))
    }

    /// How high the fluid stands in a cell, 0..=1, or `None` where a wall takes
    /// no part in the average.
    fn height(&self, p: [i64; 3], liquid: Liquid) -> Option<f32> {
        let b = self.at(p)?;
        match b.liquid {
            Some(l) if l == liquid && self.is_low(p, liquid) => Some(b.amount as f32 / 9.0),
            Some(l) if l == liquid => Some(1.0),
            _ if b.solid => None,
            _ => Some(0.0),
        }
    }

    /// Corner heights in 1/255, one byte each: -x-z, -x+z, +x+z, +x-z.
    pub fn shape(&self, p: [i64; 3], liquid: Liquid) -> u32 {
        let Some(own) = self.height(p, liquid).filter(|h| *h < 1.0) else { return FULL };
        let near = |dx: i64, dz: i64| self.height([p[0] + dx, p[1], p[2] + dz], liquid);
        let corner = |dx: i64, dz: i64| {
            let sides = [near(dx, 0), near(0, dz)];
            if sides.contains(&Some(1.0)) {
                return 1.0;
            }
            // The block across the corner only counts where fluid can get to it.
            let across = sides.iter().flatten().any(|h| *h > 0.0).then(|| near(dx, dz)).flatten();
            if across == Some(1.0) {
                return 1.0;
            }
            // Blocks that are nearly full weigh ten times as much, which keeps a
            // lake flat right up to the block where it runs out.
            let (sum, n) = [Some(own), sides[0], sides[1], across].iter().flatten().fold(
                (0.0, 0.0),
                |(sum, n), h| {
                    let w = if *h >= 0.8 { 10.0 } else { 1.0 };
                    (sum + h * w, n + w)
                },
            );
            sum / n
        };
        [corner(-1, -1), corner(-1, 1), corner(1, 1), corner(1, -1)]
            .iter()
            .enumerate()
            .fold(0, |w, (k, h): (usize, &f32)| w | ((h * 255.0 + 0.5) as u32) << (8 * k))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const WATER: u16 = 2;

    /// 0 air, 1 rock, 2 a source, 3.. water of 7, 6, 5... eighths.
    fn bodies() -> Vec<Body> {
        let mut b = vec![Body::AIR, Body::ROCK, Body::WATER];
        b.extend((1..8).rev().map(|amount| Body { amount, ..Body::WATER }));
        b
    }

    fn shape(cells: &[([u32; 3], u16)], p: [i64; 3]) -> [u32; 4] {
        let mut grid = VoxelGrid::dense([0; 3], [8, 4, 8], vec![0; 8 * 4 * 8]);
        for (c, m) in cells {
            let i = VoxelGrid::index(grid.dims, c[0], c[1], c[2]);
            grid.data[i] = *m;
        }
        let bodies = bodies();
        let w = Fluids { grid: &grid, bodies: &bodies }.shape(p, Liquid::Water);
        std::array::from_fn(|k| w >> (8 * k) & 255)
    }

    /// Every cell of a layer, `m(x, z)` in it.
    fn layer(m: impl Fn(u32, u32) -> u16) -> Vec<([u32; 3], u16)> {
        (0..64).map(|i| ([i % 8, 1, i / 8], m(i % 8, i / 8))).collect()
    }

    #[test]
    fn a_lake_lies_flat_an_eighth_or_so_below_its_shore() {
        let lake = layer(|x, _| if x < 4 { WATER } else { 1 });
        assert_eq!(shape(&lake, [2, 1, 4]), [227; 4]);
        assert_eq!(shape(&lake, [3, 1, 4]), [227; 4], "a wall does not pull it down");
    }

    #[test]
    fn water_under_water_fills_its_block() {
        let mut deep = layer(|_, _| WATER);
        deep.push(([4, 2, 4], WATER));
        assert_eq!(shape(&deep, [4, 1, 4]), [255; 4]);
        // The block beside it climbs to meet it, on that side alone.
        assert_eq!(shape(&deep, [3, 1, 4]), [227, 227, 255, 255]);
    }

    #[test]
    fn a_stream_slopes_and_its_blocks_meet_edge_to_edge() {
        let stream = layer(|x, z| if z == 4 { WATER + x as u16 } else { 1 });
        for x in 0..7 {
            let (a, b) = (shape(&stream, [x, 1, 4]), shape(&stream, [x + 1, 1, 4]));
            assert_eq!((a[3], a[2]), (b[0], b[1]), "between {x} and {}", x + 1);
            assert!(a[0] > a[3], "downhill at {x}: {a:?}");
        }
    }
}
