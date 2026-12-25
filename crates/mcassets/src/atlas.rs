//! Texture atlas pages.
//!
//! Every sprite is point-upsampled into a fixed 64x64 cell. 16 px vanilla art
//! goes up 4x and 32 px art 2x, so **mip level 2 (resp. 1) is bit-identical to
//! the source**: near surfaces stay as crisp as the original pixels while
//! trilinear filtering still has a real mip chain to work with at range.
//!
//! Uniform cells also make the atlas bleed-free for free. Cell size and page
//! size are both powers of two and the grid starts at the origin, so a plain
//! 2x2 box reduction never averages across a cell boundary until cells are down
//! to a single texel -- seven levels. Per-cell mip code would be equivalent, and
//! a per-material UV rect is still applied in the shader for the filter taps.

use crate::sprite::{point_upsample, Alpha, Sprite};
use std::collections::HashMap;

pub const CELL: u32 = 64;
pub const PAGE: u32 = 4096;
pub const CELLS_PER_ROW: u32 = PAGE / CELL;
pub const CELLS_PER_PAGE: u32 = CELLS_PER_ROW * CELLS_PER_ROW;
/// 64 -> 32 -> 16 -> 8 -> 4 -> 2 -> 1 per cell.
pub const MIPS: u32 = 7;

/// How a sprite's mip chain treats alpha, from its `.mcmeta`.
///
/// Measured in 26.2: 13 sprites request `dark_cutout` (every leaf, plus mangrove
/// roots), 27 `strict_cutout` (flowers, amethyst buds), 5 `mean` (glass and
/// redstone dust).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MipStrategy {
    #[default]
    Mean,
    /// Keep coverage at range. Averaging alpha turns a canopy into lace and a
    /// flower into a smudge well before the sprite is a pixel across.
    KeepCoverage,
}

#[derive(Debug, Clone)]
pub struct SpriteMeta {
    pub name: String,
    pub alpha: Alpha,
    pub frames: u32,
    pub source_size: u32,
}

/// `Default` is the empty atlas: every lookup misses and lands on slot 0, which
/// is what a packing test wants and what nothing else should ever hold.
#[derive(Default)]
pub struct Atlas {
    pub layers: u32,
    /// One entry per mip level; each is `layers` pages of RGBA8, tightly packed.
    pub levels: Vec<Vec<u8>>,
    pub meta: Vec<SpriteMeta>,
    index: HashMap<String, u16>,
}

/// Slot 0 is a magenta checker, so a texture that failed to resolve is loud.
fn missing_cell() -> Vec<u8> {
    let mut px = vec![0u8; (CELL * CELL * 4) as usize];
    for y in 0..CELL {
        for x in 0..CELL {
            let i = ((y * CELL + x) * 4) as usize;
            let on = ((x / 8) + (y / 8)) % 2 == 0;
            px[i..i + 4].copy_from_slice(if on {
                &[255, 0, 255, 255]
            } else {
                &[40, 0, 40, 255]
            });
        }
    }
    px
}

fn blit_cell(page: &mut [u8], slot: u32, cell: &[u8]) {
    let local = slot % CELLS_PER_PAGE;
    let (cx, cy) = (local % CELLS_PER_ROW, local / CELLS_PER_ROW);
    for y in 0..CELL {
        let dst = (((cy * CELL + y) * PAGE + cx * CELL) * 4) as usize;
        let src = (y * CELL * 4) as usize;
        page[dst..dst + (CELL * 4) as usize].copy_from_slice(&cell[src..src + (CELL * 4) as usize]);
    }
}

/// One 2x2 box reduction, with colour averaged in proportion to alpha.
///
/// An unweighted RGB average pulls colour toward whatever the artist left in the
/// fully transparent texels -- usually black -- and that is the dark halo around
/// every distant leaf and grass blade. Weighting by alpha ignores those texels
/// entirely.
fn reduce(src: &[u8], w: u32, h: u32, strategy: &[MipStrategy], slot_of: &dyn Fn(u32, u32) -> u32) -> Vec<u8> {
    let (nw, nh) = ((w / 2).max(1), (h / 2).max(1));
    let mut out = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        for x in 0..nw {
            let mut acc = [0.0f32; 3];
            let mut wsum = 0.0f32;
            let mut asum = 0u32;
            let mut amax = 0u8;
            for dy in 0..2 {
                for dx in 0..2 {
                    let i = (((y * 2 + dy) * w + x * 2 + dx) * 4) as usize;
                    let a = src[i + 3];
                    let af = a as f32;
                    for c in 0..3 {
                        acc[c] += src[i + c] as f32 * af;
                    }
                    wsum += af;
                    asum += a as u32;
                    amax = amax.max(a);
                }
            }
            let o = ((y * nw + x) * 4) as usize;
            for c in 0..3 {
                out[o + c] = if wsum > 0.0 { (acc[c] / wsum).round() as u8 } else { 0 };
            }
            let keep = strategy
                .get(slot_of(x, y) as usize)
                .copied()
                .unwrap_or_default()
                == MipStrategy::KeepCoverage;
            out[o + 3] = if keep { amax } else { (asum / 4) as u8 };
        }
    }
    out
}

impl Atlas {
    /// Pack `sprites` into pages. Order is the caller's; slot 0 is reserved.
    pub fn build(sprites: &[(Sprite, MipStrategy)]) -> Self {
        let total = sprites.len() as u32 + 1;
        let layers = total.div_ceil(CELLS_PER_PAGE).max(1);
        let page_bytes = (PAGE * PAGE * 4) as usize;

        let mut level0 = vec![0u8; page_bytes * layers as usize];
        let mut meta = vec![SpriteMeta {
            name: "__missing".into(),
            alpha: Alpha::Solid,
            frames: 1,
            source_size: CELL,
        }];
        let mut index = HashMap::new();
        let mut strategies = vec![MipStrategy::Mean];

        blit_cell(&mut level0[..page_bytes], 0, &missing_cell());

        for (i, (sp, strat)) in sprites.iter().enumerate() {
            let slot = i as u32 + 1;
            let factor = CELL / sp.size.max(1);
            let cell = if factor >= 1 && sp.size * factor == CELL {
                point_upsample(&sp.rgba, sp.size, factor)
            } else {
                // Art larger than a cell (a 128 px resource pack) is point-sampled
                // down rather than dropped; vanilla never takes this branch.
                let mut c = vec![0u8; (CELL * CELL * 4) as usize];
                for y in 0..CELL {
                    for x in 0..CELL {
                        let sx = x * sp.size / CELL;
                        let sy = y * sp.size / CELL;
                        let s = ((sy * sp.size + sx) * 4) as usize;
                        let d = ((y * CELL + x) * 4) as usize;
                        c[d..d + 4].copy_from_slice(&sp.rgba[s..s + 4]);
                    }
                }
                c
            };
            let layer = (slot / CELLS_PER_PAGE) as usize;
            blit_cell(
                &mut level0[layer * page_bytes..(layer + 1) * page_bytes],
                slot,
                &cell,
            );
            index.insert(sp.name.clone(), slot as u16);
            meta.push(SpriteMeta {
                name: sp.name.clone(),
                alpha: sp.alpha,
                frames: sp.frames,
                source_size: sp.size,
            });
            strategies.push(*strat);
        }

        // Mip chain, per level over every layer at once.
        let mut levels = vec![level0];
        for m in 1..MIPS {
            let prev = &levels[(m - 1) as usize];
            let pw = PAGE >> (m - 1);
            let nw = PAGE >> m;
            let cell_prev = CELL >> (m - 1);
            let per_layer_prev = (pw * pw * 4) as usize;
            let per_layer_new = (nw * nw * 4) as usize;
            let mut next = vec![0u8; per_layer_new * layers as usize];
            for l in 0..layers as usize {
                // Which slot a destination texel belongs to, so the right alpha
                // rule is applied to each sprite's own cells.
                let cells_row = pw / cell_prev;
                let base = l as u32 * CELLS_PER_PAGE;
                let slot_of = move |x: u32, y: u32| {
                    let c = cell_prev / 2;
                    base + (y / c) * cells_row + (x / c)
                };
                let r = reduce(
                    &prev[l * per_layer_prev..(l + 1) * per_layer_prev],
                    pw,
                    pw,
                    &strategies,
                    &slot_of,
                );
                next[l * per_layer_new..(l + 1) * per_layer_new].copy_from_slice(&r);
            }
            levels.push(next);
        }

        Self { layers, levels, meta, index }
    }

    pub fn slot(&self, name: &str) -> Option<u16> {
        self.index.get(name).copied()
    }

    pub fn bytes(&self) -> usize {
        self.levels.iter().map(|l| l.len()).sum()
    }

    pub fn counts(&self) -> (usize, usize, usize) {
        let mut s = 0;
        let mut c = 0;
        let mut t = 0;
        for m in &self.meta {
            match m.alpha {
                Alpha::Solid => s += 1,
                Alpha::Cutout => c += 1,
                Alpha::Translucent => t += 1,
            }
        }
        (s, c, t)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sprite(name: &str, fill: [u8; 4]) -> Sprite {
        Sprite {
            name: name.into(),
            size: 16,
            rgba: fill.iter().copied().cycle().take(16 * 16 * 4).collect(),
            alpha: Alpha::Solid,
            frames: 1,
        }
    }

    #[test]
    fn a_sprite_lands_in_its_own_cell_and_nowhere_else() {
        let a = Atlas::build(&[
            (sprite("red", [255, 0, 0, 255]), MipStrategy::Mean),
            (sprite("green", [0, 255, 0, 255]), MipStrategy::Mean),
        ]);
        assert_eq!(a.layers, 1);
        assert_eq!(a.slot("red"), Some(1));
        assert_eq!(a.slot("green"), Some(2));

        let px = |x: u32, y: u32| {
            let i = ((y * PAGE + x) * 4) as usize;
            [a.levels[0][i], a.levels[0][i + 1], a.levels[0][i + 2]]
        };
        // Slot 1 occupies x in 64..128 of the first cell row.
        assert_eq!(px(64, 0), [255, 0, 0]);
        assert_eq!(px(127, 63), [255, 0, 0]);
        assert_eq!(px(128, 0), [0, 255, 0]);
        // Slot 0 is the magenta miss marker, untouched by either sprite.
        assert_eq!(px(0, 0), [255, 0, 255]);
    }

    /// The reason for the uniform power-of-two grid: a whole-image box reduction
    /// must not mix two sprites together.
    #[test]
    fn mip_reduction_never_bleeds_between_cells() {
        let a = Atlas::build(&[
            (sprite("red", [255, 0, 0, 255]), MipStrategy::Mean),
            (sprite("green", [0, 255, 0, 255]), MipStrategy::Mean),
        ]);
        assert_eq!(a.levels.len(), MIPS as usize);
        for m in 0..MIPS as usize {
            let w = PAGE >> m;
            let cell = CELL >> m;
            let at = |x: u32, y: u32| {
                let i = ((y * w + x) * 4) as usize;
                [a.levels[m][i], a.levels[m][i + 1], a.levels[m][i + 2]]
            };
            // Every texel of slot 1 stays pure red at every level, right up to
            // the boundary with slot 2.
            for y in 0..cell {
                for x in cell..cell * 2 {
                    assert_eq!(at(x, y), [255, 0, 0], "mip {m} at {x},{y}");
                }
            }
            assert_eq!(at(cell * 2, 0), [0, 255, 0], "mip {m} neighbour");
        }
    }

    /// Averaging RGB across fully transparent texels is what puts a black halo
    /// around distant foliage.
    #[test]
    fn transparent_texels_do_not_darken_the_mip() {
        let mut rgba = vec![0u8; 16 * 16 * 4];
        for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
            // A checker of opaque white and transparent black.
            px.copy_from_slice(if i % 2 == 0 {
                &[255, 255, 255, 255]
            } else {
                &[0, 0, 0, 0]
            });
        }
        let sp = Sprite { name: "checker".into(), size: 16, rgba, alpha: Alpha::Cutout, frames: 1 };
        let a = Atlas::build(&[(sp, MipStrategy::Mean)]);

        // Mip 2 undoes the 4x upsample exactly, so it still reads as the source:
        // one texel per source texel, alpha untouched. This is the reason for
        // point-upsampling rather than filtering.
        let w2 = PAGE >> 2;
        let cell2 = CELL >> 2;
        let px2 = |x: u32, y: u32| {
            let i = ((y * w2 + (cell2 + x)) * 4) as usize;
            [a.levels[2][i], a.levels[2][i + 1], a.levels[2][i + 2], a.levels[2][i + 3]]
        };
        assert_eq!(px2(0, 0), [255, 255, 255, 255]);
        assert_eq!(px2(1, 0)[3], 0, "the transparent half of the checker survives");

        // Mip 3 is the first real average: two opaque white and two transparent
        // black texels. Colour must stay white; only alpha may drop.
        let cell3 = CELL >> 3;
        let i = (cell3 * 4) as usize;
        let px = &a.levels[3][i..i + 4];
        assert_eq!([px[0], px[1], px[2]], [255, 255, 255], "colour was dragged toward black");
        assert!(px[3] > 0 && px[3] < 255, "alpha should average, got {}", px[3]);
    }

    #[test]
    fn keep_coverage_holds_alpha_where_mean_would_fade_it() {
        let mut rgba = vec![0u8; 16 * 16 * 4];
        for (i, px) in rgba.chunks_exact_mut(4).enumerate() {
            px.copy_from_slice(if i % 4 == 0 {
                &[0, 200, 0, 255]
            } else {
                &[0, 0, 0, 0]
            });
        }
        let leaf =
            Sprite { name: "leaf".into(), size: 16, rgba: rgba.clone(), alpha: Alpha::Cutout, frames: 1 };
        let flat = Sprite { name: "flat".into(), size: 16, rgba, alpha: Alpha::Cutout, frames: 1 };
        let a = Atlas::build(&[
            (leaf, MipStrategy::KeepCoverage),
            (flat, MipStrategy::Mean),
        ]);
        let m = MIPS as usize - 1;
        let w = PAGE >> m;
        let cell = CELL >> m; // 1 texel per cell at the last level
        let alpha_at = |slot: u32| {
            let (cx, cy) = (slot % CELLS_PER_ROW, slot / CELLS_PER_ROW);
            let i = (((cy * cell) * w + cx * cell) * 4 + 3) as usize;
            a.levels[m][i]
        };
        assert_eq!(alpha_at(1), 255, "coverage-preserving sprite should stay opaque");
        assert!(alpha_at(2) < 128, "mean sprite should fade, got {}", alpha_at(2));
    }
}
