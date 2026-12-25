//! Generating a world onto the disk, for `pregen --pumpkin`.

use crate::{properties, World};
use anyhow::{Context, Result};
use mcanvil::{
    chunk::BlockState,
    write::{new_region_dir, write_level, write_region, NewChunk, NewSection, Paletted},
};
use pumpkin_data::{Block, BlockStateId};
use pumpkin_world::{chunk_system::Chunk, ProtoChunk};
use rayon::prelude::*;
use std::{collections::BTreeMap, path::Path};

/// What Pumpkin's block and biome tables were extracted from.
const DATA_VERSION: i32 = pumpkin_data::game_version::WORLD_VERSION;

/// Chunks held in memory at once, about 1 GB of them.
const BAND: usize = 4096;

/// The seed Minecraft makes of what was typed: the number, if it is one, and
/// otherwise Java's hash of the text.
pub fn seed_from_text(text: &str) -> i64 {
    let text = text.trim();
    text.parse().unwrap_or_else(|_| {
        text.encode_utf16().fold(0i32, |h, c| h.wrapping_mul(31).wrapping_add(c as i32)) as i64
    })
}

impl World {
    /// How many chunks [`Self::save`] writes for a radius: what Chunky does too.
    pub fn save_chunks(radius: u32) -> usize {
        (2 * radius.div_ceil(16) as usize + 1).pow(2)
    }

    /// Generate the square `center ± radius` into a new save at `root`, and
    /// return how many chunks were written -- fewer than
    /// [`Self::save_chunks`] only if `cancelled` said so.
    ///
    /// Works through the area in bands of rows. A chunk is generated once and
    /// kept until every neighbour that can still build into it has, so there is
    /// no seam where two bands meet, and memory depends on the width alone.
    pub fn save(
        &self,
        root: &Path,
        center: [i32; 2],
        radius: u32,
        progress: &dyn Fn(usize),
        cancelled: &dyn Fn() -> bool,
    ) -> Result<usize> {
        let dir = new_region_dir(root);
        std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;
        write_level(root, "world", DATA_VERSION)?;
        let states: Vec<BlockState> = (0..BlockStateId::COUNT)
            .into_par_iter()
            .map(|raw| match BlockStateId::new(raw) {
                Some(id) => BlockState {
                    name: namespaced(Block::from_state_id(id).name),
                    properties: properties(id),
                },
                None => BlockState { name: mcanvil::chunk::AIR.into(), properties: Default::default() },
            })
            .collect();

        let r = radius.div_ceil(16) as i32;
        let mid = center.map(|c| c.div_euclid(16));
        let (lo, hi) = (mid.map(|c| c - r), mid.map(|c| c + r));
        // The same apron as a window: features one chunk out, terrain two.
        let x0 = lo[0] - 2;
        let width = (hi[0] + 2 - x0 + 1) as usize;
        let band = (BAND / width).clamp(4, 32) as i32;

        // The last two rows of the band before: one with its features, one without.
        let mut carried: Vec<Option<Chunk>> = Vec::new();
        let mut regions: BTreeMap<(i32, i32), Vec<([i32; 2], Vec<u8>)>> = BTreeMap::new();
        let mut written = 0;
        let mut first = lo[1] - 1;
        while first <= hi[1] + 1 && !cancelled() {
            let last = (first + band - 1).min(hi[1] + 1);
            let mut chunks = std::mem::take(&mut carried);
            let have = (chunks.len() / width) as i32;
            let fresh: Vec<Option<Chunk>> = ((first - 1 + have)..=(last + 1))
                .flat_map(|cz| (0..width as i32).map(move |i| (x0 + i, cz)))
                .collect::<Vec<_>>()
                .into_par_iter()
                .map(|(cx, cz)| Some(self.terrain(cx, cz)))
                .collect();
            chunks.extend(fresh);
            self.features(&mut chunks, ([x0, first - 1], width), [lo[0] - 1, first], [hi[0] + 1, last], &|_| {});

            // Nothing can reach the rows above `last` any more.
            carried = chunks.split_off((last - first + 1) as usize * width);
            let done: Vec<([i32; 2], Vec<u8>)> = chunks
                .into_par_iter()
                .flatten()
                .filter_map(|c| {
                    let p = c.get_proto_chunk();
                    let inside = (lo[0]..=hi[0]).contains(&p.x) && (lo[1]..=hi[1]).contains(&p.z);
                    inside.then(|| Ok(([p.x, p.z], encode(p, &states)?)))
                })
                .collect::<Result<_>>()?;
            written += done.len();
            for (at, bytes) in done {
                regions.entry((at[1].div_euclid(32), at[0].div_euclid(32))).or_default().push((at, bytes));
            }
            // Keyed z first, so whole rows of regions are finished in order.
            let next = last.div_euclid(32);
            let open = regions.split_off(&(next, i32::MIN));
            flush(&dir, std::mem::replace(&mut regions, open))?;
            progress(written);
            first = last + 1;
        }
        flush(&dir, regions)?;
        Ok(written)
    }
}

fn flush(dir: &Path, regions: BTreeMap<(i32, i32), Vec<([i32; 2], Vec<u8>)>>) -> Result<()> {
    regions.into_par_iter().try_for_each(|((rz, rx), chunks)| write_region(dir, rx, rz, chunks))
}

fn namespaced(name: &str) -> String {
    if name.contains(':') { name.into() } else { format!("minecraft:{name}") }
}

/// Collect values into a palette. Neighbouring cells are mostly the same, and a
/// section rarely holds more than a few dozen different ones.
fn paletted<T: Copy + PartialEq>(cells: impl Iterator<Item = T>) -> Paletted<T> {
    let mut out = Paletted { palette: Vec::new(), indices: Vec::new() };
    let mut last: Option<(T, u16)> = None;
    for v in cells {
        let i = match last {
            Some((l, i)) if l == v => i,
            _ => out.palette.iter().position(|p| *p == v).unwrap_or_else(|| {
                out.palette.push(v);
                out.palette.len() - 1
            }) as u16,
        };
        last = Some((v, i));
        out.indices.push(i);
    }
    out
}

fn encode(p: &ProtoChunk, states: &[BlockState]) -> Result<Vec<u8>> {
    let bottom = p.bottom_y() as i32;
    let yzx = |n: i32| (0..n).flat_map(move |y| (0..n).flat_map(move |z| (0..n).map(move |x| (x, y, z))));
    let sections = (0..p.height() as i32 / 16)
        .map(|s| {
            let blocks = paletted(yzx(16).map(|(x, y, z)| p.get_block_state_raw(x, s * 16 + y, z)));
            let biomes = paletted(yzx(4).map(|(x, y, z)| p.get_biome(x, bottom / 4 + s * 4 + y, z).registry_id));
            NewSection {
                blocks: Paletted {
                    palette: blocks.palette.iter().map(|id| &states[id.as_u16() as usize]).collect(),
                    indices: blocks.indices,
                },
                biomes: Paletted {
                    palette: biomes.palette.into_iter().map(namespaced).collect(),
                    indices: biomes.indices,
                },
            }
        })
        .collect();
    // Pumpkin keeps the y of the top block, x-major. A save has the one above it.
    let heights = |map: &[i16]| -> Vec<i32> {
        (0..256).map(|i| (map[(i % 16) * 16 + i / 16] as i32 + 1).max(bottom)).collect()
    };
    NewChunk {
        data_version: DATA_VERSION,
        x: p.x,
        z: p.z,
        y: bottom / 16,
        sections,
        heightmaps: vec![
            ("WORLD_SURFACE", heights(&p.flat_surface_height_map)),
            ("OCEAN_FLOOR", heights(&p.flat_ocean_floor_height_map)),
            ("MOTION_BLOCKING", heights(&p.flat_motion_blocking_height_map)),
            ("MOTION_BLOCKING_NO_LEAVES", heights(&p.flat_motion_blocking_no_leaves_height_map)),
        ],
    }
    .encode()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_is_read_the_way_minecraft_reads_it() {
        assert_eq!(seed_from_text("12345"), 12345);
        assert_eq!(seed_from_text(" -5 "), -5);
        // "hello".hashCode() and "Glacier".hashCode() in Java.
        assert_eq!(seed_from_text("hello"), 99162322);
        assert_eq!(seed_from_text("Glacier"), 1772835215);
    }
}
