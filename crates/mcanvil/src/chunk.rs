//! Chunk NBT structs, written against a real 26.2 chunk (DataVersion 4903)
//! dumped with `cargo run -p mcanvil --example dump_chunk`.
//!
//! Verified shape, not assumed:
//! - `sections[].biomes.palette` is a list of **TAG_String**, not a list of
//!   compounds with a `Name` key. The community wiki says otherwise, and coding
//!   to it fails to deserialize every chunk.
//! - `sections[].Y` is a **byte**, and ranges below zero (`yPos` was -4).
//! - A single-entry palette ships **no `data` array at all**. Treating that as
//!   "no data, so empty" turns whole sections of stone into air.
//! - `SkyLight`/`BlockLight` are present on only some sections, so they must be
//!   optional rather than assumed.

use crate::bits;
use serde::Deserialize;
use std::collections::HashMap;

pub const AIR: &str = "minecraft:air";

#[derive(Debug, Deserialize)]
pub struct Chunk {
    #[serde(rename = "DataVersion")]
    pub data_version: i32,
    #[serde(rename = "Status")]
    pub status: String,
    #[serde(rename = "xPos")]
    pub x_pos: i32,
    /// Index of the lowest section, in section units (-4 => world floor y=-64).
    #[serde(rename = "yPos")]
    pub y_pos: i32,
    #[serde(rename = "zPos")]
    pub z_pos: i32,
    #[serde(default)]
    pub sections: Vec<Section>,
    #[serde(rename = "Heightmaps", default)]
    pub heightmaps: HashMap<String, fastnbt::LongArray>,
}

impl Chunk {
    /// Only fully-generated chunks are safe to bake; anything else is the ragged
    /// edge of a pregeneration run.
    pub fn is_full(&self) -> bool {
        self.status == "minecraft:full"
    }

    pub fn min_y(&self) -> i32 {
        self.y_pos * 16
    }
}

/// Just enough of a chunk to place it on a map of the whole save.
///
/// `sections` is deliberately absent: serde builds only the fields it is asked
/// for, so every section's block palette and its per-state property map are
/// never constructed at all -- which is where a survey's time otherwise goes.
/// The region payload is still decompressed in full; that cost belongs to the
/// container and does not go away.
#[derive(Debug, Deserialize)]
pub struct ChunkSurface {
    #[serde(rename = "Status")]
    pub status: String,
    #[serde(rename = "xPos")]
    pub x_pos: i32,
    #[serde(rename = "yPos")]
    pub y_pos: i32,
    #[serde(rename = "zPos")]
    pub z_pos: i32,
    #[serde(rename = "Heightmaps", default)]
    pub heightmaps: HashMap<String, fastnbt::LongArray>,
}

/// Heightmaps are 9 bits per column, 256 columns to a chunk.
pub const HEIGHTMAP_BITS: u32 = 9;

impl ChunkSurface {
    pub fn is_full(&self) -> bool {
        self.status == "minecraft:full"
    }

    pub fn min_y(&self) -> i32 {
        self.y_pos * 16
    }

    /// One heightmap as world y per column, in `z * 16 + x` order.
    ///
    /// Stored values count blocks above the world floor, so the floor has to be
    /// added back -- a chunk starting at y=-64 would otherwise read as terrain
    /// 64 blocks too high.
    pub fn heights(&self, name: &str) -> Option<Vec<i32>> {
        let packed = self.heightmaps.get(name)?;
        let floor = self.min_y();
        Some(
            bits::unpack(packed, HEIGHTMAP_BITS, 256)
                .into_iter()
                .map(|v| v as i32 + floor)
                .collect(),
        )
    }
}

#[derive(Debug, Deserialize)]
pub struct Section {
    #[serde(rename = "Y")]
    pub y: i8,
    /// Absent on light-only sections above or below the block range.
    pub block_states: Option<BlockStates>,
    pub biomes: Option<Biomes>,
    #[serde(rename = "SkyLight")]
    pub sky_light: Option<fastnbt::ByteArray>,
    #[serde(rename = "BlockLight")]
    pub block_light: Option<fastnbt::ByteArray>,
}

#[derive(Debug, Deserialize)]
pub struct BlockStates {
    pub palette: Vec<BlockState>,
    /// Absent when the palette has a single entry.
    pub data: Option<fastnbt::LongArray>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct BlockState {
    #[serde(rename = "Name")]
    pub name: String,
    /// Kept in full. `fastanvil`'s convenience types drop this map entirely and
    /// explicitly filter out `waterlogged`, which the water pass needs.
    #[serde(rename = "Properties", default)]
    pub properties: HashMap<String, String>,
}

impl BlockState {
    pub fn is_air(&self) -> bool {
        matches!(
            self.name.as_str(),
            AIR | "minecraft:cave_air" | "minecraft:void_air"
        )
    }

    pub fn prop(&self, key: &str) -> Option<&str> {
        self.properties.get(key).map(String::as_str)
    }

    pub fn is_waterlogged(&self) -> bool {
        self.prop("waterlogged") == Some("true")
    }
}

/// Biome palette entries are plain strings.
#[derive(Debug, Deserialize)]
pub struct Biomes {
    pub palette: Vec<String>,
    pub data: Option<fastnbt::LongArray>,
}

impl BlockStates {
    /// 4096 palette indices in YZX order (x fastest).
    pub fn indices(&self) -> Vec<u16> {
        let bits = bits::block_bits(self.palette.len());
        let data = self.data.as_ref().map(|d| &d[..]).unwrap_or(&[]);
        bits::unpack(data, bits, 4096)
    }

    /// True when every voxel in the section is the same air block, which is the
    /// common case above terrain and worth skipping cheaply.
    pub fn is_uniform_air(&self) -> bool {
        self.palette.len() == 1 && self.palette[0].is_air()
    }
}

impl Biomes {
    /// 64 palette indices, one per 4x4x4 cell, in YZX order.
    pub fn indices(&self) -> Vec<u16> {
        let bits = bits::biome_bits(self.palette.len());
        let data = self.data.as_ref().map(|d| &d[..]).unwrap_or(&[]);
        bits::unpack(data, bits, 64)
    }
}

/// Index into a section's 4096 entries. Storage order is YZX: x varies fastest.
#[inline]
pub fn section_index(x: usize, y: usize, z: usize) -> usize {
    (y << 8) | (z << 4) | x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn section_index_is_yzx() {
        assert_eq!(section_index(0, 0, 0), 0);
        assert_eq!(section_index(1, 0, 0), 1);
        assert_eq!(section_index(0, 0, 1), 16);
        assert_eq!(section_index(0, 1, 0), 256);
        assert_eq!(section_index(15, 15, 15), 4095);
    }

    #[test]
    fn air_variants_all_count_as_air() {
        for n in ["minecraft:air", "minecraft:cave_air", "minecraft:void_air"] {
            let b = BlockState { name: n.into(), properties: HashMap::new() };
            assert!(b.is_air(), "{n}");
        }
        let stone = BlockState { name: "minecraft:stone".into(), properties: HashMap::new() };
        assert!(!stone.is_air());
    }

    #[test]
    fn waterlogged_is_read_from_properties() {
        let mut props = HashMap::new();
        props.insert("waterlogged".to_string(), "true".to_string());
        let b = BlockState { name: "minecraft:oak_stairs".into(), properties: props };
        assert!(b.is_waterlogged());
    }
}
