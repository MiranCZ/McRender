//! Chunk NBT structs, written against real 26.2 and 26.4.1 chunks (DataVersion
//! 4903 and 5141) dumped with `cargo run -p mcanvil --example dump_chunk`.
//! Both spellings are read, because a world played across the update holds both:
//! a chunk keeps its old form until the game next saves it.
//!
//! Verified shape, not assumed:
//! - `sections[].biomes.palette` is a list of **TAG_String**, not a list of
//!   compounds with a `Name` key. The community wiki says otherwise, and coding
//!   to it fails to deserialize every chunk.
//! - `sections[].Y` is a **byte**, and ranges below zero (`yPos` was -4).
//! - A single-entry palette ships **no `data` array at all**. Treating that as
//!   "no data, so empty" turns whole sections of stone into air.
//! - 26.4.1 writes `status` where 26.2 wrote `Status`, and has three shapes for a
//!   block palette entry; see [`BlockState`]. A finished chunk's `biomes` went
//!   from 64 entries to 4096 under the same key; see [`Biomes`].
//! - `SkyLight`/`BlockLight` are present on only some sections, so they must be
//!   optional rather than assumed.

use crate::{bits, defaults};
use serde::{de, Deserialize, Deserializer};
use std::{collections::HashMap, fmt};

pub const AIR: &str = "minecraft:air";

#[derive(Debug, Deserialize)]
pub struct Chunk {
    #[serde(rename = "DataVersion")]
    pub data_version: i32,
    #[serde(rename = "Status", alias = "status")]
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
    #[serde(rename = "Status", alias = "status")]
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

/// One palette entry. 26.2 always wrote `{Name, Properties?}`. 26.4.1 writes
///
/// - `"minecraft:stone"`, when no state in the palette has properties;
/// - `{"": "minecraft:stone"}`, when another one does. An NBT list holds one type,
///   so the bare names are boxed to sit beside the compounds;
/// - `{id, properties}`, for a state that has some.
///
/// A bare name in 26.4.1 also stands for the *default* state of a block that does
/// have properties: an upright log is just its name. Those are filled back in
/// here, so that nothing downstream has to know. 26.2 wrote every state out.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockState {
    pub name: String,
    /// Kept in full. `fastanvil`'s convenience types drop this map entirely and
    /// explicitly filter out `waterlogged`, which the water pass needs.
    pub properties: HashMap<String, String>,
}

impl<'de> Deserialize<'de> for BlockState {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Entry;

        impl<'de> de::Visitor<'de> for Entry {
            type Value = BlockState;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a block name or a block state compound")
            }

            fn visit_str<E: de::Error>(self, name: &str) -> Result<BlockState, E> {
                Ok(BlockState::from_file(name.into(), HashMap::new()))
            }

            fn visit_map<A: de::MapAccess<'de>>(self, mut map: A) -> Result<BlockState, A::Error> {
                let (mut name, mut properties) = (None, HashMap::new());
                while let Some(key) = map.next_key::<String>()? {
                    match key.as_str() {
                        "Name" | "id" | "" => name = Some(map.next_value()?),
                        "Properties" | "properties" => properties = map.next_value()?,
                        _ => {
                            map.next_value::<de::IgnoredAny>()?;
                        }
                    }
                }
                let name = name.ok_or_else(|| de::Error::custom("a block state with no name"))?;
                Ok(BlockState::from_file(name, properties))
            }
        }

        d.deserialize_any(Entry)
    }
}

impl BlockState {
    /// What a palette entry stands for.
    fn from_file(name: String, properties: HashMap<String, String>) -> Self {
        let properties = match defaults::of(&name) {
            Some(default) if properties.is_empty() => default.clone(),
            _ => properties,
        };
        Self { name, properties }
    }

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
///
/// 26.2 stores one per 4x4x4 cell, 64 to a section. 26.4.1 stores one per block
/// in a finished chunk, and nothing but the length of `data` says which it is.
/// Read at the wrong size every index is still a valid one, so the symptom is
/// not an error but grass in the colour of another biome.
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
    /// Entries per axis: 16 when there is one per block, 4 when one per cell.
    pub fn side(&self) -> usize {
        // 64 entries take at most 8 longs, and 4096 at least 64.
        if self.data.as_ref().is_some_and(|d| d.len() >= 64) { 16 } else { 4 }
    }

    /// `side()` cubed palette indices, in YZX order.
    pub fn indices(&self) -> Vec<u16> {
        let bits = bits::biome_bits(self.palette.len());
        let data = self.data.as_ref().map(|d| &d[..]).unwrap_or(&[]);
        bits::unpack(data, bits, self.side().pow(3))
    }

    /// The biome of one block, by its position in the section.
    pub fn at(&self, x: usize, y: usize, z: usize) -> Option<&str> {
        if self.palette.len() == 1 {
            return self.palette.first().map(String::as_str);
        }
        let (n, cell) = (self.side(), 16 / self.side());
        let i = ((y / cell) * n + z / cell) * n + x / cell;
        self.palette.get(*self.indices().get(i)? as usize).map(String::as_str)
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

    /// Every shape counted in real worlds of both versions, in one place.
    #[test]
    fn both_versions_spellings_of_a_chunk_read_the_same() {
        use fastnbt::nbt;
        let read = |v: fastnbt::Value| -> Chunk {
            fastnbt::from_bytes(&fastnbt::to_bytes(&v).unwrap()).unwrap()
        };
        let old = read(nbt!({
            "DataVersion": 4903, "Status": "minecraft:full", "xPos": 1, "yPos": -4, "zPos": 2,
            "sections": [
                { "Y": 0_i8, "block_states": { "palette": [{ "Name": "minecraft:stone" }] } },
                { "Y": 1_i8, "block_states": { "palette": [
                    { "Name": "minecraft:dirt" },
                    { "Name": "minecraft:oak_log", "Properties": { "axis": "y" } },
                ] } },
            ],
        }));
        let new = nbt!({
            "DataVersion": 5141, "status": "minecraft:full", "xPos": 1, "yPos": -4, "zPos": 2,
            "sections": [
                { "Y": 0_i8, "block_states": { "palette": ["minecraft:stone"] } },
                { "Y": 1_i8, "block_states": { "palette": [
                    { "": "minecraft:dirt" },
                    { "id": "minecraft:oak_log", "properties": { "axis": "y" } },
                ] } },
            ],
        });
        let surface: ChunkSurface =
            fastnbt::from_bytes(&fastnbt::to_bytes(&new).unwrap()).unwrap();
        assert!(surface.is_full());

        let new = read(new);
        assert!(old.is_full() && new.is_full());
        let palettes = |c: &Chunk| -> Vec<Vec<BlockState>> {
            c.sections.iter().map(|s| s.block_states.as_ref().unwrap().palette.clone()).collect()
        };
        assert_eq!(palettes(&old), palettes(&new));
        assert_eq!(palettes(&new)[1][1].prop("axis"), Some("y"));
        assert_eq!(palettes(&new)[0][0].name, "minecraft:stone");
    }

    /// An upright log is saved as its name alone. Read as a log with no direction
    /// it came out lying down, in every tree of every 26.4.1 world.
    #[test]
    fn a_bare_name_is_the_default_state() {
        use fastnbt::nbt;
        let read = |v: fastnbt::Value| -> BlockStates {
            fastnbt::from_bytes(&fastnbt::to_bytes(&v).unwrap()).unwrap()
        };
        let alone = read(nbt!({ "palette": ["minecraft:acacia_log", "minecraft:stone"] })).palette;
        assert_eq!(alone[0].prop("axis"), Some("y"));
        assert!(alone[1].properties.is_empty());

        let boxed = read(nbt!({ "palette": [
            { "": "minecraft:tube_coral" },
            { "id": "minecraft:acacia_log", "properties": { "axis": "x" } },
        ] }))
        .palette;
        assert!(boxed[0].is_waterlogged());
        assert_eq!(boxed[1].prop("axis"), Some("x"));
    }

    #[test]
    fn biomes_are_read_per_cell_or_per_block_by_their_length() {
        let palette: Vec<String> = ["a", "b", "c"].map(String::from).into();
        let read = |n: usize, i: usize| {
            let mut v = vec![0u16; n * n * n];
            v[i] = 2;
            Biomes { palette: palette.clone(), data: Some(fastnbt::LongArray::new(bits::pack(&v, 2))) }
        };
        let cells = read(4, (3 * 4 + 1) * 4 + 2);
        assert_eq!(cells.side(), 4);
        assert_eq!(cells.at(8, 12, 4), Some("c"));
        assert_eq!(cells.at(11, 15, 7), Some("c"));
        assert_eq!(cells.at(7, 12, 4), Some("a"));

        let blocks = read(16, section_index(9, 13, 6));
        assert_eq!(blocks.side(), 16);
        assert_eq!(blocks.at(9, 13, 6), Some("c"));
        assert_eq!(blocks.at(8, 13, 6), Some("a"));

        let one = Biomes { palette: vec!["a".into()], data: None };
        assert_eq!(one.at(15, 0, 15), Some("a"));
    }

    #[test]
    fn a_palette_entry_without_a_name_is_an_error() {
        let v = fastnbt::nbt!({ "properties": { "axis": "y" } });
        assert!(fastnbt::from_bytes::<BlockState>(&fastnbt::to_bytes(&v).unwrap()).is_err());
    }

    #[test]
    fn waterlogged_is_read_from_properties() {
        let mut props = HashMap::new();
        props.insert("waterlogged".to_string(), "true".to_string());
        let b = BlockState { name: "minecraft:oak_stairs".into(), properties: props };
        assert!(b.is_waterlogged());
    }
}
