//! Writing a save, in the shape Minecraft 26.4.1 writes one.
//!
//! Only what this workspace reads back: blocks, biomes and heightmaps. There is
//! no light, no block entity and no world generation settings, so what comes out
//! is a landscape to render and not a world to play. Biomes are written per
//! 4x4x4 cell, as 26.2 did and as worldgen makes them; the per-block ones of
//! 26.4.1 are the same cells with their borders jittered.

use crate::{
    bits,
    chunk::{BlockState, HEIGHTMAP_BITS},
    paths::Dimension,
};
use anyhow::{Context, Result};
use fastnbt::{LongArray, Value};
use serde::Serialize;
use std::{
    collections::HashMap,
    io::Write,
    path::{Path, PathBuf},
};

/// A palette and one index into it per cell, in YZX order.
pub struct Paletted<T> {
    pub palette: Vec<T>,
    pub indices: Vec<u16>,
}

impl<T> Paletted<T> {
    /// The packed `data` array, absent for a single-entry palette.
    fn data(&self, bits: u32) -> Option<LongArray> {
        (bits > 0).then(|| LongArray::new(bits::pack(&self.indices, bits)))
    }
}

/// One 16-block-high slice of a chunk: 4096 blocks and 64 biome cells.
pub struct NewSection<'a> {
    pub blocks: Paletted<&'a BlockState>,
    pub biomes: Paletted<String>,
}

pub struct NewChunk<'a> {
    pub data_version: i32,
    pub x: i32,
    pub z: i32,
    /// The lowest section, in section units.
    pub y: i32,
    /// From the lowest section up, without gaps.
    pub sections: Vec<NewSection<'a>>,
    /// By name, the world y of the first free block per column, in `z * 16 + x`
    /// order -- the convention [`crate::chunk::ChunkSurface::heights`] reads.
    pub heightmaps: Vec<(&'static str, Vec<i32>)>,
}

#[derive(Serialize)]
struct Root {
    #[serde(rename = "DataVersion")]
    data_version: i32,
    #[serde(rename = "xPos")]
    x: i32,
    #[serde(rename = "yPos")]
    y: i32,
    #[serde(rename = "zPos")]
    z: i32,
    status: &'static str,
    #[serde(rename = "Heightmaps")]
    heightmaps: HashMap<&'static str, LongArray>,
    sections: Vec<Section>,
}

#[derive(Serialize)]
struct Section {
    #[serde(rename = "Y")]
    y: i8,
    block_states: Container,
    biomes: Container,
}

#[derive(Serialize)]
struct Container {
    palette: Vec<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<LongArray>,
}

/// A block palette in whichever of the forms [`BlockState`] documents applies.
fn palette(states: &[&BlockState]) -> Vec<Value> {
    let plain = states.iter().all(|s| s.properties.is_empty());
    let string = |s: &str| Value::String(s.to_string());
    states
        .iter()
        .map(|s| {
            if plain {
                return string(&s.name);
            }
            if s.properties.is_empty() {
                return Value::Compound(HashMap::from([(String::new(), string(&s.name))]));
            }
            let props = s.properties.iter().map(|(k, v)| (k.clone(), string(v))).collect();
            Value::Compound(HashMap::from([
                ("id".to_string(), string(&s.name)),
                ("properties".to_string(), Value::Compound(props)),
            ]))
        })
        .collect()
}

impl NewChunk<'_> {
    /// The chunk as a region file stores it: NBT, compressed as LZ4.
    pub fn encode(&self) -> Result<Vec<u8>> {
        let floor = self.y * 16;
        let root = Root {
            data_version: self.data_version,
            x: self.x,
            y: self.y,
            z: self.z,
            status: "minecraft:full",
            heightmaps: self
                .heightmaps
                .iter()
                .map(|(name, heights)| {
                    let stored: Vec<u16> =
                        heights.iter().map(|h| (h - floor).max(0) as u16).collect();
                    (*name, LongArray::new(bits::pack(&stored, HEIGHTMAP_BITS)))
                })
                .collect(),
            sections: self
                .sections
                .iter()
                .zip(self.y..)
                .map(|(s, y)| Section {
                    y: y as i8,
                    block_states: Container {
                        palette: palette(&s.blocks.palette),
                        data: s.blocks.data(bits::block_bits(s.blocks.palette.len())),
                    },
                    biomes: Container {
                        palette: s.biomes.palette.iter().cloned().map(Value::String).collect(),
                        data: s.biomes.data(bits::biome_bits(s.biomes.palette.len())),
                    },
                })
                .collect(),
        };
        let nbt = fastnbt::to_bytes(&root)?;
        Ok(mca::write::PendingData::compress(&nbt, &mca::Compression::Lz4, &())?)
    }
}

/// Where a new save keeps its overworld regions.
pub fn new_region_dir(save_root: &Path) -> PathBuf {
    save_root.join(Dimension::Overworld.modern()).join("region")
}

/// Write region `(rx, rz)` out of [`NewChunk::encode`]d chunks, each with its
/// world chunk coordinates.
pub fn write_region(dir: &Path, rx: i32, rz: i32, chunks: Vec<([i32; 2], Vec<u8>)>) -> Result<()> {
    let path = dir.join(format!("r.{rx}.{rz}.mca"));
    let packed = chunks
        .into_iter()
        .map(|([x, z], bytes)| mca::write::PackedChunk {
            sector_size: mca::RegionWriter::sector_size(bytes.len(), &mca::Compression::Lz4),
            compressed: bytes.into(),
            compression: mca::Compression::Lz4,
            chunk: (x.rem_euclid(32) as u8, z.rem_euclid(32) as u8),
            timestamp: None,
        })
        .collect();
    let file = std::fs::File::create(&path)
        .with_context(|| format!("creating {}", path.display()))?;
    let mut out = std::io::BufWriter::new(file);
    mca::RegionWriter::write_packed(&mut out, packed)?;
    out.flush().with_context(|| format!("writing {}", path.display()))
}

/// The two facts [`crate::level::read_level`] wants from a `level.dat`.
pub fn write_level(save_root: &Path, name: &str, data_version: i32) -> Result<()> {
    let nbt = fastnbt::to_bytes(&fastnbt::nbt!({
        "Data": { "LevelName": name, "DataVersion": data_version },
    }))?;
    let path = save_root.join("level.dat");
    let file = std::fs::File::create(&path)
        .with_context(|| format!("creating {}", path.display()))?;
    let mut gz = flate2::write::GzEncoder::new(file, flate2::Compression::default());
    gz.write_all(&nbt)?;
    gz.finish().with_context(|| format!("writing {}", path.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{chunk::section_index, level::read_level, region::Region};

    #[test]
    fn a_written_chunk_reads_back_as_it_was() {
        let state = |name: &str, props: &[(&str, &str)]| BlockState {
            name: name.into(),
            properties: props.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect(),
        };
        let (stone, air) = (state("minecraft:stone", &[]), state("minecraft:air", &[]));
        let log = state("minecraft:oak_log", &[("axis", "x")]);

        let mut indices = vec![0u16; 4096];
        indices[section_index(3, 5, 7)] = 2;
        indices[section_index(15, 15, 15)] = 1;
        let biome = |names: &[&str], indices: Vec<u16>| Paletted {
            palette: names.iter().map(|n| n.to_string()).collect(),
            indices,
        };
        let three: Vec<u16> = (0..64).map(|i| i % 3).collect();
        let heights: Vec<i32> = (0..256).map(|i| -64 + i).collect();
        let new = NewChunk {
            data_version: 5141,
            x: -1,
            z: 34,
            y: -4,
            sections: vec![
                NewSection {
                    blocks: Paletted { palette: vec![&stone], indices: vec![0; 4096] },
                    biomes: biome(&["minecraft:plains"], vec![0; 64]),
                },
                NewSection {
                    blocks: Paletted { palette: vec![&air, &stone, &log], indices: indices.clone() },
                    biomes: biome(&["minecraft:a", "minecraft:b", "minecraft:c"], three.clone()),
                },
            ],
            heightmaps: vec![("OCEAN_FLOOR", heights.clone())],
        };

        let root = std::env::temp_dir().join(format!("mcanvil-write-{}", std::process::id()));
        let dir = new_region_dir(&root);
        std::fs::create_dir_all(&dir).unwrap();
        write_region(&dir, -1, 1, vec![([-1, 34], new.encode().unwrap())]).unwrap();
        write_level(&root, "a name", 5141).unwrap();

        assert_eq!(crate::paths::region_dir(&root, Dimension::Overworld), Some(dir.clone()));
        let level = read_level(&root).unwrap();
        assert_eq!((level.name.as_deref(), level.data_version), (Some("a name"), Some(5141)));

        let region = Region::open(&dir.join("r.-1.1.mca")).unwrap();
        assert_eq!(region.present().unwrap(), [(31, 2)]);
        let c = region.read_chunk(31, 2).unwrap();
        assert_eq!((c.x_pos, c.y_pos, c.z_pos, c.data_version), (-1, -4, 34, 5141));
        assert_eq!(c.sections.iter().map(|s| s.y).collect::<Vec<_>>(), [-4, -3]);
        let blocks = |i: usize| c.sections[i].block_states.as_ref().unwrap();
        assert_eq!(blocks(0).palette, [stone.clone()]);
        assert!(blocks(0).data.is_none(), "a uniform section has no data");
        assert_eq!(blocks(1).palette, [air.clone(), stone.clone(), log.clone()]);
        assert_eq!(blocks(1).indices(), indices);
        assert_eq!(c.sections[1].biomes.as_ref().unwrap().indices(), three);
        let surface = region.read_surface(31, 2).unwrap();
        assert_eq!(surface.heights("OCEAN_FLOOR").unwrap(), heights);
        std::fs::remove_dir_all(&root).unwrap();
    }
}
