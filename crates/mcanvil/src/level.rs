//! `level.dat`: the two facts about a save that are not in its region files.
//!
//! A chunk's own `DataVersion` says when *that chunk* was last written, and a
//! world played across an update carries several. `level.dat` says which
//! Minecraft owns the save, which is the number worth showing next to the
//! version the asset tables were compiled from.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::{
    io::Read,
    path::{Path, PathBuf},
};

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Level {
    pub name: Option<String>,
    pub data_version: Option<i32>,
}

#[derive(Deserialize)]
struct Root {
    #[serde(rename = "Data")]
    data: Option<Data>,
}

#[derive(Deserialize)]
struct Data {
    #[serde(rename = "LevelName")]
    level_name: Option<String>,
    #[serde(rename = "DataVersion")]
    data_version: Option<i32>,
}

/// `<save>/level.dat`, if there is one.
pub fn level_path(save_root: &Path) -> Option<PathBuf> {
    let p = save_root.join("level.dat");
    p.is_file().then_some(p)
}

/// Read a save's name and data version.
///
/// Vanilla writes gzipped NBT, but a file that has been through a tool or an
/// editor is occasionally raw, so the magic is tested rather than assumed --
/// failing to read `level.dat` would otherwise look like "this is not a save".
pub fn read_level(save_root: &Path) -> Result<Level> {
    let path = level_path(save_root)
        .ok_or_else(|| anyhow::anyhow!("no level.dat under {}", save_root.display()))?;
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let nbt = decompress(&bytes).with_context(|| format!("decoding {}", path.display()))?;

    let root: Root = fastnbt::from_bytes(&nbt)
        .with_context(|| format!("parsing {}", path.display()))?;
    let data = root.data.unwrap_or(Data { level_name: None, data_version: None });
    Ok(Level { name: data.level_name, data_version: data.data_version })
}

fn decompress(bytes: &[u8]) -> Result<Vec<u8>> {
    if bytes.starts_with(&[0x1f, 0x8b]) {
        let mut out = Vec::new();
        flate2::read::GzDecoder::new(bytes).read_to_end(&mut out)?;
        return Ok(out);
    }
    // zlib, which some third-party writers use where vanilla uses gzip.
    if bytes.first().is_some_and(|b| b & 0x0f == 8) && bytes.len() > 2 {
        let mut out = Vec::new();
        if flate2::read::ZlibDecoder::new(bytes).read_to_end(&mut out).is_ok() {
            return Ok(out);
        }
    }
    Ok(bytes.to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uncompressed_nbt_is_passed_through_untouched() {
        let raw = b"\x0a\x00\x00\x00".to_vec();
        assert_eq!(decompress(&raw).unwrap(), raw);
    }

    #[test]
    fn gzip_is_recognised_by_its_magic() {
        use std::io::Write;
        let mut e = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::fast());
        e.write_all(b"hello nbt").unwrap();
        let packed = e.finish().unwrap();

        assert_eq!(decompress(&packed).unwrap(), b"hello nbt");
    }

    #[test]
    fn a_save_without_a_level_dat_says_so_rather_than_panicking() {
        let tmp = std::env::temp_dir().join(format!("mcanvil-level-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        assert!(level_path(&tmp).is_none());
        assert!(read_level(&tmp).is_err());
        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
