//! Biome colours.
//!
//! Without this the world renders grey-green: `grass_block_top`, every leaf
//! sprite and all the short grass are deliberately desaturated art that only
//! becomes a colour once multiplied by a per-biome tint. `spruce_leaves.png` is
//! literally PNG colour type 0.
//!
//! The 26.2 schema differs from the community wiki in two ways that both cause
//! a hard deserialization failure rather than a wrong colour, so they are worth
//! stating:
//!
//! - Colours are **hex strings** (`"#3f76e4"`), not the decimal integers older
//!   versions and the wiki use.
//! - `sky_color` has moved out of `effects` into
//!   `attributes["minecraft:visual/sky_color"]`.
//!
//! Measured over the 66 overworld biome files: all 66 set `water_color`, 6 set
//! `grass_color`, 7 set `foliage_color`, 4 set `dry_foliage_color`, and 3 set
//! `grass_color_modifier`. Everything else comes from the colormaps.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::{collections::HashMap, path::Path};

#[derive(Deserialize, Debug, Default)]
struct BiomeFile {
    #[serde(default)]
    temperature: f32,
    #[serde(default)]
    downfall: f32,
    #[serde(default)]
    effects: Effects,
    #[serde(default)]
    attributes: HashMap<String, serde_json::Value>,
}

#[derive(Deserialize, Debug, Default)]
struct Effects {
    grass_color: Option<String>,
    foliage_color: Option<String>,
    dry_foliage_color: Option<String>,
    water_color: Option<String>,
    grass_color_modifier: Option<String>,
}

/// `"#3f76e4"` -> linear-agnostic 0xRRGGBB. Also accepts a bare decimal, which
/// is what pre-26 files and most datapacks still use.
fn parse_color(s: &str) -> Option<u32> {
    match s.strip_prefix('#') {
        Some(hex) => u32::from_str_radix(hex, 16).ok(),
        None => s.parse::<u32>().ok(),
    }
}

fn unpack(c: u32) -> [f32; 3] {
    [
        ((c >> 16) & 0xff) as f32 / 255.0,
        ((c >> 8) & 0xff) as f32 / 255.0,
        (c & 0xff) as f32 / 255.0,
    ]
}

/// A 256x256 colormap indexed by temperature and humidity.
pub struct Colormap {
    px: Vec<u8>,
}

impl Colormap {
    pub fn load(path: &Path) -> Result<Self> {
        let s = crate::sprite::load(path, "colormap", 0);
        // Colormaps are square 256x256, so the strip logic never triggers, but
        // reuse the same EXPAND-based decoder rather than a second PNG path.
        let sp = s.with_context(|| format!("decoding {}", path.display()))?;
        anyhow::ensure!(sp.size == 256, "{} is {}px, expected 256", path.display(), sp.size);
        Ok(Self { px: sp.rgba })
    }

    /// Mojang's lookup: humidity is scaled by temperature first, then both are
    /// inverted into pixel coordinates. The lower-right half of the image is
    /// unreachable by construction.
    pub fn sample(&self, temperature: f32, downfall: f32) -> u32 {
        let t = temperature.clamp(0.0, 1.0);
        let h = downfall.clamp(0.0, 1.0) * t;
        let x = ((1.0 - t) * 255.0) as usize;
        let y = ((1.0 - h) * 255.0) as usize;
        let i = (y.min(255) * 256 + x.min(255)) * 4;
        ((self.px[i] as u32) << 16) | ((self.px[i + 1] as u32) << 8) | self.px[i + 2] as u32
    }
}

#[derive(Debug, Clone, Copy)]
pub struct BiomeTint {
    pub grass: [f32; 3],
    pub foliage: [f32; 3],
    pub dry_foliage: [f32; 3],
    pub water: [f32; 3],
    pub sky: [f32; 3],
}

pub struct Biomes {
    pub names: Vec<String>,
    pub tints: Vec<BiomeTint>,
    index: HashMap<String, u16>,
}

const DEFAULT_WATER: u32 = 0x3f76e4;
const DEFAULT_SKY: u32 = 0x78a7ff;

impl Biomes {
    pub fn load(biome_dir: &Path, colormap_dir: &Path) -> Result<Self> {
        let grass_map = Colormap::load(&colormap_dir.join("grass.png"))?;
        let foliage_map = Colormap::load(&colormap_dir.join("foliage.png"))?;
        let dry_map = Colormap::load(&colormap_dir.join("dry_foliage.png")).ok();

        let mut files: Vec<_> = std::fs::read_dir(biome_dir)
            .with_context(|| format!("reading {}", biome_dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        // Stable ids across runs: the bake stores indices into this table.
        files.sort();

        let mut names = Vec::new();
        let mut tints = Vec::new();
        let mut index = HashMap::new();

        for p in files {
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
            let b: BiomeFile = serde_json::from_slice(&std::fs::read(&p)?)
                .with_context(|| format!("parsing {}", p.display()))?;

            let colormap_grass = grass_map.sample(b.temperature, b.downfall);
            let mut grass = b
                .effects
                .grass_color
                .as_deref()
                .and_then(parse_color)
                .unwrap_or(colormap_grass);
            // A modifier replaces the colormap result rather than tinting it.
            match b.effects.grass_color_modifier.as_deref() {
                Some("swamp") => grass = 0x6a7039,
                Some("dark_forest") => grass = ((grass & 0xfefefe) + 0x28340a) >> 1,
                _ => {}
            }
            let foliage = b
                .effects
                .foliage_color
                .as_deref()
                .and_then(parse_color)
                .unwrap_or_else(|| foliage_map.sample(b.temperature, b.downfall));
            let dry = b
                .effects
                .dry_foliage_color
                .as_deref()
                .and_then(parse_color)
                .unwrap_or_else(|| {
                    dry_map
                        .as_ref()
                        .map(|m| m.sample(b.temperature, b.downfall))
                        .unwrap_or(foliage)
                });
            let water = b
                .effects
                .water_color
                .as_deref()
                .and_then(parse_color)
                .unwrap_or(DEFAULT_WATER);
            let sky = b
                .attributes
                .get("minecraft:visual/sky_color")
                .and_then(|v| v.as_str())
                .and_then(parse_color)
                .unwrap_or(DEFAULT_SKY);

            index.insert(format!("minecraft:{stem}"), names.len() as u16);
            index.insert(stem.clone(), names.len() as u16);
            names.push(stem);
            tints.push(BiomeTint {
                grass: unpack(grass),
                foliage: unpack(foliage),
                dry_foliage: unpack(dry),
                water: unpack(water),
                sky: unpack(sky),
            });
        }

        anyhow::ensure!(!names.is_empty(), "no biome definitions under {}", biome_dir.display());
        Ok(Self { names, tints, index })
    }

    pub fn id(&self, name: &str) -> Option<u16> {
        self.index.get(name).copied()
    }

    /// Falls back to a mid-range plains-like tint so an unknown biome from a
    /// datapack is dull rather than magenta.
    pub fn tint(&self, id: u16) -> BiomeTint {
        self.tints.get(id as usize).copied().unwrap_or(BiomeTint {
            grass: unpack(0x91bd59),
            foliage: unpack(0x77ab2f),
            dry_foliage: unpack(0x7b5334),
            water: unpack(DEFAULT_WATER),
            sky: unpack(DEFAULT_SKY),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colours_parse_as_hex_strings_and_as_decimals() {
        assert_eq!(parse_color("#3f76e4"), Some(0x3f76e4));
        assert_eq!(parse_color("#000000"), Some(0));
        // Pre-26 files and datapacks still use decimal.
        assert_eq!(parse_color("4159204"), Some(4159204));
        assert_eq!(parse_color("not a colour"), None);
    }

    #[test]
    fn dark_forest_modifier_matches_the_vanilla_formula() {
        // ((c & 0xFEFEFE) + 0x28340A) >> 1 -- the low bit is masked off first so
        // the addition cannot carry between channels.
        let base = 0x91bd59u32;
        assert_eq!(((base & 0xfefefe) + 0x28340a) >> 1, 0x5c7831);
    }

    #[test]
    fn colormap_indexing_inverts_both_axes() {
        // A synthetic map whose red channel encodes x and green encodes y.
        let mut px = vec![0u8; 256 * 256 * 4];
        for y in 0..256 {
            for x in 0..256 {
                let i = (y * 256 + x) * 4;
                px[i] = x as u8;
                px[i + 1] = y as u8;
                px[i + 3] = 255;
            }
        }
        let m = Colormap { px };
        // Hot and wet is the top-left corner.
        let c = m.sample(1.0, 1.0);
        assert_eq!((c >> 16) & 0xff, 0);
        assert_eq!((c >> 8) & 0xff, 0);
        // Cold and dry is the bottom-right.
        let c = m.sample(0.0, 0.0);
        assert_eq!((c >> 16) & 0xff, 255);
        assert_eq!((c >> 8) & 0xff, 255);
        // Humidity is scaled by temperature, so dry-at-full-heat is bottom-left.
        let c = m.sample(1.0, 0.0);
        assert_eq!((c >> 16) & 0xff, 0);
        assert_eq!((c >> 8) & 0xff, 255);
    }
}
