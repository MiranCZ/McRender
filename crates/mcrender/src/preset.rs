//! Presets, camera bookmarks, and the provenance an exported PNG carries.
//!
//! You cannot art-direct thirty knobs without comparing two settings on
//! identical framing, which is what splits these two: a preset is the look and a
//! bookmark is the framing, and either can be swapped without disturbing the
//! other.
//!
//! Every export embeds the whole state that produced it. A screenshot whose
//! settings are lost is a screenshot that can never be re-rendered slightly
//! differently, and that is the single most expensive thing to lose here.

use crate::builtin;
use crate::knobs::{Preset, Settings};
use anyhow::{Context, Result};
use serde::{de::DeserializeOwned, Deserialize, Serialize};
use std::{
    borrow::Cow,
    collections::BTreeMap,
    path::{Path, PathBuf},
};

pub const LOOKS_DIR: &str = "assets/looks";
pub const CAMS_DIR: &str = "assets/cams";

/// Where the camera stands and where it points. Field of view stays in
/// [`Settings`]: it is part of the look, not of the location.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Bookmark {
    pub pos: [f32; 3],
    pub yaw_deg: f32,
    pub pitch_deg: f32,
}

impl Default for Bookmark {
    fn default() -> Self {
        Self { pos: [0.0; 3], yaw_deg: 0.0, pitch_deg: -11.5 }
    }
}

impl Bookmark {
    pub fn of(cam: &crate::camera::Camera) -> Self {
        Self {
            pos: cam.pos.to_array(),
            yaw_deg: cam.yaw.to_degrees(),
            pitch_deg: cam.pitch.to_degrees(),
        }
    }

    pub fn apply(&self, cam: &mut crate::camera::Camera) {
        cam.pos = glam::Vec3::from_array(self.pos);
        cam.yaw = self.yaw_deg.to_radians();
        cam.pitch = self.pitch_deg.to_radians();
    }
}

/// Which window of which save an image was rendered from.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct WorldRef {
    pub save: String,
    pub center: [i32; 2],
    pub extent: u32,
    pub y: [i32; 2],
    /// Blocks across the horizon heightfield, 0 when none was baked. How far the
    /// world actually went is part of what produced the image.
    pub horizon_extent: u32,
    /// Content hash of the region files the bake read, as hex. Worldgen is not
    /// reproducible from `(seed, version)`, so this is the only thing that
    /// actually identifies the world an image came from.
    pub region_hash: String,
}

/// A world that was generated for the image and never saved. Seed and window
/// regenerate it; nothing else does, since there are no region files to hash.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Generated {
    /// Generator and the revision of it, e.g. `pumpkin@8adc29fe`.
    pub generator: String,
    pub seed: i64,
    pub center: [i32; 2],
    pub extent: u32,
    pub y: [i32; 2],
    pub horizon_extent: u32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Provenance {
    pub tool: String,
    pub mc_version: String,
    pub resolution: [u32; 2],
    /// Samples accumulated into the image.
    pub samples: u32,
    pub camera: Bookmark,
    pub preset: Preset,
    pub world: Option<WorldRef>,
    pub generated: Option<Generated>,
}

/// PNG text-chunk keyword. Latin-1, 1-79 bytes, which "mcrender" satisfies.
pub const PNG_KEYWORD: &str = "mcrender";

impl Provenance {
    /// In ASCII, with anything else escaped. PNG text is Latin-1, and a world
    /// saved under a name with any other letter in it could not be exported.
    pub fn to_json(&self) -> String {
        let json = serde_json::to_string(self).unwrap_or_else(|e| format!("{{\"error\":\"{e}\"}}"));
        let mut out = String::with_capacity(json.len());
        for c in json.chars() {
            if c.is_ascii() {
                out.push(c);
            } else {
                for unit in c.encode_utf16(&mut [0; 2]) {
                    out.push_str(&format!("\\u{unit:04x}"));
                }
            }
        }
        out
    }

    /// Read back what [`crate::capture::shoot`] embedded.
    pub fn from_png(path: &Path) -> Result<Self> {
        let file = std::fs::File::open(path)
            .with_context(|| format!("opening {}", path.display()))?;
        let reader = png::Decoder::new(std::io::BufReader::new(file))
            .read_info()
            .with_context(|| format!("decoding {}", path.display()))?;
        let info = reader.info();

        // zTXt by default because the JSON compresses to about a third, but read
        // tEXt too: an image round-tripped through an editor may have been
        // rewritten uncompressed.
        for c in &info.compressed_latin1_text {
            if c.keyword == PNG_KEYWORD {
                return Ok(serde_json::from_str(&c.get_text()?)?);
            }
        }
        for c in &info.uncompressed_latin1_text {
            if c.keyword == PNG_KEYWORD {
                return Ok(serde_json::from_str(&c.text)?);
            }
        }
        anyhow::bail!("{} carries no {PNG_KEYWORD} chunk", path.display())
    }
}

pub fn save_json<T: Serialize>(dir: &str, name: &str, value: &T) -> Result<PathBuf> {
    let dir = Path::new(dir);
    std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    let path = dir.join(format!("{}.json", slug(name)));
    let text = serde_json::to_string_pretty(value)?;
    std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))?;
    Ok(path)
}

/// Where a look or a camera is read from.
#[derive(Clone, Debug, PartialEq)]
pub enum Source {
    File(PathBuf),
    BuiltIn(builtin::File),
}

impl Source {
    fn read(&self) -> Result<Cow<'static, str>> {
        match self {
            Self::File(path) => Ok(std::fs::read_to_string(path)
                .with_context(|| format!("reading {}", path.display()))?
                .into()),
            Self::BuiltIn((_, text)) => Ok((*text).into()),
        }
    }
}

impl std::fmt::Display for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Self::File(path) => write!(f, "{}", path.display()),
            Self::BuiltIn((name, _)) => write!(f, "built-in {name}"),
        }
    }
}

/// The looks or cameras that come with the program.
fn built_in(dir: &str) -> &'static [builtin::File] {
    match dir {
        LOOKS_DIR => builtin::LOOKS,
        CAMS_DIR => builtin::CAMS,
        _ => &[],
    }
}

/// Find the look or camera called `name`: a saved one before a built-in one, so
/// that saving over a name changes what it means.
pub fn find(dir: &str, name: &str) -> Result<Source> {
    let all = list_json(dir);
    if let Some((_, source)) = all.iter().find(|(n, _)| n == name) {
        return Ok(source.clone());
    }
    let names: Vec<_> = all.iter().map(|(n, _)| n.as_str()).collect();
    anyhow::bail!("there is no {name:?} in {dir}; there is {}", names.join(", "))
}

pub fn load_json<T: DeserializeOwned>(source: &Source) -> Result<T> {
    serde_json::from_str(&source.read()?).with_context(|| format!("parsing {source}"))
}

/// Every `*.json` in `dir` and every built-in one it does not replace, by stem,
/// sorted. A missing directory is empty, not an error: the tool is usable before
/// anything has been saved.
pub fn list_json(dir: &str) -> Vec<(String, Source)> {
    let mut all: BTreeMap<String, Source> = built_in(dir)
        .iter()
        .map(|&file| (file.0.trim_end_matches(".json").to_string(), Source::BuiltIn(file)))
        .collect();
    let saved = std::fs::read_dir(dir).into_iter().flatten().filter_map(|e| e.ok());
    for path in saved.map(|e| e.path()) {
        if path.extension().is_some_and(|e| e == "json") {
            if let Some(stem) = path.file_stem() {
                all.insert(stem.to_string_lossy().into_owned(), Source::File(path));
            }
        }
    }
    all.into_iter().collect()
}

/// Filesystem-safe name. Presets get typed into a text box, and a name with a
/// slash in it would silently write somewhere else.
fn slug(name: &str) -> String {
    let s: String = name
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let s = s.trim_matches('-').to_string();
    if s.is_empty() {
        "untitled".into()
    } else {
        s
    }
}

/// A preset file may carry a whole [`Preset`] or, from a hand-written file, just
/// the trace-side [`Settings`].
pub fn load_preset(source: &Source) -> Result<Preset> {
    let text = source.read()?;
    if let Ok(p) = serde_json::from_str::<Preset>(&text) {
        // A bare Settings object also parses as a Preset, because every field is
        // optional -- and would silently come back as all defaults. Only accept
        // it as a Preset if it actually names one of the two sections.
        if text.contains("\"settings\"") || text.contains("\"post\"") {
            return Ok(p);
        }
    }
    let settings: Settings =
        serde_json::from_str(&text).with_context(|| format!("parsing {source}"))?;
    Ok(Preset { settings, ..Preset::default() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_preset_name_cannot_escape_its_directory() {
        assert_eq!(slug("../../etc/passwd"), "etc-passwd");
        assert_eq!(slug("golden hour"), "golden-hour");
        assert_eq!(slug("  "), "untitled");
        assert_eq!(slug("keep_me-2"), "keep_me-2");
    }

    #[test]
    fn a_bare_settings_file_loads_as_a_preset_with_default_post() {
        let dir = std::env::temp_dir().join("mcrender-preset-test");
        std::fs::create_dir_all(&dir).unwrap();

        let bare = dir.join("bare.json");
        std::fs::write(&bare, r#"{"turbidity":7.5,"fov_deg":35.0}"#).unwrap();
        let p = load_preset(&Source::File(bare)).unwrap();
        assert_eq!(p.settings.turbidity, 7.5);
        assert_eq!(p.settings.fov_deg, 35.0);

        // The same numbers under a "settings" key must not be read as a bare
        // Settings object -- both parse, and only one is right.
        let full = dir.join("full.json");
        std::fs::write(&full, r#"{"settings":{"turbidity":7.5},"post":{"exposure_ev":-2.0}}"#)
            .unwrap();
        let p = load_preset(&Source::File(full)).unwrap();
        assert_eq!(p.settings.turbidity, 7.5);
        assert_eq!(p.post.exposure_ev, -2.0);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Tests run in the crate's own folder, where there is no `assets/`, so this
    /// is what a copy of the program sees anywhere else.
    #[test]
    fn looks_and_cameras_come_with_the_program() {
        assert!(!Path::new(LOOKS_DIR).exists());
        for (name, _) in list_json(LOOKS_DIR) {
            load_preset(&find(LOOKS_DIR, &name).unwrap()).unwrap();
        }
        for (name, _) in list_json(CAMS_DIR) {
            load_json::<Bookmark>(&find(CAMS_DIR, &name).unwrap()).unwrap();
        }
        let golden = load_preset(&find(LOOKS_DIR, "golden-hour").unwrap()).unwrap();
        assert_ne!(golden, Preset::default());
        let err = find(LOOKS_DIR, "golden").unwrap_err().to_string();
        assert!(err.contains("golden-hour"), "{err}");
    }

    #[test]
    fn provenance_survives_a_json_round_trip() {
        let p = Provenance {
            tool: "mcrender 0.1.0".into(),
            mc_version: mcassets::DEFAULT_VERSION.into(),
            resolution: [1920, 1080],
            samples: 256,
            camera: Bookmark { pos: [1.0, 2.0, 3.0], yaw_deg: 45.0, pitch_deg: -12.0 },
            preset: Preset::default(),
            world: Some(WorldRef {
                save: "worlds/alpha".into(),
                center: [264, -120],
                extent: 512,
                horizon_extent: 8192,
                y: [-64, 200],
                region_hash: "0123456789abcdef".into(),
            }),
            generated: None,
        };
        let back: Provenance = serde_json::from_str(&p.to_json()).unwrap();
        assert_eq!(back, p);
    }
}
