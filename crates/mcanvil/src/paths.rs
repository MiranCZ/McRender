//! Locating region directories inside a save.
//!
//! MC 26.1 moved the overworld's regions from `world/region` to
//! `world/dimensions/minecraft/overworld/region`. Both layouts are probed so a
//! save from either era works, newest first.

use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dimension {
    Overworld,
    Nether,
    End,
}

impl Dimension {
    pub(crate) fn modern(self) -> &'static str {
        match self {
            Dimension::Overworld => "dimensions/minecraft/overworld",
            Dimension::Nether => "dimensions/minecraft/the_nether",
            Dimension::End => "dimensions/minecraft/the_end",
        }
    }

    /// Pre-26.1 layout: the overworld sat at the save root, the others in DIM dirs.
    fn legacy(self) -> &'static str {
        match self {
            Dimension::Overworld => "",
            Dimension::Nether => "DIM-1",
            Dimension::End => "DIM1",
        }
    }
}

/// The `region/` directory for a dimension, or `None` if the save has no chunks
/// generated for it.
pub fn region_dir(save: &Path, dim: Dimension) -> Option<PathBuf> {
    let candidates = [
        save.join(dim.modern()).join("region"),
        if dim.legacy().is_empty() {
            save.join("region")
        } else {
            save.join(dim.legacy()).join("region")
        },
    ];
    candidates.into_iter().find(|p| p.is_dir())
}

/// The save inside a directory, whether that directory *is* the save or merely
/// contains one.
///
/// `mcrender pregen` runs a server, so its output holds `world/` beside the
/// server jar it downloaded; a save copied out of `~/.minecraft/saves` is the save
/// itself. Probing both is what lets one path argument mean either.
///
/// Idempotent: feeding a result back in returns it unchanged, so a caller that
/// already knows the inner path is not punished for saying so.
pub fn save_root(dir: &Path) -> PathBuf {
    let nested = dir.join("world");
    // Tested by `region_dir` rather than `is_dir`, so an empty leftover `world/`
    // cannot shadow a save that has regions of its own.
    if region_dir(&nested, Dimension::Overworld).is_some() {
        return nested;
    }
    dir.to_path_buf()
}

/// Region files in a directory, as `(x, z, path)` parsed from `r.X.Z.mca`.
pub fn region_files(dir: &Path) -> std::io::Result<Vec<(i32, i32, PathBuf)>> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let path = entry?.path();
        let Some(name) = path.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if let Some(coords) = parse_region_name(name) {
            out.push((coords.0, coords.1, path));
        }
    }
    out.sort_by_key(|(x, z, _)| (*z, *x));
    Ok(out)
}

fn parse_region_name(name: &str) -> Option<(i32, i32)> {
    let rest = name.strip_prefix("r.")?.strip_suffix(".mca")?;
    let (x, z) = rest.split_once('.')?;
    Some((x.parse().ok()?, z.parse().ok()?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_region_filenames_including_negatives() {
        assert_eq!(parse_region_name("r.0.0.mca"), Some((0, 0)));
        assert_eq!(parse_region_name("r.-1.3.mca"), Some((-1, 3)));
        assert_eq!(parse_region_name("r.12.-45.mca"), Some((12, -45)));
    }

    #[test]
    fn rejects_non_region_files() {
        // .mcc holds oversized chunks (scheme 127) and is not a region container.
        assert_eq!(parse_region_name("c.0.0.mcc"), None);
        assert_eq!(parse_region_name("r.0.mca"), None);
        assert_eq!(parse_region_name("level.dat"), None);
        assert_eq!(parse_region_name("r.a.b.mca"), None);
    }

    /// One path argument has to mean both a `pregen` server directory and a
    /// save folder, or importing a world means restructuring it first.
    #[test]
    fn a_save_is_found_whether_or_not_it_sits_under_a_server_dir() {
        let tmp = std::env::temp_dir().join(format!("mcanvil-root-{}", std::process::id()));
        let server = tmp.join("server");
        let inner = server.join("world/dimensions/minecraft/overworld/region");
        std::fs::create_dir_all(&inner).unwrap();

        assert_eq!(save_root(&server), server.join("world"));
        // Idempotent, which is what lets a caller pass either one.
        assert_eq!(save_root(&server.join("world")), server.join("world"));

        let bare = tmp.join("bare");
        std::fs::create_dir_all(bare.join("region")).unwrap();
        assert_eq!(save_root(&bare), bare);

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// A `world/` with no regions in it is not a save, and taking it would hide
    /// the real one a level up.
    #[test]
    fn an_empty_world_dir_does_not_shadow_a_save() {
        let tmp = std::env::temp_dir().join(format!("mcanvil-shadow-{}", std::process::id()));
        std::fs::create_dir_all(tmp.join("region")).unwrap();
        std::fs::create_dir_all(tmp.join("world")).unwrap();

        assert_eq!(save_root(&tmp), tmp);

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    #[test]
    fn prefers_modern_layout_over_legacy() {
        let tmp = std::env::temp_dir().join(format!("mcanvil-paths-{}", std::process::id()));
        let modern = tmp.join("dimensions/minecraft/overworld/region");
        let legacy = tmp.join("region");
        std::fs::create_dir_all(&modern).unwrap();
        std::fs::create_dir_all(&legacy).unwrap();

        assert_eq!(region_dir(&tmp, Dimension::Overworld), Some(modern));

        std::fs::remove_dir_all(tmp.join("dimensions")).unwrap();
        assert_eq!(region_dir(&tmp, Dimension::Overworld), Some(legacy));

        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
