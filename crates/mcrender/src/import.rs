//! Bringing a save the tool did not generate under the launcher's world list.
//!
//! Everything here is read-only against the user's copy: a folder is registered
//! where it lies rather than duplicated, because a large save takes minutes to
//! copy and the bake only ever reads. A zip is the one shape that has to land
//! somewhere, and it lands laid out exactly as `mcrender pregen` would leave it, so
//! nothing downstream can tell an imported world from a generated one.

use crate::job::Sink;
use anyhow::{Context, Result};
use mcanvil::paths::{region_dir, save_root, Dimension};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// Where the registry lives, inside the world directory it describes.
const REGISTRY: &str = "imported.json";

#[derive(Serialize, Deserialize, Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    pub name: String,
    pub path: PathBuf,
}

/// Saves the launcher knows about that do not live under its world directory.
#[derive(Serialize, Deserialize, Default, Debug)]
#[serde(default)]
pub struct Registry {
    pub worlds: Vec<Entry>,
}

impl Registry {
    /// A missing or unreadable registry is an empty one, not an error: the
    /// launcher has to come up whether or not anything has ever been imported.
    pub fn load(worlds_dir: &Path) -> Self {
        std::fs::read_to_string(worlds_dir.join(REGISTRY))
            .ok()
            .and_then(|t| serde_json::from_str(&t).ok())
            .unwrap_or_default()
    }

    pub fn save(&self, worlds_dir: &Path) -> Result<()> {
        std::fs::create_dir_all(worlds_dir)
            .with_context(|| format!("creating {}", worlds_dir.display()))?;
        let path = worlds_dir.join(REGISTRY);
        let text = serde_json::to_string_pretty(self)?;
        std::fs::write(&path, text).with_context(|| format!("writing {}", path.display()))
    }

    /// Remember a save. Re-importing the same path is a no-op rather than a
    /// duplicate row.
    pub fn add(&mut self, path: &Path) {
        let path = path.to_path_buf();
        if self.worlds.iter().any(|e| e.path == path) {
            return;
        }
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| path.display().to_string());
        self.worlds.push(Entry { name, path });
    }

    pub fn remove(&mut self, path: &Path) {
        self.worlds.retain(|e| e.path != path);
    }
}

/// Whether a directory holds something bakeable.
pub fn is_save(dir: &Path) -> bool {
    region_dir(&save_root(dir), Dimension::Overworld).is_some()
}

/// The directory inside an extracted tree that actually holds a save.
///
/// A world zip is `Foo.zip/level.dat` about as often as `Foo.zip/Foo/level.dat`,
/// and a zip made by selecting a folder in a file manager can nest deeper still,
/// so the root is searched for rather than assumed.
pub fn find_save(root: &Path, max_depth: usize) -> Option<PathBuf> {
    if is_save(root) {
        return Some(root.to_path_buf());
    }
    if max_depth == 0 {
        return None;
    }
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(root)
        .ok()?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    // Deterministic: two saves in one archive should not import differently on
    // different machines just because the directory order differs.
    dirs.sort();
    dirs.iter().find_map(|d| find_save(d, max_depth - 1))
}

/// Extract `archive` into `dest`.
///
/// A world zip is untrusted input like any other archive, so entries that would
/// escape `dest` are refused -- the same rule `mcassets::jar`
/// applies to Minecraft's own jar.
pub fn unzip(archive: &Path, dest: &Path, sink: Option<&Sink>) -> Result<()> {
    let file = std::fs::File::open(archive)
        .with_context(|| format!("opening {}", archive.display()))?;
    let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file))
        .with_context(|| format!("reading {}", archive.display()))?;

    let total = zip.len();
    std::fs::create_dir_all(dest).with_context(|| format!("creating {}", dest.display()))?;

    for i in 0..total {
        if sink.is_some_and(Sink::cancelled) {
            anyhow::bail!("import cancelled");
        }
        let mut entry = zip.by_index(i)?;
        // `enclosed_name` is None for anything absolute or containing `..`.
        let Some(rel) = entry.enclosed_name() else {
            anyhow::bail!("{} contains an entry that escapes the archive", archive.display());
        };
        let out = dest.join(rel);

        if entry.is_dir() {
            std::fs::create_dir_all(&out)
                .with_context(|| format!("creating {}", out.display()))?;
            continue;
        }
        if let Some(parent) = out.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("creating {}", parent.display()))?;
        }
        let mut w = std::fs::File::create(&out)
            .with_context(|| format!("writing {}", out.display()))?;
        std::io::copy(&mut entry, &mut w)
            .with_context(|| format!("extracting {}", out.display()))?;

        if let Some(s) = sink {
            s.at(format!("extracting {}/{total}", i + 1), Some((i + 1) as f32 / total as f32));
        }
    }
    Ok(())
}

/// Take in whatever was dropped or typed, and give back a directory to bake.
///
/// A folder is used where it lies. A zip has to be unpacked, and it goes under
/// `worlds_dir` in the layout a generated world already has.
pub fn accept(path: &Path, worlds_dir: &Path, sink: Option<&Sink>) -> Result<PathBuf> {
    if path.is_dir() {
        anyhow::ensure!(
            is_save(path),
            "{} has no overworld region directory -- pick the save folder itself, \
             or the server directory that contains `world/`",
            path.display()
        );
        return Ok(path.to_path_buf());
    }

    anyhow::ensure!(
        path.extension().is_some_and(|e| e.eq_ignore_ascii_case("zip")),
        "{} is neither a folder nor a .zip",
        path.display()
    );

    let stem = path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "imported".into());
    let dest = worlds_dir.join(slug(&stem));
    anyhow::ensure!(
        !dest.exists(),
        "{} already exists -- remove it or rename the archive",
        dest.display()
    );

    unzip(path, &dest, sink)?;
    // Depth 3 covers `Foo.zip/level.dat`, `Foo.zip/Foo/level.dat` and the extra
    // wrapper a file manager adds; deeper than that and it is not a world zip.
    find_save(&dest, 3).with_context(|| {
        format!("{} unpacked, but no save was found inside it", path.display())
    })?;
    Ok(dest)
}

/// Filesystem-safe directory name, the same rule preset names go through: an
/// archive called `../../etc` must not decide where the extraction lands.
pub fn slug(name: &str) -> String {
    let s: String = name
        .trim()
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '-' })
        .collect();
    let s = s.trim_matches('-').to_string();
    if s.is_empty() {
        "imported".into()
    } else {
        s
    }
}

/// Where Minecraft saves usually live on this machine.
///
/// Scanned rather than typed because the whole point is that a user should not
/// have to know the path to their own worlds.
pub fn common_save_dirs() -> Vec<PathBuf> {
    save_dirs(&|k| std::env::var_os(k).map(PathBuf::from))
}

fn save_dirs(var: &dyn Fn(&str) -> Option<PathBuf>) -> Vec<PathBuf> {
    let (mut out, mut launchers) = (Vec::new(), Vec::new());
    if let Some(home) = var("HOME") {
        out.push(home.join(".minecraft/saves"));
        out.push(home.join(".var/app/com.mojang.Minecraft/.minecraft/saves"));
        launchers.push(home.join(".local/share/PrismLauncher/instances"));
        launchers.push(home.join(".local/share/multimc/instances"));
        launchers.push(home.join(".local/share/ModrinthApp/profiles"));
        launchers.push(home.join(".var/app/com.modrinth.ModrinthApp/data/ModrinthApp/profiles"));
    }
    if let Some(data) = var("APPDATA") {
        out.push(data.join(".minecraft/saves"));
        launchers.push(data.join("PrismLauncher/instances"));
        launchers.push(data.join("ModrinthApp/profiles"));
    }
    // Launchers keep a game folder per instance, so the saves are one glob
    // deeper and there is no single path to name. Prism calls it `minecraft` or
    // `.minecraft` depending on how old the instance is; the Modrinth app has
    // no such folder and puts the saves straight in the profile.
    for launcher in launchers {
        let Ok(entries) = std::fs::read_dir(launcher) else { continue };
        let mut instances: Vec<PathBuf> = entries
            .filter_map(|e| e.ok().map(|e| e.path()))
            .flat_map(|p| [".minecraft/saves", "minecraft/saves", "saves"].map(|s| p.join(s)))
            .collect();
        instances.sort();
        out.extend(instances);
    }
    out.retain(|p| p.is_dir());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn tmp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("mcrender-import-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn write_zip(path: &Path, entries: &[(&str, &[u8])]) {
        let f = std::fs::File::create(path).unwrap();
        let mut z = zip::ZipWriter::new(f);
        let opts: zip::write::FileOptions<()> = zip::write::FileOptions::default();
        for (name, data) in entries {
            z.start_file(*name, opts).unwrap();
            z.write_all(data).unwrap();
        }
        z.finish().unwrap();
    }

    /// A world zip is `Foo.zip/level.dat` about as often as
    /// `Foo.zip/Foo/level.dat`, and a save is `dimensions/…` on 26.1+ but
    /// `region/` before it. All four combinations are things a user will drop.
    #[test]
    fn a_zip_unpacks_and_its_save_is_found_in_either_layout_at_either_depth() {
        let modern = "dimensions/minecraft/overworld/region/r.0.0.mca";
        for (tag, entries, inner) in [
            ("nested-modern", vec![format!("MyWorld/{modern}")], "MyWorld"),
            ("flat-modern", vec![modern.to_string()], ""),
            ("nested-legacy", vec!["MyWorld/region/r.0.0.mca".into()], "MyWorld"),
            ("flat-legacy", vec!["region/r.0.0.mca".into()], ""),
        ] {
            let dir = tmp(tag);
            let archive = dir.join("MyWorld.zip");
            let owned: Vec<(&str, &[u8])> =
                entries.iter().map(|e| (e.as_str(), &b"x"[..])).collect();
            write_zip(&archive, &owned);

            let dest = accept(&archive, &dir.join("worlds"), None).unwrap();
            assert_eq!(dest, dir.join("worlds/MyWorld"), "{tag}");
            let expected = if inner.is_empty() { dest.clone() } else { dest.join(inner) };
            assert_eq!(find_save(&dest, 3), Some(expected), "{tag}");

            std::fs::remove_dir_all(&dir).unwrap();
        }
    }

    /// The same name twice must not silently merge two worlds into one directory.
    #[test]
    fn importing_over_an_existing_directory_is_refused() {
        let dir = tmp("clash");
        let archive = dir.join("MyWorld.zip");
        write_zip(&archive, &[("region/r.0.0.mca", b"x")]);
        let worlds = dir.join("worlds");

        accept(&archive, &worlds, None).unwrap();
        let err = accept(&archive, &worlds, None).unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A zip is untrusted input: an entry that escapes the destination must be
    /// refused outright rather than written and cleaned up afterwards.
    #[test]
    fn a_zip_cannot_write_outside_its_destination() {
        let dir = tmp("escape");
        let archive = dir.join("evil.zip");
        write_zip(&archive, &[("../../escaped.txt", b"pwned")]);

        let err = unzip(&archive, &dir.join("out"), None).unwrap_err();
        assert!(err.to_string().contains("escapes"), "{err}");
        assert!(!dir.join("escaped.txt").exists());

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_folder_is_referenced_in_place_and_a_non_save_is_refused() {
        let dir = tmp("folder");
        let save = dir.join("Amplified");
        std::fs::create_dir_all(save.join("region")).unwrap();
        std::fs::write(save.join("region/r.0.0.mca"), [0u8; 8]).unwrap();

        assert_eq!(accept(&save, &dir.join("worlds"), None).unwrap(), save);
        // Nothing was copied: the point of referencing in place.
        assert!(!dir.join("worlds").exists());

        let plain = dir.join("documents");
        std::fs::create_dir_all(&plain).unwrap();
        let err = accept(&plain, &dir.join("worlds"), None).unwrap_err();
        assert!(err.to_string().contains("no overworld region directory"), "{err}");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn an_archive_name_cannot_choose_where_it_lands() {
        assert_eq!(slug("../../etc/passwd"), "etc-passwd");
        assert_eq!(slug("My World (1.20)"), "My-World--1-20");
        assert_eq!(slug("  "), "imported");
    }

    #[test]
    fn the_registry_round_trips_and_does_not_duplicate() {
        let dir = tmp("registry");
        let mut r = Registry::default();
        r.add(Path::new("/saves/Alpha"));
        r.add(Path::new("/saves/Alpha"));
        r.add(Path::new("/saves/Beta"));
        assert_eq!(r.worlds.len(), 2);
        assert_eq!(r.worlds[0].name, "Alpha");

        r.save(&dir).unwrap();
        let back = Registry::load(&dir);
        assert_eq!(back.worlds, r.worlds);

        let mut back = back;
        back.remove(Path::new("/saves/Alpha"));
        assert_eq!(back.worlds.len(), 1);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Windows sets `APPDATA` and not `HOME`.
    #[test]
    fn saves_are_found_where_windows_keeps_them() {
        let dir = tmp("appdata");
        let official = dir.join(".minecraft/saves");
        let old = dir.join("PrismLauncher/instances/A/.minecraft/saves");
        let new = dir.join("PrismLauncher/instances/B/minecraft/saves");
        let modrinth = dir.join("ModrinthApp/profiles/C/saves");
        for d in [&official, &old, &new, &modrinth] {
            std::fs::create_dir_all(d).unwrap();
        }
        let found = save_dirs(&|k| (k == "APPDATA").then(|| dir.clone()));
        assert_eq!(found, [official, old, new, modrinth]);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_missing_registry_is_empty_rather_than_fatal() {
        assert!(Registry::load(Path::new("/nonexistent-mcrender")).worlds.is_empty());
    }
}
