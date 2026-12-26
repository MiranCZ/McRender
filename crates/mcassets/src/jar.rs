//! Find the user's own Minecraft client jar and unpack what the renderer needs.
//!
//! The jar is never downloaded. It is the one the player's launcher installed,
//! read where it lies, so the textures come from a copy of the game that is
//! already on this machine and nothing here has to hand one out.

use anyhow::{bail, Context, Result};
use serde::Deserialize;
use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
};

/// Written into the unpacked tree last, so its presence means all of it is there.
/// Renamed whenever [`wanted`] grows, so that an older tree is filled in.
const STAMP: &str = ".extracted-2";

/// Names a client jar when the launcher keeps it somewhere unusual.
pub const JAR_ENV: &str = "MCRENDER_CLIENT_JAR";

/// Where launchers keep the client jar for `version`, on any platform.
fn candidates(version: &str, var: &dyn Fn(&str) -> Option<PathBuf>) -> Vec<PathBuf> {
    let (mut official, mut prism, mut modrinth) = (Vec::new(), Vec::new(), Vec::new());
    if let Some(home) = var("HOME") {
        official.extend([
            home.join(".minecraft"),
            home.join(".var/app/com.mojang.Minecraft/.minecraft"),
            home.join("Library/Application Support/minecraft"),
        ]);
        prism.extend([
            home.join(".local/share/PrismLauncher"),
            home.join(".var/app/org.prismlauncher.PrismLauncher/data/PrismLauncher"),
            home.join(".local/share/multimc"),
            home.join("Library/Application Support/PrismLauncher"),
        ]);
        modrinth.extend([
            home.join(".local/share/ModrinthApp"),
            home.join(".var/app/com.modrinth.ModrinthApp/data/ModrinthApp"),
            home.join("Library/Application Support/ModrinthApp"),
        ]);
    }
    if let Some(data) = var("APPDATA") {
        official.push(data.join(".minecraft"));
        prism.push(data.join("PrismLauncher"));
        modrinth.push(data.join("ModrinthApp"));
    }
    let official = official.into_iter().map(|d| d.join(format!("versions/{version}/{version}.jar")));
    let prism = prism.into_iter().map(|d| {
        d.join(format!("libraries/com/mojang/minecraft/{version}/minecraft-{version}-client.jar"))
    });
    let modrinth = modrinth.into_iter().flat_map(|d| modrinth_jars(&d, version));
    official.chain(prism).chain(modrinth).collect()
}

/// The Modrinth app keeps one jar per game version and mod loader, as in
/// `26.4.1/26.4.1.jar` and `26.4.1-0.20.1/26.4.1-0.20.1.jar`. Both are the
/// unmodified client; the loader's own files are elsewhere.
fn modrinth_jars(app: &Path, version: &str) -> Vec<PathBuf> {
    let mut names: Vec<String> = fs::read_dir(app.join("meta/versions"))
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok()?.file_name().into_string().ok())
        .filter(|n| n.strip_prefix(version).is_some_and(|rest| rest.is_empty() || rest.starts_with('-')))
        .collect();
    names.sort();
    names.iter().map(|n| app.join("meta/versions").join(n).join(format!("{n}.jar"))).collect()
}

#[derive(Deserialize)]
struct VersionJson {
    id: String,
}

/// Check that `jar` is the client for `version`, going by what it says inside
/// rather than by its name.
pub fn check(jar: &Path, version: &str) -> Result<()> {
    let file = fs::File::open(jar).with_context(|| format!("opening {}", jar.display()))?;
    let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file))
        .with_context(|| format!("{} is not a readable jar", jar.display()))?;
    // The server jar carries a version.json too, but no textures.
    let is_client = zip.index_for_name("assets/minecraft/textures/block/stone.png").is_some();
    let found = zip
        .by_name("version.json")
        .ok()
        .and_then(|f| serde_json::from_reader::<_, VersionJson>(f).ok());
    match found {
        Some(v) if is_client && v.id == version => Ok(()),
        Some(v) if is_client => {
            bail!("{} is Minecraft {}, but {version} is needed", jar.display(), v.id)
        }
        _ => bail!("{} is not a Minecraft client jar", jar.display()),
    }
}

/// The client jar to read: the one named by the caller, else by [`JAR_ENV`],
/// else the first launcher that has this version installed.
fn find(version: &str, named: Option<&Path>) -> Result<PathBuf> {
    let env = std::env::var_os(JAR_ENV).map(PathBuf::from);
    if let Some(jar) = named.map(Path::to_path_buf).or(env) {
        check(&jar, version)?;
        return Ok(jar);
    }
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
    if let Some(jar) = candidates(version, &var).into_iter().find(|p| check(p, version).is_ok()) {
        return Ok(jar);
    }
    bail!(
        "Minecraft {version} was not found on this computer.\n\
         McRender reads its textures from your own copy of Minecraft: Java Edition. \
         Install {version} in the Minecraft launcher and start it once, or name its jar with \
         --client-jar or {JAR_ENV}, or drop the jar on the McRender window."
    )
}

/// Whether [`crate::Assets::load`] would find something to load.
pub fn available(cache: &Path, version: &str) -> bool {
    cache.join(version).join(STAMP).exists() || find(version, None).is_ok()
}

/// The unpacked asset tree for `version` under `cache`, unpacking it from the
/// client jar the first time. After that no run needs the jar.
pub fn ensure_extracted(cache: &Path, version: &str, named: Option<&Path>) -> Result<Extracted> {
    let root = cache.join(version);
    if root.join(STAMP).exists() {
        return Ok(Extracted { root });
    }
    let jar = find(version, named)?;
    eprintln!(":: reading {}", jar.display());
    extract(&jar, &root)
}

/// Everything the renderer needs out of the jar, keyed by jar-relative path.
pub struct Extracted {
    pub root: PathBuf,
}

/// Which jar entries matter. Everything else -- 1704 advancements, 1586 recipes,
/// the whole `net/minecraft` class tree -- is left in the archive.
fn wanted(name: &str) -> bool {
    const DIRS: [&str; 17] = [
        "assets/minecraft/blockstates/",
        "assets/minecraft/models/block/",
        "assets/minecraft/textures/block/",
        "assets/minecraft/textures/colormap/",
        "assets/minecraft/textures/entity/banner/b",
        "assets/minecraft/textures/entity/chest/",
        "assets/minecraft/textures/entity/conduit/",
        "assets/minecraft/textures/entity/copper_golem/",
        "assets/minecraft/textures/entity/creeper/",
        "assets/minecraft/textures/entity/decorated_pot/",
        "assets/minecraft/textures/entity/enderdragon/",
        "assets/minecraft/textures/entity/piglin/",
        "assets/minecraft/textures/entity/player/wide/",
        "assets/minecraft/textures/entity/shulker/",
        "assets/minecraft/textures/entity/skeleton/",
        "assets/minecraft/textures/entity/zombie/",
        "data/minecraft/worldgen/biome/",
    ];
    DIRS.iter().any(|d| name.starts_with(d)) && !name.ends_with('/')
}

/// Unpack the wanted entries into `root`.
///
/// Only the client jar is read. The vanilla datapack -- including every
/// `worldgen/biome` definition -- is bundled inside it, so the server jar is not
/// needed for assets. That also sidesteps the server bundler: since 21w39a the
/// published server.jar is a loader with the real jar nested under
/// `META-INF/versions/`, and reading it as a flat archive finds nothing.
fn extract(jar: &Path, root: &Path) -> Result<Extracted> {
    let file = fs::File::open(jar).with_context(|| format!("opening {}", jar.display()))?;
    let mut zip = zip::ZipArchive::new(std::io::BufReader::new(file))?;
    let mut count = 0usize;

    for i in 0..zip.len() {
        let mut entry = zip.by_index(i)?;
        // `enclosed_name` rejects `..` and absolute paths, which is the zip-slip
        // guard; a jar is untrusted input like any other archive.
        let Some(rel) = entry.enclosed_name() else { continue };
        let Some(name) = rel.to_str() else { continue };
        if !wanted(name) {
            continue;
        }
        let out = root.join(name);
        if let Some(p) = out.parent() {
            fs::create_dir_all(p)?;
        }
        let mut buf = Vec::with_capacity(entry.size() as usize);
        entry.read_to_end(&mut buf)?;
        fs::write(&out, &buf)?;
        count += 1;
    }

    fs::write(root.join(STAMP), format!("{count}\n"))?;
    eprintln!(":: extracted {count} entries to {}", root.display());
    Ok(Extracted { root: root.to_path_buf() })
}

impl Extracted {
    pub fn dir(&self, sub: &str) -> PathBuf {
        self.root.join(sub)
    }

    /// Read a JSON file, returning `None` when it is absent.
    pub fn json<T: serde::de::DeserializeOwned>(&self, rel: &str) -> Result<Option<T>> {
        let p = self.root.join(rel);
        if !p.exists() {
            return Ok(None);
        }
        let b = fs::read(&p).with_context(|| format!("reading {}", p.display()))?;
        let v = serde_json::from_slice(&b).with_context(|| format!("parsing {}", p.display()))?;
        Ok(Some(v))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jar(tag: &str, entries: &[(&str, &str)]) -> PathBuf {
        use std::io::Write;
        let p = std::env::temp_dir().join(format!("mcassets-{tag}-{}.jar", std::process::id()));
        let mut z = zip::ZipWriter::new(fs::File::create(&p).unwrap());
        for (name, data) in entries {
            z.start_file(*name, zip::write::FileOptions::<()>::default()).unwrap();
            z.write_all(data.as_bytes()).unwrap();
        }
        z.finish().unwrap();
        p
    }

    /// A renamed jar, the server's, or another version's all look plausible from
    /// outside, and each would otherwise surface as thousands of missing blocks.
    #[test]
    fn only_the_client_jar_of_the_right_version_is_accepted() {
        let stone = ("assets/minecraft/textures/block/stone.png", "");
        let good = jar("good", &[("version.json", r#"{"id":"26.2"}"#), stone]);
        let old = jar("old", &[("version.json", r#"{"id":"1.21"}"#), stone]);
        let server = jar("server", &[("version.json", r#"{"id":"26.2"}"#)]);
        let junk = std::env::temp_dir().join(format!("mcassets-junk-{}.jar", std::process::id()));
        fs::write(&junk, b"not a zip").unwrap();

        assert!(check(&good, "26.2").is_ok());
        let msg = |p: &Path| format!("{:#}", check(p, "26.2").unwrap_err());
        assert!(msg(&old).contains("is Minecraft 1.21, but 26.2 is needed"), "{}", msg(&old));
        assert!(msg(&server).contains("not a Minecraft client jar"), "{}", msg(&server));
        assert!(msg(&junk).contains("not a readable jar"), "{}", msg(&junk));
        for p in [good, old, server, junk] {
            let _ = fs::remove_file(p);
        }
    }

    #[test]
    fn the_modrinth_app_is_searched_with_and_without_a_mod_loader() {
        let dir = std::env::temp_dir().join(format!("mcassets-modrinth-{}", std::process::id()));
        let versions = dir.join("ModrinthApp/meta/versions");
        for n in ["26.4", "26.4.1-0.20.1", "26.4.1", "26.4.10", "1.21"] {
            fs::create_dir_all(versions.join(n)).unwrap();
        }
        let found = candidates("26.4.1", &|k| (k == "APPDATA").then(|| dir.clone()));
        let ours: Vec<_> = found.iter().filter(|p| p.starts_with(&versions)).collect();
        assert_eq!(
            ours,
            [
                &versions.join("26.4.1/26.4.1.jar"),
                &versions.join("26.4.1-0.20.1/26.4.1-0.20.1.jar"),
            ]
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn only_render_relevant_entries_are_extracted() {
        assert!(wanted("assets/minecraft/textures/block/stone.png"));
        assert!(wanted("assets/minecraft/blockstates/oak_stairs.json"));
        assert!(wanted("data/minecraft/worldgen/biome/plains.json"));
        // Directory entries carry no bytes and would create stray empty files.
        assert!(!wanted("assets/minecraft/textures/block/"));
        assert!(!wanted("net/minecraft/world/level/block/Blocks.class"));
        assert!(!wanted("data/minecraft/recipe/acacia_boat.json"));
        assert!(!wanted("assets/minecraft/models/item/apple.json"));
    }
}
