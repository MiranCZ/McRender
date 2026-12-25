//! Generating a world with the real Minecraft server.
//!
//! Finds a Java, downloads the server with Fabric and four mods, asks about the
//! EULA, then runs it headless and drives Chunky over its console. This used to
//! be a bash script. It is one implementation in Rust because the launcher needs
//! it on Windows, where there is no bash, no `jq` and no FIFO to hold the
//! server's stdin open with -- and a second copy in PowerShell would drift.
//!
//! `curl` still does the downloading. It ships with Windows 10 and later as well
//! as with every Linux, and using it keeps a TLS stack out of the build.
//!
//! Downloads are idempotent; rerunning reuses whatever is already present.

use crate::pregen::{parse_finished, parse_running, Log};
use anyhow::{bail, ensure, Context, Result};
use serde_json::Value;
use sha1::{Digest, Sha1};
use std::{
    io::{BufRead, IsTerminal, Write},
    path::{Path, PathBuf},
    process::{Child, ChildStdin, Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::{Duration, Instant},
};

const MC_VERSION: &str = "26.2";
const FABRIC_INSTALLER: &str = "1.1.2";

/// MC 26.2 declares javaVersion.majorVersion 25. Java 21 launches and then dies
/// on a class-file version error deep inside worldgen -- not an obvious failure
/// mode, so it is checked up front.
const JAVA_MAJOR: u32 = 25;

/// Chunky drives the pregen; C2ME and Lithium are throughput only. Resolved from
/// Modrinth by slug so a version bump needs no hardcoded file id.
const MODS: [&str; 4] = ["fabric-api", "chunky", "c2me-fabric", "lithium"];

/// What the launcher writes to a running generation's stdin to end it early.
pub const STOP: &str = "stop";

/// What to exit with when nobody was there to be asked about the EULA.
const EXIT_UNASKED: i32 = 2;

pub struct Options {
    pub seed: String,
    pub radius: u32,
    /// Without one, Chunky centres on the world border.
    pub center: Option<[i32; 2]>,
    pub shape: String,
    pub pattern: String,
    /// The caller asserts that the user has been asked and said yes.
    pub accept_eula: bool,
    /// Server heap, as `-Xmx` takes it.
    pub xmx: String,
    pub outdir: PathBuf,
}

/// Where a world goes when no directory was named.
///
/// A seed may be any text, and some of what can be typed cannot be in a file
/// name. Numeric seeds, which is nearly all of them, come through unchanged.
pub fn default_outdir(seed: &str) -> PathBuf {
    let safe: String = seed
        .chars()
        .map(|c| if c.is_control() || r#"<>:"/\|?*"#.contains(c) { '-' } else { c })
        .collect();
    Path::new("worlds").join(format!("w{}", safe.trim_end_matches(['.', ' '])))
}

pub fn run(o: &Options) -> Result<()> {
    let java = find_java()?;
    println!(":: java {}", java.display());

    // Absolute, because the server is started inside it.
    let dir = std::path::absolute(&o.outdir)?;
    std::fs::create_dir_all(&dir).with_context(|| format!("creating {}", dir.display()))?;

    // Before anything of Mojang's is fetched, not after.
    settle_eula(&dir, o.accept_eula)?;

    let cancel = Arc::new(AtomicBool::new(false));
    if !std::io::stdin().is_terminal() {
        listen_for_stop(Arc::clone(&cancel));
    }

    install(&dir, &cancel)?;
    std::fs::write(dir.join("server.properties"), properties(&o.seed))
        .context("writing server.properties")?;

    let mut cmd = Command::new(java);
    cmd.arg(format!("-Xmx{}", o.xmx))
        // Chunky formats its progress in the system's locale, and a decimal
        // comma in there is indistinguishable from the end of a field.
        .args(["-Duser.language=en", "-Duser.country=US"])
        .args(["-jar", "fabric-server-launch.jar", "--nogui"]);
    supervise(cmd, &dir, o, &cancel)?;
    println!(":: world at {}", dir.join("world").display());
    Ok(())
}

/// Watch stdin for [`STOP`].
///
/// Only the word counts. End of input does not: it is what `</dev/null` looks
/// like, and what is left when the launcher that started this has been closed,
/// and neither is a reason to abandon an hour of generation.
fn listen_for_stop(cancel: Arc<AtomicBool>) {
    std::thread::spawn(move || {
        for line in std::io::stdin().lock().lines().map_while(|l| l.ok()) {
            if line.trim() == STOP {
                cancel.store(true, Ordering::Relaxed);
            }
        }
    });
}

// --- java --------------------------------------------------------------------

/// The first Java new enough to run the server.
fn find_java() -> Result<PathBuf> {
    let var = |k: &str| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from);
    java_candidates(cfg!(windows), &var, &subdirs)
        .into_iter()
        .find(|java| java_major(java).is_some_and(|v| v >= JAVA_MAJOR))
        .with_context(|| {
            format!(
                "Minecraft {MC_VERSION} needs Java {JAVA_MAJOR} or newer, and none was found. \
                 Install one, for example from https://adoptium.net, or set JAVA_HOME to it"
            )
        })
}

fn subdirs(dir: &Path) -> Vec<PathBuf> {
    let mut out: Vec<PathBuf> = std::fs::read_dir(dir)
        .into_iter()
        .flatten()
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    out.sort();
    out
}

/// Every place worth trying, best first.
///
/// Installers on Windows do not reliably touch `PATH`, so the vendors' usual
/// folders are searched. The runtimes at the end are the ones Minecraft
/// launchers download for the game itself: anyone who has played this version
/// already has a Java that runs its server.
fn java_candidates(
    windows: bool,
    var: &dyn Fn(&str) -> Option<PathBuf>,
    subdirs: &dyn Fn(&Path) -> Vec<PathBuf>,
) -> Vec<PathBuf> {
    let exe = Path::new("bin").join(if windows { "java.exe" } else { "java" });
    let mut out = Vec::new();
    // Launchers nest theirs as `<runtime>/<platform>/<runtime>/bin`, except
    // Prism, which has just the one level.
    let (mut nested, mut flat) = (Vec::new(), Vec::new());

    let home_var = var("JAVA_HOME").map(|d| d.join(&exe));
    if windows {
        out.extend(home_var);
        out.push("java".into());
        // Installed for everyone, or for this user only.
        let per_user = var("LOCALAPPDATA").map(|d| d.join("Programs"));
        for root in var("ProgramFiles").into_iter().chain(per_user) {
            for vendor in
                ["Eclipse Adoptium", "Java", "Microsoft", "Zulu", "Amazon Corretto", "BellSoft"]
            {
                out.extend(subdirs(&root.join(vendor)).iter().map(|d| d.join(&exe)));
            }
        }
        if let Some(d) = var("APPDATA") {
            nested.push(d.join(".minecraft/runtime"));
            flat.push(d.join("PrismLauncher/java"));
        }
        if let Some(d) = var("LOCALAPPDATA") {
            // The launcher from the Microsoft Store, which is the one most have.
            nested.push(d.join(
                "Packages/Microsoft.4297127D64EC6_8wekyb3d8bbwe/LocalCache/Local/runtime",
            ));
        }
        if let Some(d) = var("ProgramFiles(x86)") {
            nested.push(d.join("Minecraft Launcher/runtime"));
        }
    } else {
        for d in ["java-25-openjdk", "java-26-openjdk", "default"] {
            out.push(Path::new("/usr/lib/jvm").join(d).join(&exe));
        }
        out.push("java".into());
        out.extend(home_var);
        if let Some(home) = var("HOME") {
            nested.push(home.join(".minecraft/runtime"));
            flat.push(home.join(".local/share/PrismLauncher/java"));
        }
    }

    for runtime in nested.iter().flat_map(|d| subdirs(d)) {
        let Some(name) = runtime.file_name() else { continue };
        out.extend(subdirs(&runtime).iter().map(|platform| platform.join(name).join(&exe)));
    }
    out.extend(flat.iter().flat_map(|d| subdirs(d)).map(|d| d.join(&exe)));
    out
}

/// The major version of a `java`, or `None` if there is no working one there.
fn java_major(java: &Path) -> Option<u32> {
    let out = Command::new(java).arg("-version").stdin(Stdio::null()).output().ok()?;
    // It goes to stderr, by long tradition, but not by any promise.
    parse_java_version(&String::from_utf8_lossy(&out.stderr))
        .or_else(|| parse_java_version(&String::from_utf8_lossy(&out.stdout)))
}

/// `openjdk version "25.0.1" 2025-10-21`. Java 8 calls itself `1.8`, which reads
/// as 1 and is refused just the same.
fn parse_java_version(text: &str) -> Option<u32> {
    let rest = text.split_once("version \"")?.1;
    let digits = rest.split(|c: char| !c.is_ascii_digit()).next()?;
    digits.parse().ok()
}

// --- downloads ---------------------------------------------------------------

/// Fetch whatever is missing. Never vendored: Mojang's files come from Mojang's
/// own CDN onto this machine only.
fn install(dir: &Path, cancel: &AtomicBool) -> Result<()> {
    let going = || {
        ensure!(!cancel.load(Ordering::Relaxed), "stopped before the server was started");
        Ok(())
    };

    let version_json = dir.join("version.json");
    if !version_json.is_file() {
        going()?;
        println!(":: resolving Minecraft {MC_VERSION}");
        let manifest =
            fetch_json("https://piston-meta.mojang.com/mc/game/version_manifest_v2.json")?;
        let url = manifest["versions"]
            .as_array()
            .and_then(|vs| vs.iter().find(|v| v["id"] == MC_VERSION))
            .and_then(|v| v["url"].as_str())
            .with_context(|| format!("version {MC_VERSION} is not in Mojang's manifest"))?;
        fetch(url, &version_json, None)?;
    }

    let server = dir.join("server.jar");
    if !server.is_file() {
        going()?;
        let text = std::fs::read(&version_json).context("reading version.json")?;
        let meta: Value = serde_json::from_slice(&text).context("parsing version.json")?;
        let jar = &meta["downloads"]["server"];
        let (Some(url), Some(sha1)) = (jar["url"].as_str(), jar["sha1"].as_str()) else {
            bail!("version.json names no server download");
        };
        println!(":: downloading server jar");
        fetch(url, &server, Some(sha1))?;
        println!(":: server jar verified");
    }

    // Fabric's meta API serves a prebuilt server launcher, which avoids running
    // the installer JVM and its unattended-install.properties requirement.
    let fabric = dir.join("fabric-server-launch.jar");
    if !fabric.is_file() {
        going()?;
        let base = format!("https://meta.fabricmc.net/v2/versions/loader/{MC_VERSION}");
        let loaders = fetch_json(&base)?;
        let loader = loaders[0]["loader"]["version"]
            .as_str()
            .with_context(|| format!("Fabric has no loader for {MC_VERSION} yet"))?;
        println!(":: installing Fabric loader {loader}");
        fetch(&format!("{base}/{loader}/{FABRIC_INSTALLER}/server/jar"), &fabric, None)?;
    }

    // The launcher expects the vanilla jar under this exact path.
    let vanilla = dir.join(".fabric/server/versions").join(MC_VERSION).join("server.jar");
    if !vanilla.is_file() {
        std::fs::create_dir_all(vanilla.parent().expect("joined just above"))?;
        std::fs::copy(&server, &vanilla).context("copying the server jar for Fabric")?;
    }

    let mods = dir.join("mods");
    std::fs::create_dir_all(&mods)?;
    for slug in MODS {
        let jar = mods.join(format!("{slug}.jar"));
        if jar.is_file() {
            continue;
        }
        going()?;
        println!(":: fetching {slug}");
        let versions = fetch_json(&format!(
            "https://api.modrinth.com/v2/project/{slug}/version\
             ?game_versions=%5B%22{MC_VERSION}%22%5D&loaders=%5B%22fabric%22%5D"
        ))?;
        let url = versions[0]["files"]
            .as_array()
            .and_then(|fs| fs.iter().find(|f| f["primary"] == true))
            .and_then(|f| f["url"].as_str())
            .with_context(|| format!("no {slug} build for {MC_VERSION} -- check Modrinth"))?;
        fetch(url, &jar, None)?;
    }
    going()
}

fn curl(url: &str, extra: &[&std::ffi::OsStr]) -> Result<Vec<u8>> {
    let out = Command::new("curl")
        .args(["-fsSL", "--retry", "2"])
        .args(extra)
        .arg(url)
        .stdin(Stdio::null())
        .output()
        .context("running curl, which does the downloading (Windows 10 and later include it)")?;
    ensure!(
        out.status.success(),
        "downloading {url} failed: {}",
        String::from_utf8_lossy(&out.stderr).trim()
    );
    Ok(out.stdout)
}

fn fetch_json(url: &str) -> Result<Value> {
    serde_json::from_slice(&curl(url, &[])?).with_context(|| format!("parsing {url}"))
}

/// Download to `dest`, which only appears once it is complete and has the right
/// checksum: its presence is what a rerun takes to mean the download is done.
fn fetch(url: &str, dest: &Path, sha1: Option<&str>) -> Result<()> {
    let part = dest.with_extension("part");
    curl(url, &["-o".as_ref(), part.as_os_str()])?;
    if let Some(want) = sha1 {
        let bytes = std::fs::read(&part).with_context(|| format!("reading {}", part.display()))?;
        let got = format!("{:x}", Sha1::digest(&bytes));
        if got != want {
            let _ = std::fs::remove_file(&part);
            bail!("{url}: sha1 mismatch (want {want}, got {got})");
        }
    }
    std::fs::rename(&part, dest).with_context(|| format!("creating {}", dest.display()))
}

// --- eula --------------------------------------------------------------------

/// Make sure Minecraft's EULA has been accepted, or stop here.
///
/// Accepting it is the user's act, not the tool's. A tty prompt and
/// `--accept-eula` are two ways of establishing the same thing: that a human was
/// asked. The flag asserts it -- a caller that passes it without asking is lying
/// to the user, not to us.
fn settle_eula(dir: &Path, accepted_by_caller: bool) -> Result<()> {
    let file = dir.join("eula.txt");
    if std::fs::read_to_string(&file).is_ok_and(|t| eula_accepted(&t)) {
        return Ok(());
    }
    println!("\nMinecraft's EULA must be accepted to run a server:");
    println!("  https://aka.ms/MinecraftEULA");
    if accepted_by_caller {
        println!(":: accepted by the caller (--accept-eula)");
    } else if !std::io::stdin().is_terminal() {
        eprintln!("error: not a terminal -- rerun interactively, or pass --accept-eula");
        eprintln!("       once the user has accepted.");
        std::process::exit(EXIT_UNASKED);
    } else {
        print!("Accept? [y/N] ");
        std::io::stdout().flush()?;
        let mut answer = String::new();
        std::io::stdin().read_line(&mut answer)?;
        ensure!(answer.trim().eq_ignore_ascii_case("y"), "declined; not writing eula.txt");
    }
    std::fs::write(&file, "eula=true\n").with_context(|| format!("writing {}", file.display()))
}

/// A server that was started without asking leaves `eula=false` behind, so the
/// file being there is not an answer.
fn eula_accepted(text: &str) -> bool {
    text.lines().any(|l| l.trim().eq_ignore_ascii_case("eula=true"))
}

// --- server ------------------------------------------------------------------

fn properties(seed: &str) -> String {
    format!(
        "level-seed={seed}\n\
         level-name=world\n\
         view-distance=2\n\
         simulation-distance=2\n\
         spawn-monsters=false\n\
         spawn-animals=false\n\
         spawn-npcs=false\n\
         generate-structures=true\n\
         online-mode=false\n\
         max-players=0\n\
         sync-chunk-writes=false\n\
         region-file-compression=lz4\n"
    )
}

/// The Chunky commands for one run.
fn commands(o: &Options) -> String {
    // `worldborder default` sets centre *and* radius; an explicit centre replaces
    // it, and the radius is set afterwards either way so it always wins.
    let center = match o.center {
        Some([x, z]) => format!("center {x} {z}"),
        None => "worldborder default".into(),
    };
    format!(
        "chunky {center}\nchunky shape {}\nchunky pattern {}\nchunky radius {}\nchunky start\n",
        o.shape, o.pattern, o.radius
    )
}

/// The server process. However it goes out of scope, it is asked to stop first:
/// killing it mid-write can leave a torn region file, which is exactly why
/// `sync-chunk-writes` being off is safe only with a clean shutdown.
struct Server {
    child: Child,
    /// Held for the server's lifetime; it is the only way to talk to it.
    stdin: ChildStdin,
}

impl Server {
    fn send(&mut self, text: &str) {
        // A server that has died shows up in `running`, with its log.
        let _ = self.stdin.write_all(text.as_bytes()).and_then(|()| self.stdin.flush());
    }

    fn running(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }
}

impl Drop for Server {
    fn drop(&mut self) {
        self.send("stop\n");
        for _ in 0..600 {
            if !self.running() {
                return;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// How long the server gets to come up, and how long Chunky gets to finish.
const STARTUP: Duration = Duration::from_secs(300);
const GENERATION: Duration = Duration::from_secs(7200);

/// Run the server in `dir` and see one Chunky task through.
///
/// `cmd` is everything but where it runs and what it is connected to, so a test
/// can hand in something that is not Minecraft.
fn supervise(mut cmd: Command, dir: &Path, o: &Options, cancel: &AtomicBool) -> Result<()> {
    println!(
        ":: pregenerating {} radius {} blocks around {} (seed {})",
        o.shape,
        o.radius,
        o.center.map_or("the world border".into(), |[x, z]| format!("{x},{z}")),
        o.seed
    );

    let path = dir.join("pregen.log");
    let out = std::fs::File::create(&path)
        .with_context(|| format!("creating {}", path.display()))?;
    let err = out.try_clone()?;
    let mut child = cmd
        .current_dir(dir)
        .stdin(Stdio::piped())
        .stdout(out)
        .stderr(err)
        .spawn()
        .context("starting the server")?;
    let stdin = child.stdin.take().expect("piped just above");
    let mut server = Server { child, stdin };
    let mut log = Log::new(path.clone());

    let started = Instant::now();
    'startup: loop {
        // Asked before reading, so that what a server said on its way out is
        // still seen.
        let alive = server.running();
        for line in log.lines() {
            if line.contains("Done (") || line.contains("For help, type") {
                break 'startup;
            }
        }
        ensure!(!cancel.load(Ordering::Relaxed), "stopped while the server was starting");
        if !alive || started.elapsed() > STARTUP {
            print_tail(&path, 25);
            bail!("the server {} -- see {}",
                if alive { "never reported ready" } else { "exited during startup" },
                path.display());
        }
        std::thread::sleep(Duration::from_millis(500));
    }

    println!(":: server up, starting Chunky");
    server.send(&commands(o));

    let started = Instant::now();
    let (mut finished, mut percent, mut told) = (None, None, Instant::now());
    let why = loop {
        let alive = server.running();
        for line in log.lines() {
            percent = parse_running(&line).map(|p| p.percent).or(percent);
            finished = parse_finished(&line).or(finished);
        }
        if finished.is_some() {
            break "";
        }
        if cancel.load(Ordering::Relaxed) {
            break "it was stopped";
        }
        if !alive {
            break "the server died";
        }
        if started.elapsed() > GENERATION {
            break "it took too long";
        }
        if told.elapsed() > Duration::from_secs(16) {
            told = Instant::now();
            if let Some(p) = percent {
                println!("   {p:.2}%");
            }
        }
        std::thread::sleep(Duration::from_millis(500));
    };

    // Print the final figure: a short job can finish between polls and otherwise
    // the last line printed is a misleading partial percentage.
    if let Some((chunks, took)) = finished {
        println!("   {chunks} chunks in {}", crate::convergence::human(took));
    }
    println!(":: stopping server");
    drop(server);
    if finished.is_none() {
        print_tail(&path, 15);
        bail!("generation did not finish, {why}; the world may be partial -- see {}", path.display());
    }
    Ok(())
}

fn print_tail(log: &Path, lines: usize) {
    let text = std::fs::read(log).unwrap_or_default();
    let text = String::from_utf8_lossy(&text);
    let all: Vec<&str> = text.lines().collect();
    for line in &all[all.len().saturating_sub(lines)..] {
        eprintln!("{line}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!("mcrender-server-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).unwrap();
        p
    }

    fn options(outdir: &Path) -> Options {
        Options {
            seed: "12345".into(),
            radius: 512,
            center: Some([-100, 250]),
            shape: "circle".into(),
            pattern: "region".into(),
            accept_eula: false,
            xmx: "1G".into(),
            outdir: outdir.to_path_buf(),
        }
    }

    #[test]
    fn a_java_version_is_read_from_every_vendors_wording() {
        let v = |s| parse_java_version(s);
        assert_eq!(v("openjdk version \"25.0.1\" 2025-10-21\nOpenJDK Runtime"), Some(25));
        assert_eq!(v("java version \"25\" 2025-09-16 LTS\r\n"), Some(25));
        assert_eq!(v("openjdk version \"26-ea\" 2026-03-17"), Some(26));
        assert_eq!(v("java version \"1.8.0_392\""), Some(1));
        assert_eq!(v("Picked up JAVA_TOOL_OPTIONS: -Xmx1G\nopenjdk version \"25.0.1\""), Some(25));
        assert_eq!(v("'java' is not recognized as an internal or external command"), None);
    }

    /// A stock Windows machine has no `java` on its `PATH`, so what is found has
    /// to come from the vendors' folders and the Minecraft launchers.
    #[test]
    fn java_is_looked_for_where_windows_installers_and_launchers_put_it() {
        let var = |k: &str| {
            Some(PathBuf::from(match k {
                "ProgramFiles" => "PF",
                "ProgramFiles(x86)" => "PF86",
                "APPDATA" => "Users/me/AppData/Roaming",
                "LOCALAPPDATA" => "Users/me/AppData/Local",
                _ => return None,
            }))
        };
        let subdirs = |d: &Path| -> Vec<PathBuf> {
            let d = d.to_str().unwrap().replace('\\', "/");
            let names: &[&str] = match d.as_str() {
                "PF/Eclipse Adoptium" => &["jdk-21.0.5.11-hotspot", "jdk-25.0.1.8-hotspot"],
                "Users/me/AppData/Local/Programs/Eclipse Adoptium" => &["jdk-25"],
                "Users/me/AppData/Roaming/.minecraft/runtime" => &["java-runtime-x"],
                "Users/me/AppData/Roaming/.minecraft/runtime/java-runtime-x" => &["windows-x64"],
                "Users/me/AppData/Roaming/PrismLauncher/java" => &["java-runtime-x"],
                _ => &[],
            };
            names.iter().map(|n| Path::new(&d).join(n)).collect()
        };
        let found: Vec<String> = java_candidates(true, &var, &subdirs)
            .iter()
            .map(|p| p.to_str().unwrap().replace('\\', "/"))
            .collect();
        assert_eq!(
            found,
            [
                "java",
                "PF/Eclipse Adoptium/jdk-21.0.5.11-hotspot/bin/java.exe",
                "PF/Eclipse Adoptium/jdk-25.0.1.8-hotspot/bin/java.exe",
                "Users/me/AppData/Local/Programs/Eclipse Adoptium/jdk-25/bin/java.exe",
                "Users/me/AppData/Roaming/.minecraft/runtime/java-runtime-x/windows-x64/java-runtime-x/bin/java.exe",
                "Users/me/AppData/Roaming/PrismLauncher/java/java-runtime-x/bin/java.exe",
            ]
        );
    }

    /// The order the script used, which existing Linux setups depend on.
    #[test]
    fn on_linux_the_distributions_java_comes_first() {
        let var = |k: &str| (k == "JAVA_HOME").then(|| PathBuf::from("/opt/jdk"));
        let found = java_candidates(false, &var, &|_| Vec::new());
        let want = [
            "/usr/lib/jvm/java-25-openjdk/bin/java",
            "/usr/lib/jvm/java-26-openjdk/bin/java",
            "/usr/lib/jvm/default/bin/java",
            "java",
            "/opt/jdk/bin/java",
        ];
        assert_eq!(found, want.map(PathBuf::from));
    }

    #[test]
    fn a_seed_of_any_text_gives_a_directory_windows_accepts() {
        assert_eq!(default_outdir("12345"), Path::new("worlds").join("w12345"));
        assert_eq!(default_outdir("-5"), Path::new("worlds").join("w-5"));
        assert_eq!(default_outdir("who: me?"), Path::new("worlds").join("wwho- me-"));
        assert_eq!(default_outdir("../../x"), Path::new("worlds").join("w..-..-x"));
        assert_eq!(default_outdir("etc..."), Path::new("worlds").join("wetc"));
    }

    #[test]
    fn a_refused_eula_does_not_count_as_an_accepted_one() {
        assert!(eula_accepted("#comment\r\neula=true\r\n"));
        assert!(!eula_accepted("eula=false\n"));
        assert!(!eula_accepted(""));
    }

    /// Without a centre Chunky uses the world border; with one, the border must
    /// not be mentioned, because it would move the centre back.
    #[test]
    fn the_radius_is_set_after_whatever_chooses_the_centre() {
        let mut o = options(Path::new("x"));
        assert_eq!(
            commands(&o),
            "chunky center -100 250\nchunky shape circle\nchunky pattern region\n\
             chunky radius 512\nchunky start\n"
        );
        o.center = None;
        assert!(commands(&o).starts_with("chunky worldborder default\n"));
    }

    /// Over `file://`, so that it exercises the real curl without a network.
    #[test]
    fn a_download_only_appears_once_its_checksum_is_right() {
        if Command::new("curl").arg("--version").output().is_err() {
            eprintln!("skipping: no curl");
            return;
        }
        let dir = tmp("fetch");
        let src = dir.join("source file.bin");
        std::fs::write(&src, b"abc").unwrap();
        let slashes = src.to_str().unwrap().replace('\\', "/").replace(' ', "%20");
        let url = format!("file:///{}", slashes.trim_start_matches('/'));
        let dest = dir.join("dest.jar");

        let err = fetch(&url, &dest, Some("0000")).unwrap_err();
        assert!(format!("{err:#}").contains("sha1 mismatch"), "{err:#}");
        assert!(!dest.exists());

        fetch(&url, &dest, Some("a9993e364706816aba3e25717850c26c9cd0d89d")).unwrap();
        assert_eq!(std::fs::read(&dest).unwrap(), b"abc");
        assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 2, "a .part file was left behind");

        let err = fetch(&format!("{url}.missing"), &dir.join("no.jar"), None).unwrap_err();
        assert!(format!("{err:#}").contains("failed"), "{err:#}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Whether Mojang, Fabric and Modrinth still answer the way `install` reads
    /// them, which is what a version bump breaks. Run it with `--ignored`. The
    /// server jar is a stand-in, so nothing of Mojang's but the metadata is
    /// fetched.
    #[test]
    #[ignore = "needs the network"]
    fn every_download_but_the_server_jar_resolves() {
        let dir = tmp("install");
        std::fs::write(dir.join("server.jar"), b"not the real one").unwrap();
        install(&dir, &AtomicBool::new(false)).unwrap();

        let meta: Value =
            serde_json::from_slice(&std::fs::read(dir.join("version.json")).unwrap()).unwrap();
        assert_eq!(meta["id"], MC_VERSION);
        assert_eq!(meta["downloads"]["server"]["sha1"].as_str().map(str::len), Some(40));
        let mods = MODS.map(|slug| dir.join("mods").join(format!("{slug}.jar")));
        for jar in mods.iter().chain([&dir.join("fabric-server-launch.jar")]) {
            assert!(std::fs::read(jar).unwrap().starts_with(b"PK"), "{}", jar.display());
        }
        assert!(dir.join(".fabric/server/versions").join(MC_VERSION).join("server.jar").is_file());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Not a test of anything by itself: [`stand_in`] runs this binary again with
    /// the variable set, and then this is the server. Doing it this way rather
    /// than with a shell script is what lets the tests run on Windows.
    #[test]
    fn stand_in_server() {
        let Ok(mode) = std::env::var("MCRENDER_STAND_IN") else { return };
        println!("[00:00:00] [main/INFO]: Loading Minecraft");
        if mode == "crash" {
            std::process::exit(1);
        }
        println!("[00:00:01] [Server thread/INFO]: Done (1.0s)! For help, type \"help\"");
        for line in std::io::stdin().lock().lines().map_while(|l| l.ok()) {
            println!("got: {line}");
            match line.as_str() {
                "chunky start" => {
                    println!("[00:00:02] [Server thread/INFO]: [Chunky] Task running for minecraft:overworld. Processed: 7 chunks (50.00%), Rate: 1.0 cps, Current: 1, 4");
                    if mode == "finish" {
                        println!("[00:00:03] [Server thread/INFO]: [Chunky] Task finished for minecraft:overworld. Processed: 14 chunks (100.00%), Total time: 0:00:02");
                    }
                }
                "stop" => {
                    println!("[00:00:04] [Server thread/INFO]: Stopping server");
                    std::process::exit(0);
                }
                _ => {}
            }
        }
        // End of input without a `stop`: what must never happen.
        println!("ABANDONED");
        std::process::exit(3);
    }

    fn stand_in(mode: &str) -> Command {
        let mut c = Command::new(std::env::current_exe().unwrap());
        c.args(["--exact", "server::tests::stand_in_server", "--nocapture"]);
        c.env("MCRENDER_STAND_IN", mode);
        c
    }

    fn log_of(dir: &Path) -> String {
        std::fs::read_to_string(dir.join("pregen.log")).unwrap()
    }

    #[test]
    fn a_run_sends_chunky_its_orders_and_then_stops_the_server() {
        let dir = tmp("finish");
        supervise(stand_in("finish"), &dir, &options(&dir), &AtomicBool::new(false)).unwrap();
        let log = log_of(&dir);
        assert!(log.contains("got: chunky center -100 250"), "{log}");
        assert!(log.contains("got: chunky start"), "{log}");
        assert!(log.contains("Stopping server"), "{log}");
        assert!(!log.contains("ABANDONED"), "{log}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// Stopping early has to reach the server as a command. Killing it is what
    /// tears region files, and killing only its parent leaves it running.
    #[test]
    fn stopping_early_shuts_the_server_down_cleanly_and_is_not_success() {
        let dir = tmp("cancel");
        let cancel = Arc::new(AtomicBool::new(false));
        let later = Arc::clone(&cancel);
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(1500));
            later.store(true, Ordering::Relaxed);
        });
        let err = supervise(stand_in("hang"), &dir, &options(&dir), &cancel).unwrap_err();
        assert!(err.to_string().contains("it was stopped"), "{err}");
        let log = log_of(&dir);
        assert!(log.contains("Stopping server"), "{log}");
        assert!(!log.contains("ABANDONED"), "{log}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn a_server_that_dies_at_startup_is_an_error_that_names_the_log() {
        let dir = tmp("crash");
        let err = supervise(stand_in("crash"), &dir, &options(&dir), &AtomicBool::new(false))
            .unwrap_err()
            .to_string();
        assert!(err.contains("exited during startup") && err.contains("pregen.log"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
