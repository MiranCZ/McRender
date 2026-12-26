use crate::builtin;
use anyhow::{Context, Result};
use naga_oil::compose::{
    ComposableModuleDescriptor, Composer, NagaModuleDescriptor, ShaderLanguage,
};
use notify::{RecursiveMode, Watcher};
use std::{
    borrow::Cow,
    path::{Path, PathBuf},
    sync::mpsc::{channel, Receiver},
    time::{Duration, Instant},
};

/// Where the shaders are when no folder was named.
const DIR: &str = "shaders";
/// A folder without this one is somebody else's, whatever it is called.
const MAIN: &str = "trace.wgsl";

/// WGSL has no `#include` and naga will not link separate modules, so every
/// multi-file shader goes through naga_oil's `#import` instead.
pub struct ShaderSet {
    /// None when the shaders are the ones built into the program, which cannot
    /// change while it runs.
    live: Option<Live>,
    /// Debounce: editors write in bursts (truncate + write + rename).
    pending: Option<Instant>,
    /// Retained so a failed reload keeps rendering with the last good pipeline.
    pub last_error: Option<String>,
}

/// A folder of shaders, watched for edits.
struct Live {
    dir: PathBuf,
    _watcher: notify::RecommendedWatcher,
    rx: Receiver<()>,
}

impl Live {
    fn new(dir: PathBuf) -> Result<Self> {
        let (tx, rx) = channel();
        let mut watcher = notify::recommended_watcher(move |res: notify::Result<notify::Event>| {
            let Ok(ev) = res else { return };
            // Composing reads every .wgsl, and inotify reports reads as Access
            // events -- taking those as "dirty" makes the reload retrigger itself
            // forever. Only content changes count.
            if !matches!(
                ev.kind,
                notify::EventKind::Create(_)
                    | notify::EventKind::Modify(_)
                    | notify::EventKind::Remove(_)
            ) {
                return;
            }
            if ev.paths.iter().any(|p| p.extension().is_some_and(|e| e == "wgsl")) {
                let _ = tx.send(());
            }
        })?;
        watcher.watch(&dir, RecursiveMode::Recursive)?;
        Ok(Self { dir, _watcher: watcher, rx })
    }
}

/// The folder to read shaders from, or None for the built-in ones.
///
/// A folder that was asked for has to work: rendering with other shaders than the
/// ones named would be a wrong image with nothing to show for it.
fn folder(asked: Option<&str>, cwd: &Path) -> Result<Option<PathBuf>> {
    let dir = cwd.join(asked.unwrap_or(DIR));
    if dir.join(MAIN).is_file() {
        return Ok(Some(dir));
    }
    anyhow::ensure!(asked.is_none(), "there is no {MAIN} in {}", dir.display());
    Ok(None)
}

impl ShaderSet {
    /// `dir` is the folder the user named, if any. Without one, `shaders/` in the
    /// working directory is used when it is there and the built-in copy when not.
    pub fn new(dir: Option<&str>) -> Result<Self> {
        let live = folder(dir, Path::new(""))?.map(Live::new).transpose()?;
        let set = Self { live, pending: None, last_error: None };
        // Said out loud, because a `shaders/` left over from another version
        // would otherwise be used without a word.
        match &set.live {
            Some(l) if set.is_built_in()? => eprintln!("shaders: {}", l.dir.display()),
            Some(l) => eprintln!(
                "shaders: {}, which differ from the ones this program was built with",
                l.dir.display()
            ),
            None => eprintln!("shaders: built in"),
        }
        Ok(set)
    }

    /// Every shader's name and text, by name.
    fn files(&self) -> Result<Vec<(String, Cow<'static, str>)>> {
        let Some(live) = &self.live else {
            return Ok(builtin::SHADERS.iter().map(|&(n, s)| (n.into(), s.into())).collect());
        };
        let mut files = Vec::new();
        let dir = std::fs::read_dir(&live.dir)
            .with_context(|| format!("reading {}", live.dir.display()))?;
        for path in dir.filter_map(|e| e.ok().map(|e| e.path())) {
            if path.extension().is_some_and(|e| e == "wgsl") {
                let text = std::fs::read_to_string(&path)
                    .with_context(|| format!("reading {}", path.display()))?;
                let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
                files.push((name, text.into()));
            }
        }
        files.sort();
        Ok(files)
    }

    /// Whether the shaders in use are the ones the program carries. Other files
    /// beside them are harmless.
    fn is_built_in(&self) -> Result<bool> {
        let files = self.files()?;
        Ok(builtin::SHADERS.iter().all(|(n, s)| files.iter().any(|(m, t)| m == n && t == s)))
    }

    /// How a shader is named in a diagnostic.
    fn label(&self, name: &str) -> String {
        match &self.live {
            Some(l) => l.dir.join(name).to_string_lossy().into_owned(),
            None => format!("built-in {name}"),
        }
    }

    /// True once the watcher has been quiet for a moment after a change.
    pub fn poll_dirty(&mut self) -> bool {
        let Some(live) = &self.live else { return false };
        while live.rx.try_recv().is_ok() {
            self.pending = Some(Instant::now());
        }
        match self.pending {
            Some(t) if t.elapsed() > Duration::from_millis(120) => {
                self.pending = None;
                true
            }
            _ => false,
        }
    }

    /// Compose every `.wgsl` there is, then build the entry module.
    ///
    /// Errors are returned as rendered diagnostics rather than panicking -- the
    /// caller keeps its previous pipeline and shows this in the UI. Losing the
    /// window on a typo would make shader iteration miserable.
    pub fn compose(&mut self, entry: &str) -> Result<wgpu::naga::Module, String> {
        match self.try_compose(entry) {
            Ok(m) => Ok(m),
            Err(e) => {
                let msg = format!("{entry}: {e:#}");
                self.last_error = Some(msg.clone());
                Err(msg)
            }
        }
    }

    fn try_compose(&self, entry: &str) -> Result<wgpu::naga::Module> {
        // naga_oil runs its own validator with default capabilities, which do not
        // include immediate data -- so `var<immediate>` is rejected here long
        // before wgpu, which does have the feature enabled, ever sees the module.
        let mut composer = Composer::default()
            .with_capabilities(
                // The second is for packing half floats, which every WebGPU device can.
                wgpu::naga::valid::Capabilities::IMMEDIATES
                    | wgpu::naga::valid::Capabilities::SHADER_FLOAT16_IN_FLOAT32,
            );

        let files = self.files()?;

        // Every non-entry file is registered as a composable module. naga_oil
        // resolves #import order internally, so registration order is free.
        for (name, src) in files.iter().filter(|(n, _)| n != entry) {
            // A file without a `#define_import_path` is a plain fragment, not an
            // importable module; skip rather than error so scratch files are fine.
            if !src.contains("#define_import_path") {
                continue;
            }
            // Bind the result first: `map_err(|e| ..&composer..)` would keep the
            // &mut borrow alive across a closure that also needs &composer.
            let added = composer.add_composable_module(ComposableModuleDescriptor {
                source: src,
                file_path: &self.label(name),
                language: ShaderLanguage::Wgsl,
                ..Default::default()
            });
            if let Err(e) = added {
                anyhow::bail!("{}", e.emit_to_string(&composer));
            }
        }

        let (_, src) = files
            .iter()
            .find(|(n, _)| n == entry)
            .with_context(|| format!("{} is missing", self.label(entry)))?;

        let built = composer.make_naga_module(NagaModuleDescriptor {
            source: src,
            file_path: &self.label(entry),
            ..Default::default()
        });
        match built {
            Ok(m) => Ok(m),
            Err(e) => anyhow::bail!("{}", e.emit_to_string(&composer)),
        }
    }
}

pub fn module_to_shader(device: &wgpu::Device, module: wgpu::naga::Module) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("mcrender-composed"),
        source: wgpu::ShaderSource::Naga(Cow::Owned(module)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Every shader the renderer builds a pipeline from.
    const ENTRIES: [&str; 6] =
        ["trace.wgsl", "clouds.wgsl", "bloom.wgsl", "post.wgsl", "blit.wgsl", "converge.wgsl"];

    fn built_in() -> ShaderSet {
        ShaderSet { live: None, pending: None, last_error: None }
    }

    /// Catches a new shader file that was never added to `builtin.rs`: it would
    /// work in the repository and nowhere else.
    #[test]
    fn the_built_in_shaders_are_complete() {
        for entry in ENTRIES {
            built_in().compose(entry).unwrap_or_else(|e| panic!("{e}"));
        }
        assert!(built_in().compose("nonsense.wgsl").unwrap_err().contains("missing"));
    }

    #[test]
    fn a_folder_of_shaders_is_preferred_and_watched() {
        let root = std::env::temp_dir().join(format!("mcrender-shaders-{}", std::process::id()));
        let dir = root.join(DIR);
        std::fs::create_dir_all(&dir).unwrap();

        // A folder of that name with something else in it is not ours.
        assert_eq!(folder(None, &root).unwrap(), None);
        assert!(folder(Some(DIR), &root).is_err(), "a folder that was asked for must work");

        for (name, text) in builtin::SHADERS {
            std::fs::write(dir.join(name), text).unwrap();
        }
        assert_eq!(folder(None, &root).unwrap(), Some(dir.clone()));

        let mut set = built_in();
        set.live = Some(Live::new(dir.clone()).unwrap());
        assert!(set.is_built_in().unwrap());
        assert!(!set.poll_dirty());

        std::fs::write(dir.join("post.wgsl"), "not a shader").unwrap();
        let start = Instant::now();
        while !set.poll_dirty() {
            assert!(start.elapsed() < Duration::from_secs(10), "the edit was never noticed");
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(!set.is_built_in().unwrap());
        assert!(set.compose("post.wgsl").is_err(), "the edited file is the one compiled");

        drop(set);
        std::fs::remove_dir_all(&root).ok();
    }
}
