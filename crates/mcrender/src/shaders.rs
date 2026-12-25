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

/// WGSL has no `#include` and naga will not link separate modules, so every
/// multi-file shader goes through naga_oil's `#import` instead.
pub struct ShaderSet {
    dir: PathBuf,
    _watcher: notify::RecommendedWatcher,
    rx: Receiver<()>,
    /// Debounce: editors write in bursts (truncate + write + rename).
    pending: Option<Instant>,
    /// Retained so a failed reload keeps rendering with the last good pipeline.
    pub last_error: Option<String>,
}

impl ShaderSet {
    pub fn new(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_path_buf();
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

        Ok(Self {
            dir,
            _watcher: watcher,
            rx,
            pending: None,
            last_error: None,
        })
    }

    /// True once the watcher has been quiet for a moment after a change.
    pub fn poll_dirty(&mut self) -> bool {
        while self.rx.try_recv().is_ok() {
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

    /// Compose every `.wgsl` in the directory, then build the entry module.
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
            .with_capabilities(wgpu::naga::valid::Capabilities::IMMEDIATES);

        let mut files: Vec<PathBuf> = std::fs::read_dir(&self.dir)
            .with_context(|| format!("reading {}", self.dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().is_some_and(|e| e == "wgsl"))
            .collect();
        files.sort();

        let entry_path = self.dir.join(entry);

        // Every non-entry file is registered as a composable module. naga_oil
        // resolves #import order internally, so registration order is free.
        for path in files.iter().filter(|p| **p != entry_path) {
            let src = std::fs::read_to_string(path)?;
            // A file without a `#define_import_path` is a plain fragment, not an
            // importable module; skip rather than error so scratch files are fine.
            if !src.contains("#define_import_path") {
                continue;
            }
            // Bind the result first: `map_err(|e| ..&composer..)` would keep the
            // &mut borrow alive across a closure that also needs &composer.
            let added = composer.add_composable_module(ComposableModuleDescriptor {
                source: &src,
                file_path: &path.to_string_lossy(),
                language: ShaderLanguage::Wgsl,
                ..Default::default()
            });
            if let Err(e) = added {
                anyhow::bail!("{}", e.emit_to_string(&composer));
            }
        }

        let src = std::fs::read_to_string(&entry_path)
            .with_context(|| format!("reading entry {}", entry_path.display()))?;

        let built = composer.make_naga_module(NagaModuleDescriptor {
            source: &src,
            file_path: &entry_path.to_string_lossy(),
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
