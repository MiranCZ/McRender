//! Choosing a world and a window to bake, without a command line.
//!
//! Every parameter here is one the `view` subcommand takes as a flag, and the
//! launcher hands them to the same [`crate::prepare::prepare`] the CLI calls.
//! Nothing is chosen here that could not have been typed, which is what keeps a
//! launched render reproducible from the provenance an export carries.

use mcanvil::paths::{region_dir, save_root, Dimension};
use std::{
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

/// Chunky's shapes, in the order its own help lists them. Square first: it is
/// the default and the only one whose bounds are exactly its radius.
pub const SHAPES: [&str; 9] = [
    "square", "circle", "diamond", "ellipse", "hexagon", "pentagon", "rectangle", "star",
    "triangle",
];

/// The selected world's generated extent, for the map to outline.
fn bounds_of(worlds: &[WorldEntry], selected: &Option<usize>) -> [i32; 4] {
    selected.and_then(|i| worlds.get(i)).map(|w| w.bounds).unwrap_or([0; 4])
}

/// Amber rather than red: everything the launcher warns about is something the
/// bake will survive, just not something the user meant.
const WARN: egui::Color32 = egui::Color32::from_rgb(220, 180, 110);

/// A save the launcher found and can bake.
///
/// Everything here costs one directory listing and one gzipped `level.dat`, so
/// the whole list can be built and rebuilt without anyone noticing. The point is
/// to say what a world *is* before someone spends minutes baking it.
pub struct WorldEntry {
    /// What the directory is called.
    pub name: String,
    /// The path a bake is given -- a server directory or a save, either works.
    pub dir: PathBuf,
    /// Region files, and their total size on disk.
    pub regions: usize,
    pub bytes: u64,
    /// From `level.dat`, when there is one.
    pub level_name: Option<String>,
    pub data_version: Option<i32>,
    /// Generated area in blocks, `[x0, z0, x1, z1]`, from the region grid. A
    /// centre outside this bakes to nothing, which is the single most common way
    /// to get an empty render.
    pub bounds: [i32; 4],
    /// `session.lock` touched in the last few minutes: Minecraft may have the
    /// save open and be writing region files under us.
    pub in_use: bool,
    /// What Chunky recorded about the run that generated this world, when there
    /// is one. Says what was *asked* for, where `bounds` says what is there.
    pub task: Option<crate::pregen::Task>,
}

impl WorldEntry {
    /// Whether `center` falls inside the generated area.
    pub fn covers(&self, center: [i32; 2]) -> bool {
        center[0] >= self.bounds[0]
            && center[0] < self.bounds[2]
            && center[1] >= self.bounds[1]
            && center[1] < self.bounds[3]
    }
}

/// What the launcher asked the app to do, once it has finished drawing.
pub struct LaunchRequest {
    pub save: PathBuf,
    pub center: [i32; 2],
    pub extent: u32,
    pub y: (i32, i32),
    pub horizon_extent: u32,
    pub horizon_cell: u32,
}

pub struct Launcher {
    pub open: bool,
    worlds: Vec<WorldEntry>,
    worlds_dir: PathBuf,
    listed_at: Instant,
    selected: Option<usize>,

    center: [i32; 2],
    extent: u32,
    y: [i32; 2],
    horizon_extent: u32,
    horizon_cell: u32,

    /// Set by the cancel button, read and cleared by the app.
    pub cancel: bool,
    pub status: String,
    /// A Minecraft client jar dropped on the window, for the app to load from.
    pub client_jar: Option<PathBuf>,
    /// What the last bake had to skip. Empty is the good case.
    pub report: Vec<String>,
    /// Which version the asset tables came from, for the mismatch line.
    mc_version: String,
    /// Saves that live outside the world directory.
    registry: crate::import::Registry,
    /// The paste-a-path box, and the scanned launcher locations.
    path_box: String,
    found: Vec<PathBuf>,
    scanned: bool,
    /// A zip waiting to be unpacked on the worker. Taken by the app.
    pub pending_import: Option<PathBuf>,
    /// A save whose survey the user asked for. Taken by the app.
    pub pending_survey: Option<PathBuf>,
    /// A world the user asked to have generated. Taken by the app.
    pub pending_pregen: Option<crate::pregen::Request>,
    gen_seed: String,
    gen_name: String,
    gen_radius: u32,
    gen_center: [i32; 2],
    gen_at_origin: bool,
    gen_shape: usize,
    gen_pumpkin: bool,
    pub eula_accepted: bool,
    /// Set by the stop button while a generation run is live.
    pub stop_pregen: bool,
    /// The map of whichever save was surveyed last, and which one that was.
    pub survey: Option<crate::survey_view::SurveyView>,
    surveyed: Option<PathBuf>,
}

impl Launcher {
    pub fn new(boot: &crate::app::Boot, open: bool) -> Self {
        let mut l = Self {
            open,
            worlds: Vec::new(),
            worlds_dir: boot.worlds_dir.clone(),
            listed_at: Instant::now(),
            selected: None,
            // The `view` defaults, so a launched bake and a typed one agree.
            center: [0, 0],
            extent: 512,
            y: [-64, 200],
            horizon_extent: 8192,
            horizon_cell: 4,
            cancel: false,
            status: String::new(),
            client_jar: None,
            report: Vec::new(),
            mc_version: boot.mc_version.clone(),
            registry: crate::import::Registry::load(&boot.worlds_dir),
            path_box: String::new(),
            found: Vec::new(),
            scanned: false,
            pending_import: None,
            pending_survey: None,
            pending_pregen: None,
            gen_seed: "12345".into(),
            gen_name: "new-world".into(),
            gen_radius: 1024,
            gen_center: [0, 0],
            gen_at_origin: true,
            gen_shape: 0,
            gen_pumpkin: false,
            eula_accepted: false,
            stop_pregen: false,
            survey: None,
            surveyed: None,
        };
        l.rescan();
        l
    }

    /// Look where Minecraft usually keeps saves. Deferred to a button because it
    /// stats a handful of directories that may not exist, and doing that on every
    /// rescan would be work nobody asked for.
    fn scan_common(&mut self) {
        self.scanned = true;
        self.found = crate::import::common_save_dirs()
            .iter()
            .flat_map(|d| std::fs::read_dir(d).into_iter().flatten().flatten())
            .map(|e| e.path())
            .filter(|p| crate::import::is_save(p))
            .filter(|p| !self.worlds.iter().any(|w| &w.dir == p))
            .collect();
        self.found.sort();
    }

    /// Re-list the world directory and everything imported from elsewhere.
    ///
    /// A directory that has appeared since launch should show up without a
    /// restart, which is the whole point of not taking it as a flag.
    pub fn rescan(&mut self) {
        // Keep the selection across a rescan: it fires on a timer, and having
        // the chosen world deselect itself every three seconds is unusable.
        let picked = self.selected.and_then(|i| self.worlds.get(i)).map(|w| w.dir.clone());

        self.worlds = scan(&self.worlds_dir);
        // Referenced in place, so an entry whose directory has gone stays out of
        // the list rather than failing at bake time.
        for e in &self.registry.worlds {
            if self.worlds.iter().any(|w| w.dir == e.path) {
                continue;
            }
            if let Some(w) = entry(&e.path) {
                self.worlds.push(w);
            }
        }
        self.listed_at = Instant::now();
        self.selected = picked.and_then(|d| self.worlds.iter().position(|w| w.dir == d));
    }

    /// Take in a dropped or typed path.
    ///
    /// Folders are registered where they lie; a zip has to be unpacked, and that
    /// is slow enough to belong on the worker, so it is handed back to the app.
    /// A jar is not a world but the game itself, wanted for its textures.
    pub fn take_path(&mut self, path: PathBuf) -> Option<PathBuf> {
        if path.extension().is_some_and(|e| e.eq_ignore_ascii_case("jar")) {
            self.status = match mcassets::jar::check(&path, &self.mc_version) {
                Ok(()) => {
                    let msg = format!("using the textures in {}", path.display());
                    self.client_jar = Some(path);
                    msg
                }
                Err(e) => format!("{e:#}"),
            };
            return None;
        }
        if path.is_dir() {
            return match crate::import::accept(&path, &self.worlds_dir, None) {
                Ok(dir) => {
                    self.registry.add(&dir);
                    if let Err(e) = self.registry.save(&self.worlds_dir) {
                        self.status = format!("imported, but not remembered: {e:#}");
                    } else {
                        self.status = format!("imported {}", dir.display());
                    }
                    self.rescan();
                    self.selected = self.worlds.iter().position(|w| w.dir == dir);
                    None
                }
                Err(e) => {
                    self.status = format!("{e:#}");
                    None
                }
            };
        }
        // A zip: unpacking is the app's job, on the worker.
        Some(path)
    }

    /// Select a world by path, if it is in the list.
    pub fn select(&mut self, dir: &Path) {
        self.selected = self.worlds.iter().position(|w| w.dir == dir);
    }

    /// Hand the launcher a finished survey.
    pub fn surveyed(&mut self, save: PathBuf, map: mcbake::survey::SurveyMap) {
        self.survey = Some(crate::survey_view::SurveyView::new(map));
        self.surveyed = Some(save);
    }

    /// Register a world that a worker finished unpacking.
    pub fn imported(&mut self, dir: PathBuf) {
        self.registry.add(&dir);
        let _ = self.registry.save(&self.worlds_dir);
        self.rescan();
        self.selected = self.worlds.iter().position(|w| w.dir == dir);
    }

    /// Draw the window if open, returning a request when Launch was pressed.
    ///
    /// A live `job` disables Launch and puts its progress on screen. Two bakes
    /// at once would each allocate a dense grid of up to a couple of gigabytes,
    /// which is how a machine starts swapping rather than rendering.
    pub fn ui(
        &mut self,
        ctx: &egui::Context,
        job: Option<&crate::job::Job<impl Send + 'static>>,
        pregen: Option<&crate::pregen::Run>,
    ) -> Option<LaunchRequest> {
        if !self.open {
            return None;
        }
        if self.listed_at.elapsed() > Duration::from_secs(3) {
            self.rescan();
        }

        // A generation run saturates the machine and writes the very world a
        // bake would read, so it counts as busy too.
        let busy = job.is_some_and(|j| j.live()) || pregen.is_some();
        let mut launch = false;
        self.cancel = false;
        let mut cancel = false;
        let mut rescan_common = false;
        let mut survey_now = false;
        let mut generate = false;
        let mut stop_pregen = false;
        let mut forget: Option<PathBuf> = None;
        let imported: Vec<PathBuf> = self.registry.worlds.iter().map(|e| e.path.clone()).collect();
        let mut open = self.open;
        // Anything dropped on the window, wherever it landed: egui-winit already
        // turns winit's `DroppedFile` into raw input, so this needs no new event
        // handling of its own.
        let mut dropped = ctx.input(|i| i.raw.dropped_files.first().and_then(|f| f.path.clone()));
        let hovering = ctx.input(|i| !i.raw.hovered_files.is_empty());

        let Self {
            worlds,
            selected,
            center,
            extent,
            y,
            horizon_extent,
            status,
            report,
            mc_version,
            path_box,
            found,
            scanned,
            survey,
            surveyed,
            gen_seed,
            gen_name,
            gen_radius,
            gen_center,
            gen_at_origin,
            gen_shape,
            gen_pumpkin,
            eula_accepted: eula,
            ..
        } = self;

        egui::Window::new("World")
            .open(&mut open)
            .default_width(380.0)
            .show(ctx, |ui| crate::app::scroll_to_fit(ui, |ui| {
                if hovering {
                    ui.colored_label(WARN, "drop to add this world");
                }
                if worlds.is_empty() {
                    ui.label("No worlds yet.");
                    ui.small(
                        "Drop a save folder or a .zip here, or generate a new one below.",
                    );
                }
                for (i, w) in worlds.iter().enumerate() {
                    let picked = *selected == Some(i);
                    let title = match &w.level_name {
                        Some(n) if n != &w.name => format!("{}  ({n})", w.name),
                        _ => w.name.clone(),
                    };
                    let label = format!(
                        "{title}   {} regions · {:.0} MiB",
                        w.regions,
                        w.bytes as f64 / (1024.0 * 1024.0)
                    );
                    if ui.selectable_label(picked, label).clicked() {
                        *selected = Some(i);
                    }
                }

                ui.separator();
                egui::CollapsingHeader::new("Generate a new world").show(ui, |ui| {
                    egui::Grid::new("gen").num_columns(2).show(ui, |ui| {
                        ui.label("name");
                        ui.add(egui::TextEdit::singleline(gen_name).desired_width(180.0));
                        ui.end_row();

                        ui.label("seed");
                        ui.add(egui::TextEdit::singleline(gen_seed).desired_width(180.0));
                        ui.end_row();

                        ui.label("radius");
                        ui.add(egui::Slider::new(gen_radius, 256..=8192).text("blocks"));
                        ui.end_row();

                        ui.label("shape");
                        // Pumpkin makes squares; the choice comes back with the server.
                        ui.add_enabled_ui(!*gen_pumpkin, |ui| {
                            egui::ComboBox::from_id_salt("shape")
                                .selected_text(SHAPES[if *gen_pumpkin { 0 } else { *gen_shape }])
                                .show_ui(ui, |ui| {
                                    for (i, s) in SHAPES.iter().enumerate() {
                                        ui.selectable_value(gen_shape, i, *s);
                                    }
                                });
                        });
                        ui.end_row();

                        ui.label("centre");
                        ui.horizontal(|ui| {
                            ui.checkbox(gen_at_origin, "origin");
                            ui.add_enabled_ui(!*gen_at_origin, |ui| {
                                ui.add(egui::DragValue::new(&mut gen_center[0]).speed(16.0));
                                ui.add(egui::DragValue::new(&mut gen_center[1]).speed(16.0));
                            });
                        });
                        ui.end_row();
                    });

                    // Terrain that does not exist yet cannot be previewed --
                    // generating it is the expensive step -- so this is
                    // deliberately numbers rather than a map. Picking on a map
                    // is what the survey above is for, once a world exists.
                    let chunks = (*gen_radius as u64 / 8).pow(2);
                    ui.separator();
                    ui.checkbox(gen_pumpkin, "use Pumpkin instead of the Minecraft server");
                    if *gen_pumpkin {
                        ui.small(format!(
                            "~{chunks} chunks. Usually faster, and it needs no Java, no \
                             download and no EULA."
                        ));
                        ui.colored_label(
                            WARN,
                            "Not quite the real world of this seed: Pumpkin is a separate \
                             rewrite of Minecraft's generator. Trees and plants stand \
                             elsewhere and amethyst geodes are missing. For rendering only; \
                             Minecraft itself may not open it.",
                        );
                    } else {
                        ui.small(format!(
                            "~{chunks} chunks. Minutes to hours, and it needs Java 25 or \
                             newer and the network."
                        ));
                        ui.hyperlink_to("Minecraft EULA", "https://aka.ms/MinecraftEULA");
                        ui.checkbox(eula, "I have read and accept it");
                    }
                    let agreed = *gen_pumpkin || *eula;
                    let ready = !busy
                        && agreed
                        && !gen_seed.trim().is_empty()
                        && !gen_name.trim().is_empty();
                    if ui.add_enabled(ready, egui::Button::new("generate")).clicked() {
                        generate = true;
                    }
                    if !agreed {
                        ui.small("Running a Minecraft server requires accepting the EULA.");
                    }
                });

                egui::CollapsingHeader::new("Add a world").show(ui, |ui| {
                    ui.small("Drop a save folder or a .zip anywhere on this window.");
                    ui.horizontal(|ui| {
                        ui.add(
                            egui::TextEdit::singleline(path_box)
                                .hint_text("or paste a path")
                                .desired_width(240.0),
                        );
                        if ui.button("add").clicked() && !path_box.trim().is_empty() {
                            // Windows puts quotes around what "Copy as path" copies.
                            dropped = Some(PathBuf::from(path_box.trim().trim_matches('"')));
                            path_box.clear();
                        }
                    });
                    if ui.button("look in the usual places").clicked() {
                        rescan_common = true;
                    }
                    if *scanned && found.is_empty() {
                        ui.small("nothing found in .minecraft/saves or any launcher instance");
                    }
                    for p in found.iter() {
                        let name = p.file_name().map(|n| n.to_string_lossy().into_owned());
                        if ui.small_button(name.unwrap_or_else(|| p.display().to_string())).clicked()
                        {
                            dropped = Some(p.clone());
                        }
                    }
                });

                if let Some(w) = selected.and_then(|i| worlds.get(i)) {
                    ui.separator();
                    ui.small(format!(
                        "generated x {}..{} · z {}..{}",
                        w.bounds[0], w.bounds[2], w.bounds[1], w.bounds[3]
                    ));
                    // Raw numbers and a plain sentence, not a verdict. A
                    // DataVersion-to-name table would be hand-maintained and go
                    // stale, and the bake's own census is exact where a table
                    // would only be suggestive.
                    // What the run asked for, which a partial or cancelled one
                    // will not match -- and the difference is exactly the thing
                    // that makes a bake come back empty.
                    if let Some(t) = &w.task {
                        let [tx0, tz0, tx1, tz1] = t.bounds();
                        ui.small(format!(
                            "pregenerated {} radius {:.0} around {:.0},{:.0}  (x {tx0}..{tx1} · z {tz0}..{tz1})",
                            t.shape, t.radius, t.center[0], t.center[1],
                        ));
                        if t.pumpkin {
                            ui.small("made with Pumpkin, so not quite this seed's real world");
                        }
                    }
                    if let Some(dv) = w.data_version {
                        ui.small(format!(
                            "level.dat DataVersion {dv} · assets compiled from {mc_version}"
                        ));
                    }
                    if w.in_use {
                        ui.colored_label(
                            WARN,
                            "this save looks open in Minecraft — region files may be half-written",
                        );
                    }
                    // Only for worlds referenced from elsewhere. Forgetting one
                    // drops the reference; the save itself is never touched,
                    // which is the promise import-in-place makes.
                    if imported.contains(&w.dir) {
                        ui.horizontal(|ui| {
                            ui.small(w.dir.display().to_string());
                            if ui.small_button("forget").clicked() {
                                forget = Some(w.dir.clone());
                            }
                        });
                    }
                }

                ui.separator();
                egui::Grid::new("window").num_columns(2).show(ui, |ui| {
                    ui.label("centre x, z");
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut center[0]).speed(8.0));
                        ui.add(egui::DragValue::new(&mut center[1]).speed(8.0));
                    });
                    ui.end_row();

                    ui.label("extent");
                    ui.add(
                        egui::Slider::new(extent, 128..=2048)
                            .step_by(64.0)
                            .text("blocks"),
                    );
                    ui.end_row();

                    ui.label("y range");
                    ui.horizontal(|ui| {
                        ui.add(egui::DragValue::new(&mut y[0]).range(-64..=320));
                        ui.add(egui::DragValue::new(&mut y[1]).range(-64..=320));
                    });
                    ui.end_row();

                    ui.label("horizon");
                    ui.add(
                        egui::Slider::new(horizon_extent, 0..=16384)
                            .step_by(1024.0)
                            .text("blocks"),
                    );
                    ui.end_row();
                });

                // The commonest way to get an empty render, and free to catch:
                // the bake would run to completion over regions that are not
                // there and fail with "no chunks in the requested window".
                if let Some(w) = selected.and_then(|i| worlds.get(i)) {
                    if !w.covers(*center) {
                        ui.colored_label(
                            WARN,
                            "that centre is outside the generated area — nothing would bake",
                        );
                    }
                }

                // The map of the whole save, which is the only way to choose a
                // centre by looking at terrain rather than by typing numbers.
                let picked = selected.and_then(|i| worlds.get(i)).map(|w| w.dir.clone());
                ui.separator();
                match (survey.as_mut(), picked.as_ref()) {
                    (Some(view), Some(dir)) if surveyed.as_ref() == Some(dir) => {
                        if let Some(p) = view.ui(ui, *center, *extent, Some(bounds_of(worlds, selected)))
                        {
                            *center = p;
                        }
                    }
                    (_, Some(_)) => {
                        if ui
                            .add_enabled(!busy, egui::Button::new("survey this world"))
                            .clicked()
                        {
                            survey_now = true;
                        }
                        ui.small(
                            "Reads the heightmaps of every generated chunk and draws the \
                             whole save. Cached, so it is slow only the first time.",
                        );
                    }
                    _ => {}
                }

                // The dense grid is the memory ceiling of the whole tool and it
                // is exactly predictable, so say the number before the bake
                // rather than after the OOM kill.
                let span = (y[1] - y[0]).max(0) as u64;
                let dense = *extent as u64 * *extent as u64 * span * 2;
                ui.small(format!(
                    "{} × {} blocks × y {}..{}  →  {:.2} GB dense while baking, freed after",
                    extent,
                    extent,
                    y[0],
                    y[1],
                    dense as f64 / 1e9,
                ));

                ui.separator();
                ui.horizontal(|ui| {
                    let ready = selected.is_some() && y[1] > y[0] && !busy;
                    if ui.add_enabled(ready, egui::Button::new("bake and view")).clicked() {
                        launch = true;
                    }
                    if busy && ui.button("cancel").clicked() {
                        cancel = true;
                    }
                });

                if let Some(job) = job.filter(|j| j.live()) {
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!(
                            "{} · {}",
                            job.phase,
                            crate::convergence::human(job.started.elapsed())
                        ));
                    });
                    // A bar only where there is a real denominator; regions are
                    // the one count known before a file is opened.
                    if let Some(f) = job.frac {
                        ui.add(egui::ProgressBar::new(f).desired_height(6.0));
                    }
                    if job.cancelling() {
                        ui.small("stopping after the current region…");
                    }
                }

                // Chunky's own numbers, straight out of the server's log.
                if let Some(run) = pregen {
                    ui.separator();
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.label(format!(
                            "{}  ·  {}",
                            run.note,
                            crate::convergence::human(run.started.elapsed())
                        ));
                    });
                    if let Some(p) = run.progress {
                        ui.add(
                            egui::ProgressBar::new(p.percent / 100.0).desired_height(6.0),
                        );
                        let mut line = format!("{} chunks · {:.2}%", p.processed, p.percent);
                        if let Some(r) = p.cps {
                            line.push_str(&format!(" · {r:.0} chunks/s"));
                        }
                        if let Some(eta) = p.eta {
                            line.push_str(&format!(" · {} left", crate::convergence::human(eta)));
                        }
                        ui.small(line);
                    }
                    if ui.button("stop generating").clicked() {
                        stop_pregen = true;
                    }
                }

                if !status.is_empty() {
                    ui.small(&*status);
                }
                if !report.is_empty() {
                    ui.separator();
                    for line in report.iter() {
                        ui.colored_label(WARN, line);
                    }
                }
            }));
        self.open = open;
        self.cancel = cancel;
        if rescan_common {
            self.scan_common();
        }
        self.stop_pregen = stop_pregen;
        if generate {
            self.pending_pregen = Some(crate::pregen::Request {
                seed: self.gen_seed.trim().to_string(),
                radius: self.gen_radius,
                center: (!self.gen_at_origin).then_some(self.gen_center),
                shape: SHAPES[self.gen_shape].to_string(),
                pumpkin: self.gen_pumpkin,
                outdir: self.worlds_dir.join(crate::import::slug(&self.gen_name)),
            });
        }
        if survey_now {
            self.pending_survey = self.selected.and_then(|i| self.worlds.get(i)).map(|w| w.dir.clone());
        }
        if let Some(dir) = forget {
            self.registry.remove(&dir);
            let _ = self.registry.save(&self.worlds_dir);
            self.selected = None;
            self.rescan();
        }
        // Dropping opens the launcher: a file landing on the window with nothing
        // visibly happening is the worst possible outcome.
        if let Some(path) = dropped {
            self.open = true;
            self.pending_import = self.take_path(path);
        }

        if !launch {
            return None;
        }
        let w = self.worlds.get(self.selected?)?;
        Some(LaunchRequest {
            save: w.dir.clone(),
            center: self.center,
            extent: self.extent,
            y: (self.y[0], self.y[1]),
            horizon_extent: self.horizon_extent,
            horizon_cell: self.horizon_cell,
        })
    }
}

/// Every directory under `dir` that resolves to a save, plus `dir` itself if it
/// is one. A missing directory lists as empty rather than erroring: the tool is
/// usable before anything has been generated.
fn scan(dir: &Path) -> Vec<WorldEntry> {
    let mut out = Vec::new();
    if let Some(e) = entry(dir) {
        out.push(e);
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return out;
    };
    let mut paths: Vec<PathBuf> = entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
    paths.sort();
    out.extend(paths.iter().filter_map(|p| entry(p)));
    out
}

/// How recently `session.lock` must have been touched to call a save open.
/// Minecraft rewrites it on load, not continuously, so this is generous.
const IN_USE_WINDOW: Duration = Duration::from_secs(600);

/// A save, whether it is the directory handed in or one below it.
fn entry(dir: &Path) -> Option<WorldEntry> {
    let root = save_root(dir);
    let region = region_dir(&root, Dimension::Overworld)?;
    let files = mcanvil::paths::region_files(&region).ok()?;
    let bytes = files
        .iter()
        .filter_map(|(_, _, p)| std::fs::metadata(p).ok().map(|m| m.len()))
        .sum();

    // Region coordinates are 512-block tiles, so the generated area is their
    // bounding box. It is an over-estimate -- a region may be a single chunk --
    // but it is exact about where there is definitely nothing.
    let mut bounds = [i32::MAX, i32::MAX, i32::MIN, i32::MIN];
    for (rx, rz, _) in &files {
        bounds[0] = bounds[0].min(rx * 512);
        bounds[1] = bounds[1].min(rz * 512);
        bounds[2] = bounds[2].max(rx * 512 + 512);
        bounds[3] = bounds[3].max(rz * 512 + 512);
    }
    if files.is_empty() {
        bounds = [0; 4];
    }

    let level = mcanvil::level::read_level(&root).unwrap_or_default();
    let task = crate::pregen::read_task(dir);
    let in_use = std::fs::metadata(root.join("session.lock"))
        .and_then(|m| m.modified())
        .is_ok_and(|t| t.elapsed().is_ok_and(|e| e < IN_USE_WINDOW));

    Some(WorldEntry {
        name: dir.file_name()?.to_string_lossy().into_owned(),
        dir: dir.to_path_buf(),
        regions: files.len(),
        bytes,
        level_name: level.name,
        data_version: level.data_version,
        bounds,
        in_use,
        task,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn touch(p: &Path, bytes: usize) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, vec![0u8; bytes]).unwrap();
    }

    /// The list has to hold both shapes a save comes in, because a `pregen`
    /// output and a folder from `~/.minecraft/saves` are equally valid to bake.
    #[test]
    fn both_server_dirs_and_bare_saves_are_listed() {
        let tmp = std::env::temp_dir().join(format!("mcrender-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);

        touch(
            &tmp.join("alpha/world/dimensions/minecraft/overworld/region/r.0.0.mca"),
            64,
        );
        touch(&tmp.join("beta/region/r.0.0.mca"), 32);
        touch(&tmp.join("beta/region/r.-1.0.mca"), 32);
        // Neither a save nor containing one.
        std::fs::create_dir_all(tmp.join("notes")).unwrap();

        let found = scan(&tmp);
        let names: Vec<&str> = found.iter().map(|w| w.name.as_str()).collect();
        assert_eq!(names, ["alpha", "beta"]);
        assert_eq!(found[0].regions, 1);
        assert_eq!(found[1].regions, 2);
        assert_eq!(found[1].bytes, 64);

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Pointing the launcher straight at one save must show that save, not an
    /// empty list -- a user who imported a single world would otherwise see the
    /// tool claim it does not exist.
    #[test]
    fn a_directory_that_is_itself_a_save_lists_itself() {
        let tmp = std::env::temp_dir().join(format!("mcrender-scan1-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        touch(&tmp.join("solo/region/r.0.0.mca"), 16);

        let found = scan(&tmp.join("solo"));
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].name, "solo");

        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// A missing worlds directory is an empty list, not an error: the launcher
    /// has to come up on a fresh checkout that has generated nothing.
    #[test]
    fn a_missing_worlds_dir_is_empty_rather_than_fatal() {
        assert!(scan(Path::new("/nonexistent-mcrender-worlds")).is_empty());
    }
}
