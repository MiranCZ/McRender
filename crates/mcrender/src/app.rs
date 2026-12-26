use crate::{
    camera::Camera,
    convergence::{self, Estimate},
    gpu::Gpu,
    knobs::{GpuKnobs, GpuPost, Preset, Quality, DEBUG_MODES},
    preset::{self, Bookmark, Provenance, WorldRef, CAMS_DIR, LOOKS_DIR},
    renderer::Renderer,
    timing::GpuTimer,
};
use anyhow::Result;
use glam::Vec3;
use std::{
    path::PathBuf,
    sync::Arc,
    time::{Duration, Instant},
};
use winit::{
    application::ApplicationHandler,
    event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

/// What the window needs before any world exists.
///
/// Separate from [`ViewerInit`] because the launcher has to draw, list saves and
/// compile asset tables with nothing baked yet, and because all of it survives a
/// world swap unchanged.
pub struct Boot {
    pub shader_dir: Option<String>,
    pub asset_cache: PathBuf,
    /// Set when the user dropped their client jar on the window.
    pub client_jar: Option<PathBuf>,
    pub mc_version: String,
    pub tex_frame: u32,
    /// Where the launcher lists saves from.
    pub worlds_dir: PathBuf,
    /// Present when the CLI already compiled them; the launcher compiles its own
    /// on first use. Shared rather than cloned: the table is ~90 MiB and is not
    /// memoised anywhere, so reloading it costs 5,295 file reads for the same
    /// bytes.
    pub assets: Option<Arc<mcassets::Assets>>,
}

/// A world that has already been baked, handed straight to the viewer.
pub struct ViewerInit {
    pub volume: mcbake::brick::BrickVolume,
    pub map: mcbake::MapData,
    /// Packed horizon ring, empty when none was baked.
    pub horizon: Vec<u32>,
    pub camera: Bookmark,
    pub preset: Preset,
    pub world: Option<WorldRef>,
}

pub struct App {
    boot: Option<Boot>,
    init: Option<ViewerInit>,
    state: Option<State>,
}

/// How long after the last camera input [`Quality::Auto`] keeps the cheap
/// knobs. Long enough that the gap between two keystrokes does not flicker
/// between two very different frame times, short enough not to read as lag.
const MOVE_HOLD: Duration = Duration::from_millis(150);

/// Samples between convergence measurements. The result is read by a human, so
/// a few updates a second is plenty, and spacing them out keeps the reduce a
/// rounding error against the trace it measures.
const STATS_EVERY: u32 = 4;

/// What the window shows with no world behind it. Dark enough to read the
/// launcher against, and unmistakably not a render.
const BACKDROP: wgpu::Color = wgpu::Color { r: 0.02, g: 0.02, b: 0.025, a: 1.0 };

/// What a worker hands back: the world, and the tables it had to compile to
/// bake it. The tables come back too because the worker may have been the thing
/// that built them, and throwing them away would mean building them again.
struct Baked {
    assets: Arc<mcassets::Assets>,
    init: ViewerInit,
    /// What the bake had to skip, phrased for someone who did not run it.
    report: Vec<String>,
}

/// The parts of a bake worth telling the user about.
///
/// `chunks_partial` and `chunks_failed` have been computed since the bake was
/// written and read by nothing; an imported world is where they finally matter,
/// because "40% of this is ragged pregeneration edge" and "these blocks are not
/// in your asset table" are the two ways an import quietly disappoints.
fn bake_report(stats: &mcbake::BakeStats) -> Vec<String> {
    let mut out = Vec::new();
    if stats.chunks_partial > 0 || stats.chunks_failed > 0 {
        out.push(format!(
            "{} chunks used · {} still generating · {} unreadable",
            stats.chunks_used, stats.chunks_partial, stats.chunks_failed
        ));
    }
    if let Some(why) = &stats.failure {
        out.push(format!("could not read a chunk: {why}"));
    }
    if stats.unknown_voxels > 0 {
        out.push(format!(
            "{} blocks baked as air — this asset table does not have them:",
            stats.unknown_voxels
        ));
        out.push(stats.unknown_names.join(", "));
    }
    out
}

/// What the knobs panel recorded for the caller to perform, because file IO
/// inside an egui closure would need `self` borrowed twice.
#[derive(Default)]
struct Actions {
    save_look: bool,
    save_cam: bool,
    export: bool,
    toggle_render: bool,
    load_look: Option<preset::Source>,
    load_cam: Option<preset::Source>,
}

impl Actions {
    /// Whether anything at all was clicked. `toggle_render` is excluded: it
    /// writes no message, so it has no reason to clear one.
    fn acted(&self) -> bool {
        self.save_look
            || self.save_cam
            || self.export
            || self.load_look.is_some()
            || self.load_cam.is_some()
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Preview,
    /// Full preset quality, camera frozen, accumulating towards a target.
    Render,
}

/// A render in progress: what it is aiming for and whether it got there.
struct RenderJob {
    /// Display-space RMS error to stop at, in sRGB units. The default is one
    /// 8-bit code value: past that the average pixel cannot move in anything
    /// the image is ever displayed or written as. It also lands near the 512
    /// samples the export default already uses.
    target: f32,
    /// A ceiling in case the target is unreachable -- a scene with a firefly in
    /// it may never converge, and a render left overnight should still stop.
    max_samples: u32,
    started: Instant,
    finished: bool,
    auto_save: bool,
}

impl Default for RenderJob {
    fn default() -> Self {
        Self {
            target: 1.0 / 255.0,
            max_samples: 4096,
            started: Instant::now(),
            finished: false,
            auto_save: false,
        }
    }
}

/// Everything downstream of a bake.
///
/// A struct rather than a scattering of `Option`s because a world swap has to
/// replace all of it at once. `last_knobs`/`last_post` in particular must come
/// back as `None`: the upload in [`State::render`] only fires on a change, so a
/// carried-over copy would leave the new renderer's zeroed knob buffer unwritten
/// and the first frame would trace against nothing.
struct Scene {
    renderer: Renderer,
    camera: Camera,
    map: crate::map::MapView,
    last_knobs: Option<GpuKnobs>,
    last_post: Option<GpuPost>,

    mode: Mode,
    /// When the camera was last driven, if it ever has been. A wall clock
    /// rather than anything read back out of the knobs: see [`Quality::apply`].
    last_camera_input: Option<Instant>,
    render: RenderJob,

    world: Option<WorldRef>,
    /// Set by the UI, performed after the frame is submitted.
    pending_export: Option<PathBuf>,
}

struct State {
    window: Arc<Window>,
    gpu: Gpu,
    egui_ctx: egui::Context,
    egui_state: egui_winit::State,
    egui_renderer: egui_wgpu::Renderer,

    boot: Boot,
    launcher: crate::launcher::Launcher,
    /// At most one. Two bakes at once would each allocate a dense grid of up to
    /// a couple of gigabytes, which is how a machine starts swapping rather than
    /// rendering.
    job: Option<crate::job::Job<Baked>>,
    /// Unpacking an archive. Separate from `job` because it is what produces a
    /// world to bake, so refusing it while a bake runs would be a deadlock of
    /// the user's patience rather than of anything real.
    import: Option<crate::job::Job<PathBuf>>,
    /// Surveying a save into a map of the whole world. Its own slot for the same
    /// reason as `import`: it is what makes choosing a bake window possible, so
    /// blocking it behind a bake would be backwards.
    survey: Option<crate::job::Job<(PathBuf, mcbake::survey::SurveyMap)>>,
    /// A running `mcrender pregen`. A child process rather than a thread, polled on
    /// the UI thread because tailing a log file once a second is not work.
    pregen: Option<crate::pregen::Run>,
    /// Absent until a world has been baked.
    scene: Option<Scene>,

    /// Session-level, not per-scene: a look is worth keeping when the world
    /// under it changes, which is most of the point of being able to swap.
    preset: Preset,
    quality: Quality,

    timer: Option<GpuTimer>,
    last_frame: Instant,
    frame_ms: f32,

    /// Names typed into the save boxes.
    look_name: String,
    cam_name: String,
    shot_name: String,
    /// Cached directory listings; a `read_dir` per frame would be silly.
    looks: Vec<(String, preset::Source)>,
    cams: Vec<(String, preset::Source)>,
    listed_at: Instant,
    /// What the last save, load or export came to, and whether it failed.
    notice: Result<String, String>,
}

impl App {
    pub fn new(boot: Boot, init: Option<ViewerInit>) -> Self {
        Self { boot: Some(boot), init, state: None }
    }

    pub fn run(mut self) -> Result<()> {
        let event_loop = EventLoop::new()?;
        event_loop.set_control_flow(ControlFlow::Poll);
        event_loop.run_app(&mut self)?;
        Ok(())
    }
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_some() {
            return;
        }
        // Starting with nothing baked is the launcher, not an error.
        let Some(boot) = self.boot.take() else { return };
        match State::new(event_loop, boot, self.init.take()) {
            Ok(s) => self.state = Some(s),
            Err(e) => {
                eprintln!("failed to start: {e:#}");
                event_loop.exit();
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else { return };
        state.window_event(event_loop, event);
    }

    fn device_event(&mut self, _el: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        let Some(scene) = self.state.as_mut().and_then(|s| s.scene.as_mut()) else { return };
        if scene.mode != Mode::Preview {
            return;
        }
        if let DeviceEvent::MouseMotion { delta } = event {
            if scene.camera.mouse_delta(delta.0 as f32, delta.1 as f32) {
                scene.last_camera_input = Some(Instant::now());
            }
        }
    }

    fn about_to_wait(&mut self, _event_loop: &ActiveEventLoop) {
        if let Some(state) = self.state.as_ref() {
            state.window.request_redraw();
        }
    }
}

impl State {
    fn new(event_loop: &ActiveEventLoop, boot: Boot, init: Option<ViewerInit>) -> Result<Self> {
        // Not larger than the screen, which 1600x900 is on a laptop once Windows
        // has scaled it by 150%: the bottom of the window would start off it.
        let mut size = winit::dpi::LogicalSize::new(1600.0, 900.0);
        if let Some(m) = event_loop.primary_monitor() {
            let screen = m.size().to_logical::<f64>(m.scale_factor());
            if screen.width > 0.0 && screen.height > 0.0 {
                size.width = (screen.width * 0.9).min(size.width);
                size.height = (screen.height * 0.85).min(size.height);
            }
        }
        let attrs = Window::default_attributes().with_title("McRender").with_inner_size(size);
        let window = Arc::new(event_loop.create_window(attrs)?);

        let gpu = pollster::block_on(Gpu::new(window.clone()))?;
        let size = window.inner_size();
        gpu.configure_surface(size.width, size.height);

        let egui_ctx = egui::Context::default();
        let egui_state = egui_winit::State::new(
            egui_ctx.clone(),
            egui::ViewportId::ROOT,
            &window,
            Some(window.scale_factor() as f32),
            None,
            None,
        );
        let egui_renderer = egui_wgpu::Renderer::new(
            &gpu.device,
            gpu.surface_format,
            egui_wgpu::RendererOptions::default(),
        );

        let timer = gpu.timestamps.then(|| GpuTimer::new(&gpu.device, &gpu.queue));

        let preset = init.as_ref().map(|i| i.preset).unwrap_or_default();
        let mut state = Self {
            window,
            gpu,
            egui_ctx,
            egui_state,
            egui_renderer,
            timer,
            // Opens on the launcher when nothing was baked, and stays out of the
            // way when the command line already said which world it wanted.
            launcher: crate::launcher::Launcher::new(&boot, init.is_none()),
            boot,
            job: None,
            import: None,
            survey: None,
            pregen: None,
            scene: None,
            preset,
            quality: Quality::default(),
            last_frame: Instant::now(),
            frame_ms: 0.0,
            look_name: "look".into(),
            cam_name: "cam".into(),
            shot_name: "renders/shot.png".into(),
            looks: preset::list_json(LOOKS_DIR),
            cams: preset::list_json(CAMS_DIR),
            listed_at: Instant::now(),
            notice: Ok(String::new()),
        };

        if let Some(init) = init {
            state.swap_scene(init)?;
        }
        Ok(state)
    }

    /// Replace whatever world is loaded with a freshly baked one.
    ///
    /// The old scene is dropped *before* the new renderer is built. Its buffers
    /// are hundreds of MiB -- brick pool, atlas, tint -- and building alongside
    /// would need both resident at once; the explicit poll is what makes the
    /// release actually happen, since wgpu defers destruction until the GPU is
    /// done with the resource.
    fn swap_scene(&mut self, init: ViewerInit) -> Result<()> {
        let assets = self.assets()?;

        self.scene = None;
        self.gpu
            .device
            .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;

        let size = self.window.inner_size();
        let renderer = Renderer::new(
            &self.gpu,
            self.boot.shader_dir.as_deref(),
            size.width,
            size.height,
            &init.volume,
            &assets,
            &init.horizon,
        )?;

        let mut camera = Camera::new(Vec3::ZERO);
        init.camera.apply(&mut camera);

        self.preset = init.preset;
        self.scene = Some(Scene {
            renderer,
            camera,
            map: crate::map::MapView::new(init.map, &assets),
            last_knobs: None,
            last_post: None,
            mode: Mode::Preview,
            last_camera_input: None,
            render: RenderJob::default(),
            world: init.world,
            pending_export: None,
        });
        Ok(())
    }

    /// The compiled asset table, compiling it if this is the first world.
    ///
    /// Held rather than reloaded across a swap: the table is world-independent --
    /// one serves every save at the same version and frame -- and `Assets::load`
    /// memoises nothing, so a second call re-reads 5,295 files and re-decodes
    /// 1,269 PNGs for a byte-identical result.
    fn assets(&mut self) -> Result<Arc<mcassets::Assets>> {
        if let Some(a) = &self.boot.assets {
            return Ok(Arc::clone(a));
        }
        let a = Arc::new(mcassets::Assets::load(
            &self.boot.asset_cache,
            &self.boot.mc_version,
            self.boot.client_jar.as_deref(),
            self.boot.tex_frame,
        )?);
        a.report();
        self.boot.assets = Some(Arc::clone(&a));
        Ok(a)
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, event: WindowEvent) {
        // egui gets first refusal on input; only unconsumed events drive the camera.
        let response = self.egui_state.on_window_event(&self.window, &event);
        let egui_wants = response.consumed;

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            // Windows reports a minimised window as one of no size. Following it
            // there would throw away the accumulated image, and an export would
            // be a single pixel.
            WindowEvent::Resized(size) if size.width == 0 || size.height == 0 => {}
            WindowEvent::Resized(size) => {
                self.gpu.configure_surface(size.width, size.height);
                if let Some(scene) = self.scene.as_mut() {
                    scene.renderer.resize(&self.gpu, size.width, size.height);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                let previewing =
                    self.scene.as_ref().is_some_and(|s| s.mode == Mode::Preview);
                if button == MouseButton::Right && !egui_wants && previewing {
                    let scene = self.scene.as_mut().expect("previewing implies a scene");
                    scene.camera.looking = state == ElementState::Pressed;
                    let _ = self.window.set_cursor_grab(if scene.camera.looking {
                        winit::window::CursorGrabMode::Confined
                    } else {
                        winit::window::CursorGrabMode::None
                    });
                    self.window.set_cursor_visible(!scene.camera.looking);
                }
            }
            WindowEvent::KeyboardInput { event, .. } => {
                let PhysicalKey::Code(code) = event.physical_key else { return };
                let pressed = event.state == ElementState::Pressed;
                let struck = pressed && !event.repeat;

                if code == KeyCode::Escape && pressed {
                    // Escape closes the topmost thing rather than the program:
                    // inside a render it leaves the render, with the launcher up
                    // it closes the launcher, and only with nothing over the
                    // image does it quit.
                    match self.scene.as_ref().map(|s| s.mode) {
                        Some(Mode::Render) => self.set_mode(Mode::Preview),
                        _ if self.launcher.open && self.scene.is_some() => {
                            self.launcher.open = false
                        }
                        _ => event_loop.exit(),
                    }
                }
                if egui_wants {
                    return;
                }
                if code == KeyCode::KeyL && struck {
                    self.launcher.open = !self.launcher.open;
                    return;
                }
                let Some(mode) = self.scene.as_ref().map(|s| s.mode) else { return };
                if code == KeyCode::F12 && struck {
                    self.set_mode(match mode {
                        Mode::Preview => Mode::Render,
                        Mode::Render => Mode::Preview,
                    });
                    return;
                }
                let scene = self.scene.as_mut().expect("checked just above");
                if code == KeyCode::KeyM && struck {
                    scene.map.open = !scene.map.open;
                }
                // Render mode swallows movement: a stray keypress must not be
                // able to discard an accumulation that took minutes to build.
                if mode == Mode::Preview {
                    scene.camera.key(code, pressed);
                }
            }
            WindowEvent::RedrawRequested => {
                if let Err(e) = self.render() {
                    eprintln!("frame error: {e:#}");
                }
            }
            _ => {}
        }
    }

    /// Switching mode changes which settings the trace pass is handed, and the
    /// knob comparison in [`Self::render`] picks that up on its own. Entering
    /// deliberately does not force an invalidate: if the camera was already
    /// still at full quality the knobs are bit-identical, and what has
    /// accumulated is already samples of exactly this image.
    fn set_mode(&mut self, mode: Mode) {
        let Some(scene) = self.scene.as_mut() else { return };
        if scene.mode == mode {
            return;
        }
        scene.mode = mode;
        scene.camera.release_all();
        if scene.camera.looking {
            scene.camera.looking = false;
            let _ = self.window.set_cursor_grab(winit::window::CursorGrabMode::None);
            self.window.set_cursor_visible(true);
        }
        if mode == Mode::Render {
            scene.render.started = Instant::now();
            scene.render.finished = false;
        }
    }

    fn provenance(&self, scene: &Scene) -> Provenance {
        Provenance {
            tool: concat!("mcrender ", env!("CARGO_PKG_VERSION")).into(),
            mc_version: self.boot.mc_version.clone(),
            resolution: [scene.renderer.width, scene.renderer.height],
            samples: scene.renderer.samples(),
            camera: Bookmark::of(&scene.camera),
            preset: self.preset,
            world: scene.world.clone(),
            generated: None,
        }
    }

    fn render(&mut self) -> Result<()> {
        let size = self.window.inner_size();
        if size.width == 0 || size.height == 0 {
            // Minimised: there is no surface to acquire a frame from, and nothing
            // else to wait on, so do not spin.
            std::thread::sleep(Duration::from_millis(50));
            return Ok(());
        }
        let now = Instant::now();
        let dt = (now - self.last_frame).as_secs_f32().min(0.1);
        self.last_frame = now;
        self.frame_ms = self.frame_ms * 0.9 + dt * 1000.0 * 0.1;

        let mut post_changed = false;
        if let Some(scene) = self.scene.as_mut() {
            scene.renderer.reload_if_dirty(&self.gpu);
            if scene.mode == Mode::Preview && scene.camera.update(dt) {
                scene.last_camera_input = Some(now);
            }

            // Render mode is always the preset as written, which is what makes
            // what is on screen the same image `shoot` would write.
            let moving =
                scene.last_camera_input.is_some_and(|t| t.elapsed() < MOVE_HOLD);
            let settings = match scene.mode {
                Mode::Render => self.preset.settings,
                Mode::Preview => self.quality.apply(&self.preset.settings, moving),
            };
            let knobs = settings.to_gpu(&scene.camera, scene.renderer.height);
            // One equality comparison against last frame, not a dirty-flag maze.
            if scene.last_knobs.as_ref() != Some(&knobs) {
                scene.last_knobs = Some(knobs);
                scene.renderer.upload_knobs(&self.gpu, &knobs)?;
                scene.renderer.invalidate();
            }
            scene.renderer.follow_lights(&self.gpu, &knobs);
            let post = self.preset.post.to_gpu(self.preset.settings.debug_mode);
            post_changed = scene.last_post.as_ref() != Some(&post);
            if post_changed {
                scene.last_post = Some(post);
                // Deliberately no invalidate: the whole reason post is a
                // separate struct is that re-grading must not cost the
                // accumulated samples.
                scene.renderer.upload_post(&self.gpu, &post)?;
            }
            // A knob, a shader edit or a resize all abandon the accumulation,
            // and all three arrive here as one flag: a render that had stopped
            // is unfinished again, whichever of them it was.
            if scene.renderer.stale() {
                scene.render.finished = false;
            }
        }

        use wgpu::CurrentSurfaceTexture as Cst;
        let Some(surface) = self.gpu.surface.as_ref() else { return Ok(()) };
        let frame = match surface.get_current_texture() {
            Cst::Success(f) | Cst::Suboptimal(f) => f,
            Cst::Outdated | Cst::Lost => {
                let s = self.window.inner_size();
                self.gpu.configure_surface(s.width, s.height);
                return Ok(());
            }
            // Occluded or timed out: skip the frame rather than stall the loop.
            Cst::Timeout | Cst::Occluded => return Ok(()),
            other => anyhow::bail!("surface acquire failed: {other:?}"),
        };
        let view = frame.texture.create_view(&Default::default());

        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("frame") });

        // A converged render issues no trace at all. Only the grade is still
        // live, and only when it actually moved -- so the passes that cost
        // 18-33 ms stop, while the swapchain and the UI keep running.
        let mut measured = false;
        if let Some(scene) = self.scene.as_mut() {
            if scene.mode == Mode::Render && scene.render.finished {
                if post_changed {
                    scene.renderer.regrade_passes(&mut encoder);
                }
            } else {
                let samples = match self.timer.as_mut() {
                    Some(t) => {
                        let writes = t.writes();
                        let n = scene.renderer.frame_passes(&mut encoder, Some(writes));
                        t.resolve(&mut encoder);
                        n
                    }
                    None => scene.renderer.frame_passes(&mut encoder, None),
                };
                if scene.mode == Mode::Render && samples % STATS_EVERY == 0 {
                    scene.renderer.stats_pass(&mut encoder);
                    measured = true;
                }
            }
            scene.renderer.blit_pass(&mut encoder, &view);
        }
        self.draw_ui(&mut encoder, &view)?;

        self.gpu.queue.submit([encoder.finish()]);
        if let Some(t) = self.timer.as_ref() {
            t.after_submit();
        }
        if measured {
            if let Some(scene) = self.scene.as_ref() {
                scene.renderer.meter.after_submit();
            }
        }
        self.check_converged();
        self.window.pre_present_notify();
        frame.present();
        self.flush_export();
        Ok(())
    }

    /// Has this render stopped buying anything?
    fn check_converged(&mut self) {
        let shot_name = self.shot_name.clone();
        let Some(scene) = self.scene.as_mut() else { return };
        if scene.mode != Mode::Render || scene.render.finished {
            return;
        }
        // The estimate's own sample count, not the renderer's: the readback
        // lands a frame or two late, and a stale error paired with a fresh
        // count would call the render done early.
        let converged = scene.renderer.meter.latest.is_some_and(|e| {
            e.samples >= convergence::MIN_SAMPLES && e.rmse <= scene.render.target
        });
        if !converged && scene.renderer.samples() < scene.render.max_samples {
            return;
        }
        scene.render.finished = true;
        if scene.render.auto_save {
            scene.pending_export = Some(shot_path(&shot_name));
        }
    }

    /// Draw the launcher, start what it asked for, and land what has finished.
    fn run_launcher(&mut self, ctx: &egui::Context) {
        self.collect_job();
        self.collect_import();
        self.collect_survey();
        self.collect_pregen();

        let busy = self.job.as_ref().is_some_and(|j| j.live());
        let req = self.launcher.ui(ctx, self.job.as_ref(), self.pregen.as_ref());
        if self.launcher.cancel {
            if let Some(job) = self.job.as_mut() {
                job.cancel();
            }
        }
        if self.launcher.stop_pregen {
            if let Some(run) = self.pregen.as_mut() {
                run.stop();
            }
        }

        // A zip has to be unpacked before it is a world, and a large one takes
        // long enough that it belongs beside the bake rather than in a frame.
        if let Some(archive) = self.launcher.pending_import.take() {
            if !busy {
                let worlds_dir = self.boot.worlds_dir.clone();
                let name = archive.display().to_string();
                self.import = Some(crate::job::Job::spawn(name, move |sink| {
                    crate::import::accept(&archive, &worlds_dir, Some(sink))
                }));
            }
        }

        let Some(req) = req else { return };
        if busy {
            return;
        }

        // Compiling the tables is itself multi-second work -- and on a cold
        // cache it unpacks thousands of files first -- so it happens on the
        // worker beside the bake rather than stalling the frame that asked
        // for it.
        let assets = self.boot.assets.clone();
        let (cache, version, frame) = (
            self.boot.asset_cache.clone(),
            self.boot.mc_version.clone(),
            self.boot.tex_frame,
        );
        let save = req.save.to_string_lossy().into_owned();
        let preset = self.preset;
        if let Some(jar) = self.launcher.client_jar.take() {
            self.boot.client_jar = Some(jar);
        }
        let client_jar = self.boot.client_jar.clone();

        self.launcher.status = String::new();
        self.job = Some(crate::job::Job::spawn(save.clone(), move |sink| {
            let assets = match assets {
                Some(a) => a,
                None => {
                    sink.at("compiling asset tables", None);
                    let a = Arc::new(mcassets::Assets::load(
                        &cache,
                        &version,
                        client_jar.as_deref(),
                        frame,
                    )?);
                    a.report();
                    a
                }
            };
            let prep = crate::prepare::prepare_with(
                &save,
                req.center,
                req.extent,
                req.y,
                req.horizon_extent,
                req.horizon_cell,
                &cache,
                &assets,
                Some(sink),
            )?;
            Ok(Baked {
                assets,
                report: bake_report(&prep.stats),
                init: ViewerInit {
                    volume: prep.vol,
                    map: prep.map,
                    horizon: prep.horizon,
                    // Above the highest voxel at the window's centre, as `view`
                    // does when no bookmark was named.
                    camera: Bookmark { pos: prep.camera, ..Bookmark::default() },
                    // The look survives the swap; only the world under it changed.
                    preset,
                    world: Some(crate::prepare::world_ref(
                        &save,
                        req.center,
                        req.extent,
                        req.y,
                        req.horizon_extent,
                        prep.region_hash,
                    )),
                },
            })
        }));
    }

    /// Start a generation run if one was asked for, and follow it while it runs.
    fn collect_pregen(&mut self) {
        if let Some(req) = self.launcher.pending_pregen.take() {
            if self.pregen.is_none() {
                let dir = req.outdir.clone();
                match crate::pregen::Run::spawn(&req, self.launcher.eula_accepted) {
                    Ok(run) => {
                        self.launcher.status = format!("generating into {}", dir.display());
                        self.pregen = Some(run);
                    }
                    Err(e) => self.launcher.status = format!("{e:#}"),
                }
            }
        }

        let Some(run) = self.pregen.as_mut() else { return };
        if run.poll() {
            return;
        }
        // The command has exited. Whether it finished or failed, the world
        // directory is worth re-listing: a partial run still leaves regions.
        let dir = run.outdir.clone();
        self.launcher.status = match run.finished {
            Some((chunks, took)) => format!(
                "generated {chunks} chunks in {}",
                crate::convergence::human(took)
            ),
            None => format!(
                "{}\n(the whole transcript is in {})",
                run.error().unwrap_or_else(|| "generation stopped early".into()),
                dir.join("pregen.out").display()
            ),
        };
        self.pregen = None;
        self.launcher.rescan();
        self.launcher.select(&dir);
    }

    /// Start a survey if one was asked for, and land it when it finishes.
    ///
    /// Cached on disk keyed on the region files' identity, because a survey of a
    /// large save reads every region file once and the workflow is to look, pick
    /// a window, bake, come back and pick another.
    fn collect_survey(&mut self) {
        if let Some(save) = self.launcher.pending_survey.take() {
            if self.survey.is_none() {
                let cache = self.boot.asset_cache.join("survey");
                let label = save.display().to_string();
                self.survey = Some(crate::job::Job::spawn(label, move |sink| {
                    let file = mcbake::survey::cache_key(&save)
                        .ok()
                        .map(|k| cache.join(format!("{k:016x}.bin")));
                    if let Some(map) = file.as_deref().and_then(mcbake::survey::load_cached) {
                        return Ok((save, map));
                    }
                    let reporter = crate::job::BakeReporter(sink);
                    let map = mcbake::survey::survey(
                        &save,
                        &mcbake::BakeOptions { sink: Some(&reporter), census: false },
                    )?;
                    if let Some(file) = &file {
                        if let Err(e) = mcbake::survey::save_cached(&map, file) {
                            eprintln!("survey: could not cache ({e:#})");
                        }
                    }
                    Ok((save, map))
                }));
            }
        }

        let Some(job) = self.survey.as_mut() else { return };
        job.poll();
        let Some(result) = job.take() else { return };
        match result {
            Ok((save, map)) => {
                self.launcher.status =
                    format!("surveyed {} chunks", map.resolved());
                self.launcher.surveyed(save, map);
            }
            Err(e) => self.launcher.status = format!("{e:#}"),
        }
        self.survey = None;
    }

    /// Drain the unpacker and register whatever came out of the archive.
    fn collect_import(&mut self) {
        let Some(job) = self.import.as_mut() else { return };
        job.poll();
        let Some(result) = job.take() else { return };
        match result {
            Ok(dir) => {
                self.launcher.status = format!("imported {}", dir.display());
                self.launcher.imported(dir);
            }
            Err(e) => self.launcher.status = format!("{e:#}"),
        }
        self.import = None;
    }

    /// Drain the worker and, when it has finished, put its world on screen.
    fn collect_job(&mut self) {
        let Some(job) = self.job.as_mut() else { return };
        job.poll();
        let Some(result) = job.take() else { return };
        let label = job.label.clone();

        self.launcher.status = match result {
            Ok(baked) => {
                // Kept for the next swap: one table serves every world at this
                // version, and reloading it is 5,295 file reads for the same
                // bytes.
                self.boot.assets = Some(baked.assets);
                let report = baked.report;
                match self.swap_scene(baked.init) {
                    Ok(()) => {
                        // Stay open when the bake has something to say -- holes
                        // in a world are worth reading before looking at it.
                        self.launcher.open = !report.is_empty();
                        self.launcher.report = report;
                        format!("loaded {label}")
                    }
                    Err(e) => format!("{e:#}"),
                }
            }
            Err(e) => format!("{e:#}"),
        };
        self.job = None;
    }

    fn refresh_lists(&mut self) {
        self.looks = preset::list_json(LOOKS_DIR);
        self.cams = preset::list_json(CAMS_DIR);
        self.listed_at = Instant::now();
    }

    fn draw_ui(&mut self, encoder: &mut wgpu::CommandEncoder, view: &wgpu::TextureView) -> Result<()> {
        if self.listed_at.elapsed() > Duration::from_secs(2) {
            self.refresh_lists();
        }

        let input = self.egui_state.take_egui_input(&self.window);
        self.egui_ctx.begin_pass(input);

        // Context is an Arc internally, so cloning it lets the closures borrow
        // the other fields of `self` disjointly.
        let ctx = self.egui_ctx.clone();
        let had_scene = self.scene.is_some();

        self.run_launcher(&ctx);
        let acts = self.main_window(&ctx);
        self.render_window(&ctx);
        self.handle_actions(acts);

        let output = self.egui_ctx.end_pass();

        self.egui_state
            .handle_platform_output(&self.window, output.platform_output);

        let tris = self
            .egui_ctx
            .tessellate(output.shapes, output.pixels_per_point);
        for (id, delta) in &output.textures_delta.set {
            self.egui_renderer
                .update_texture(&self.gpu.device, &self.gpu.queue, *id, delta);
        }
        let size = self.window.inner_size();
        let desc = egui_wgpu::ScreenDescriptor {
            size_in_pixels: [size.width, size.height],
            pixels_per_point: output.pixels_per_point,
        };
        self.egui_renderer.update_buffers(
            &self.gpu.device,
            &self.gpu.queue,
            encoder,
            &tris,
            &desc,
        );

        {
            let pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("egui"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        // With no scene there was no blit, so nothing has
                        // written the surface this frame and loading it would
                        // show whatever the swapchain last held.
                        load: if had_scene {
                            wgpu::LoadOp::Load
                        } else {
                            wgpu::LoadOp::Clear(BACKDROP)
                        },
                        store: wgpu::StoreOp::Store,
                    },
                })],
                ..Default::default()
            });
            self.egui_renderer
                .render(&mut pass.forget_lifetime(), &tris, &desc);
        }

        for id in &output.textures_delta.free {
            self.egui_renderer.free_texture(id);
        }
        Ok(())
    }

    /// The knobs panel. Every control in it acts on a loaded world, so with none
    /// loaded there is nothing here to draw and the launcher has the screen.
    fn main_window(&mut self, ctx: &egui::Context) -> Actions {
        let Self {
            scene,
            preset,
            quality,
            looks,
            cams,
            notice,
            look_name,
            cam_name,
            shot_name,
            launcher,
            timer,
            frame_ms,
            ..
        } = self;
        let Some(scene) = scene.as_mut() else { return Actions::default() };

        let frame_ms = *frame_ms;
        let samples = scene.renderer.samples();
        let shader_err = scene.renderer.shaders.last_error.clone();
        let (w, h) = (scene.renderer.width, scene.renderer.height);
        let vram = scene.renderer.vram_bytes as f64 / (1024.0 * 1024.0);
        let stopped = scene.mode == Mode::Render && scene.render.finished;
        let gpu_line = timer.as_ref().map(|t| {
            // Nothing resolves the timer while the trace is not being issued,
            // so its last reading would otherwise sit in the HUD looking like
            // work that is still happening.
            if stopped {
                return "gpu trace idle — nothing left to sample".to_string();
            }
            format!(
                "gpu trace {:.2} ms   {:.0} Mrays/s primary",
                t.trace_ms,
                t.mrays_per_sec(w as u64 * h as u64)
            )
        });

        // Actions the closure records and the caller performs: doing file IO
        // inside the egui closure would need `self` borrowed twice.
        let mut save_look = false;
        let mut save_cam = false;
        let mut export = false;
        let mut toggle_render = false;
        let mut load_look: Option<preset::Source> = None;
        let mut load_cam: Option<preset::Source> = None;
        let in_render = scene.mode == Mode::Render;

        {
            let s = &mut preset.settings;
            let p = &mut preset.post;
            let camera = &mut scene.camera;
            let looks = &*looks;
            let cams = &*cams;
            let map_open = &mut scene.map.open;
            let launcher_open = &mut launcher.open;

            egui::Window::new("McRender")
                .default_width(330.0)
                .show(ctx, |ui| scroll_to_fit(ui, |ui| {
                    ui.label(format!(
                        "cpu {:.1} ms ({:.0} fps)   {w}x{h}   {vram:.0} MiB",
                        frame_ms,
                        1000.0 / frame_ms.max(0.001),
                    ));
                    if let Some(g) = &gpu_line {
                        ui.label(g);
                    }
                    ui.horizontal(|ui| {
                        ui.label(
                            egui::RichText::new(format!("{samples} samples"))
                                .color(egui::Color32::from_rgb(140, 200, 140)),
                        );
                        ui.with_layout(
                            egui::Layout::right_to_left(egui::Align::Center),
                            |ui| {
                                ui.toggle_value(launcher_open, "world (L)");
                                ui.toggle_value(map_open, "map (M)");
                                toggle_render = ui
                                    .selectable_label(in_render, "render (F12)")
                                    .clicked();
                            },
                        );
                    });
                    ui.horizontal(|ui| {
                        ui.add_enabled_ui(!in_render, |ui| {
                            ui.label("preview");
                            for q in Quality::ALL {
                                ui.selectable_value(quality, q, q.label());
                            }
                        });
                        if in_render {
                            ui.label(
                                egui::RichText::new("full preset")
                                    .color(egui::Color32::from_rgb(200, 180, 120)),
                            );
                        }
                    });
                    ui.separator();

                    egui::CollapsingHeader::new("Camera")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.add(egui::Slider::new(&mut s.fov_deg, 10.0..=110.0).text("fov"));
                            ui.add(
                                egui::Slider::new(&mut s.max_dist, 128.0..=4096.0)
                                    .text("render distance"),
                            );
                            ui.add(egui::Slider::new(&mut camera.speed, 1.0..=200.0).text("fly speed"));
                            // Only ever an off switch: the ring is baked, so
                            // there is nothing to turn on if none was asked for.
                            ui.checkbox(&mut s.horizon_enabled, "horizon terrain");
                            ui.checkbox(&mut s.dof_enabled, "depth of field");
                            ui.add_enabled(
                                s.dof_enabled,
                                egui::Slider::new(&mut s.dof_aperture, 0.01..=8.0)
                                    .logarithmic(true)
                                    .text("aperture"),
                            );
                            ui.add_enabled(
                                s.dof_enabled,
                                egui::Slider::new(&mut s.dof_focus, 1.0..=2000.0)
                                    .logarithmic(true)
                                    .text("focus distance"),
                            );
                            ui.label(format!(
                                "pos  {:.0}, {:.0}, {:.0}    yaw {:.0}  pitch {:.0}",
                                camera.pos.x,
                                camera.pos.y,
                                camera.pos.z,
                                camera.yaw.to_degrees(),
                                camera.pitch.to_degrees(),
                            ));
                        });

                    egui::CollapsingHeader::new("Sun & sky")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.add(
                                egui::Slider::new(&mut s.sun_elevation_deg, -10.0..=90.0)
                                    .text("elevation"),
                            );
                            ui.add(
                                egui::Slider::new(&mut s.sun_azimuth_deg, 0.0..=360.0).text("azimuth"),
                            );
                            ui.add(
                                egui::Slider::new(&mut s.sun_intensity, 0.0..=10.0).text("intensity"),
                            );
                            ui.add(
                                egui::Slider::new(&mut s.sun_angular_deg, 0.1..=20.0)
                                    .logarithmic(true)
                                    .text("angular diameter"),
                            );
                            ui.add(
                                egui::Slider::new(&mut s.sun_specular_deg, 0.5..=45.0)
                                    .logarithmic(true)
                                    .text("specular diameter"),
                            );
                            ui.add(
                                egui::Slider::new(&mut s.sun_temperature_k, 1800.0..=12000.0)
                                    .text("colour temperature K"),
                            );
                            ui.add(
                                egui::Slider::new(&mut s.turbidity, 2.0..=12.0).text("turbidity"),
                            );
                            ui.add(
                                egui::Slider::new(&mut s.sky_intensity, 0.0..=4.0).text("sky intensity"),
                            );
                            ui.add(
                                egui::Slider::new(&mut s.gi_bounces, 0..=4)
                                    .text("GI bounces (0 = fast preview)"),
                            );
                            ui.horizontal(|ui| {
                                ui.color_edit_button_rgb(&mut s.ground_albedo);
                                ui.label("ground albedo");
                            });
                        });

                    egui::CollapsingHeader::new("Fog").show(ui, |ui| {
                        ui.add(
                            egui::Slider::new(&mut s.fog_density, 0.0..=0.02)
                                .logarithmic(true)
                                .text("density"),
                        );
                        ui.add(
                            egui::Slider::new(&mut s.fog_height, 4.0..=600.0).text("scale height"),
                        );
                        ui.add(egui::Slider::new(&mut s.fog_base, -64.0..=320.0).text("base height"));
                        ui.add(egui::Slider::new(&mut s.fog_g, -0.9..=0.9).text("Mie g"));
                        ui.horizontal(|ui| {
                            ui.color_edit_button_rgb(&mut s.fog_tint);
                            ui.label("inscatter tint");
                        });
                        ui.checkbox(&mut s.volumetric_enabled, "shadowed fog lighting");
                        ui.add_enabled(
                            s.volumetric_enabled,
                            egui::Slider::new(&mut s.volumetric_intensity, 0.0..=4.0)
                                .text("sun shaft strength"),
                        );
                        ui.add_enabled(
                            s.volumetric_enabled,
                            egui::Slider::new(&mut s.volumetric_samples, 1..=8)
                                .text("shaft samples/frame"),
                        );
                    });

                    egui::CollapsingHeader::new("Clouds").show(ui, |ui| {
                        ui.add(egui::Slider::new(&mut s.cloud_coverage, 0.0..=1.0).text("coverage"));
                        ui.add(
                            egui::Slider::new(&mut s.cloud_density, 0.0..=0.4)
                                .logarithmic(true)
                                .text("density"),
                        );
                        ui.add(egui::Slider::new(&mut s.cloud_base, 100.0..=2000.0).text("altitude"));
                        ui.add(
                            egui::Slider::new(&mut s.cloud_thickness, 10.0..=800.0).text("thickness"),
                        );
                        ui.add(
                            egui::Slider::new(&mut s.cloud_scale, 40.0..=2000.0)
                                .logarithmic(true)
                                .text("feature size"),
                        );
                        ui.add(egui::Slider::new(&mut s.cloud_wind[0], -20.0..=20.0).text("wind x"));
                        ui.add(egui::Slider::new(&mut s.cloud_wind[1], -20.0..=20.0).text("wind z"));
                    });

                    egui::CollapsingHeader::new("Water").show(ui, |ui| {
                        ui.add(
                            egui::Slider::new(&mut s.wave_amplitude, 0.0..=1.0)
                                .text("wave amplitude"),
                        );
                        ui.add(
                            egui::Slider::new(&mut s.wave_scale, 1.0..=64.0)
                                .logarithmic(true)
                                .text("wave length"),
                        );
                        ui.add(
                            egui::Slider::new(&mut s.wave_phase, 0.0..=std::f32::consts::TAU).text("wave phase"),
                        );
                        ui.add(
                            egui::Slider::new(&mut s.water_clarity, 0.5..=64.0)
                                .logarithmic(true)
                                .text("clarity (m)"),
                        );
                    });

                    egui::CollapsingHeader::new("Materials & tint").show(ui, |ui| {
                        ui.add(egui::Slider::new(&mut s.tint_strength, 0.0..=1.5).text("biome tint"));
                        ui.add(
                            egui::Slider::new(&mut s.tint_saturation, 0.0..=2.0).text("tint saturation"),
                        );
                        ui.add(
                            egui::Slider::new(&mut s.alpha_cutoff, 0.05..=0.95)
                                .text("foliage alpha cutoff"),
                        );
                        ui.add(
                            egui::Slider::new(&mut s.leaf_transmission, 0.0..=1.0)
                                .text("leaf transmission"),
                        );
                        ui.add(egui::Slider::new(&mut s.lod_bias, -2.0..=4.0).text("texture LOD bias"));
                    });

                    egui::CollapsingHeader::new("Block lights").show(ui, |ui| {
                        ui.checkbox(&mut s.emissive_enabled, "emissive blocks cast light");
                        ui.add_enabled(
                            s.emissive_enabled,
                            egui::Slider::new(&mut s.emissive_intensity, 0.0..=8.0)
                                .logarithmic(true)
                                .text("strength"),
                        );
                    });

                    egui::CollapsingHeader::new("Post")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.small("free to move: these re-grade without losing samples");
                            ui.checkbox(&mut p.denoise, "denoise").on_hover_text(
                                "Smooths out the noise that is left. It can soften fine detail, \
                                 and does less the more samples there are.",
                            );
                            ui.add(egui::Slider::new(&mut p.exposure_ev, -8.0..=8.0).text("exposure EV"));
                            ui.add(
                                egui::Slider::new(&mut p.bloom_intensity, 0.0..=0.4).text("bloom"),
                            );
                            ui.add(
                                egui::Slider::new(&mut p.bloom_radius, 0.5..=4.0).text("bloom radius"),
                            );
                            ui.add(egui::Slider::new(&mut p.vignette, 0.0..=1.0).text("vignette"));
                            ui.add(egui::Slider::new(&mut p.agx_slope, 0.5..=2.0).text("AgX slope"));
                            ui.add(egui::Slider::new(&mut p.agx_offset, -0.2..=0.2).text("AgX offset"));
                            ui.add(egui::Slider::new(&mut p.agx_power, 0.5..=2.0).text("AgX power"));
                            ui.add(
                                egui::Slider::new(&mut p.agx_saturation, 0.0..=2.0).text("AgX saturation"),
                            );
                        });

                    egui::CollapsingHeader::new("Presets & bookmarks")
                        .default_open(true)
                        .show(ui, |ui| {
                            ui.horizontal(|ui| {
                                ui.add(egui::TextEdit::singleline(look_name).desired_width(140.0));
                                save_look = ui.button("save look").clicked();
                            });
                            ui.horizontal_wrapped(|ui| {
                                for (name, source) in looks {
                                    if ui.small_button(name).clicked() {
                                        load_look = Some(source.clone());
                                    }
                                }
                            });
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.add(egui::TextEdit::singleline(cam_name).desired_width(140.0));
                                save_cam = ui.button("save camera").clicked();
                            });
                            ui.horizontal_wrapped(|ui| {
                                for (name, source) in cams {
                                    if ui.small_button(name).clicked() {
                                        load_cam = Some(source.clone());
                                    }
                                }
                            });
                            ui.separator();
                            ui.horizontal(|ui| {
                                ui.add(egui::TextEdit::singleline(shot_name).desired_width(190.0));
                                export = ui.button("export PNG").clicked();
                            });
                            show_notice(ui, notice);
                        });

                    egui::CollapsingHeader::new("Debug").show(ui, |ui| {
                        for (i, name) in DEBUG_MODES.iter().enumerate() {
                            ui.radio_value(&mut s.debug_mode, i as u32, *name);
                        }
                    });

                    if let Some(err) = &shader_err {
                        ui.separator();
                        ui.colored_label(egui::Color32::from_rgb(255, 120, 120), "shader error");
                        egui::ScrollArea::vertical().max_height(220.0).show(ui, |ui| {
                            ui.monospace(err);
                        });
                    }

                    ui.separator();
                    ui.small("right-drag to look · WASD · space/ctrl · shift to boost · M map · L world · esc to quit");
                }));
        }

        if let Some(pos) = scene.map.ui(ctx, &scene.camera) {
            // Moving the camera is enough: the knob comparison in `render` sees
            // the new position and restarts accumulation on its own.
            scene.camera.pos = pos;
        }

        Actions { save_look, save_cam, export, toggle_render, load_look, load_cam }
    }

    /// The render panel. Closing it leaves render mode: the window being open
    /// and the mode being active are the same fact, not two that can disagree.
    fn render_window(&mut self, ctx: &egui::Context) {
        let Self { scene, shot_name, frame_ms, notice, .. } = self;
        let Some(scene) = scene.as_mut() else { return };
        if scene.mode != Mode::Render {
            return;
        }
        let est: Option<Estimate> = scene.renderer.meter.latest;
        let samples = scene.renderer.samples();
        let frame_ms = *frame_ms;
        let elapsed = convergence::human(scene.render.started.elapsed());
        let done = egui::Color32::from_rgb(140, 200, 140);

        let (mut open, mut save, mut stop) = (true, false, false);
        {
            let job = &mut scene.render;
            egui::Window::new("Render")
                .open(&mut open)
                .default_width(320.0)
                .show(ctx, |ui| {
                    ui.label(format!("{samples} samples · {elapsed} · {frame_ms:.1} ms/sample"));

                    match est {
                        None => {
                            ui.label(format!(
                                "measuring — no estimate under {} samples",
                                convergence::MIN_SAMPLES
                            ));
                        }
                        Some(e) => {
                            ui.label(format!(
                                "noise left   {:.3} % of full scale ({:.1} code values)",
                                e.rmse * 100.0,
                                e.rmse * 255.0
                            ));
                            // The RMS says how grainy the frame is on average;
                            // this says whether what is left is spread over the
                            // image or sitting in a handful of pixels.
                            ui.label(format!(
                                "still moving   {:.2} % of pixels",
                                e.noisy_frac * 100.0
                            ));
                            // Progress is in samples, not in error: error falls
                            // as 1/sqrt(N), so a bar driven by it would sit at
                            // half way after a quarter of the work.
                            let ratio = job.target / e.rmse.max(1e-9);
                            ui.add(
                                egui::ProgressBar::new((ratio * ratio).clamp(0.0, 1.0))
                                    .desired_height(6.0),
                            );
                        }
                    }

                    if job.finished {
                        ui.label(
                            egui::RichText::new("converged — the trace has stopped").color(done),
                        );
                    } else {
                        match est.and_then(|e| convergence::samples_remaining(&e, job.target)) {
                            Some(n) => ui.label(format!(
                                "~{n} samples left · ~{} remaining",
                                convergence::human(convergence::eta(n, frame_ms))
                            )),
                            None => ui.label("estimating…"),
                        };
                    }

                    ui.separator();
                    // Held as a fraction of full scale and shown in code
                    // values, which is the unit the number is meaningful in:
                    // below one, nothing an 8-bit image can show still changes.
                    let mut codes = job.target * 255.0;
                    if ui
                        .add(
                            egui::Slider::new(&mut codes, 0.1..=8.0)
                                .logarithmic(true)
                                .text("target noise (code values)"),
                        )
                        .changed()
                    {
                        job.target = codes / 255.0;
                    }
                    ui.add(
                        egui::Slider::new(&mut job.max_samples, 64..=16384)
                            .logarithmic(true)
                            .text("sample ceiling"),
                    );
                    ui.checkbox(&mut job.auto_save, "save PNG when finished");
                    ui.horizontal(|ui| {
                        ui.add(egui::TextEdit::singleline(shot_name).desired_width(190.0));
                        save = ui.button("save PNG").clicked();
                        if !job.finished {
                            stop = ui.button("stop here").clicked();
                        }
                    });
                    show_notice(ui, notice);
                    ui.small("esc or F12 to leave · the camera is frozen while rendering");
                });
        }

        if save {
            *notice = Ok(String::new());
            scene.pending_export = Some(shot_path(shot_name));
        }
        if stop {
            scene.render.finished = true;
        }
        // Tightening the target un-finishes a render that stopped at the old
        // one, the mirror of the rule in `check_converged`.
        if scene.render.finished
            && scene.renderer.samples() < scene.render.max_samples
            && est.is_some_and(|e| e.rmse > scene.render.target)
        {
            scene.render.finished = false;
        }
        if !open {
            self.set_mode(Mode::Preview);
        }
    }

    fn handle_actions(&mut self, acts: Actions) {
        fn say(r: Result<String>) -> Result<String, String> {
            r.map_err(|e| format!("{e:#}"))
        }
        // Cleared when a new action starts, not every frame: `export` defers its
        // message to `flush_export` a moment later, and the old one sitting
        // there in the meantime reads as that export's result.
        if acts.acted() {
            self.notice = Ok(String::new());
        }
        if acts.toggle_render {
            self.set_mode(match self.scene.as_ref().map(|s| s.mode) {
                Some(Mode::Preview) => Mode::Render,
                _ => Mode::Preview,
            });
        }
        let mut notice = None;

        if acts.save_look {
            let p = self.preset;
            notice = Some(say(preset::save_json(LOOKS_DIR, &self.look_name, &p)
                .map(|path| format!("saved {}", path.display()))));
            self.refresh_lists();
        }
        if acts.save_cam {
            if let Some(scene) = self.scene.as_ref() {
                let b = Bookmark::of(&scene.camera);
                notice = Some(say(preset::save_json(CAMS_DIR, &self.cam_name, &b)
                    .map(|path| format!("saved {}", path.display()))));
                self.refresh_lists();
            }
        }
        if let Some(source) = acts.load_look {
            notice = Some(say(preset::load_preset(&source).map(|p| {
                self.preset = p;
                format!("loaded {source}")
            })));
        }
        if let Some(source) = acts.load_cam {
            if let Some(scene) = self.scene.as_mut() {
                notice = Some(say(preset::load_json::<Bookmark>(&source).map(|b| {
                    b.apply(&mut scene.camera);
                    format!("loaded {source}")
                })));
            }
        }
        if acts.export {
            // Deferred, not done here: the UI is built before the frame's
            // encoder is submitted, so reading the post texture now would grab
            // the previous frame while stamping this frame's sample count into
            // the provenance.
            let shot = shot_path(&self.shot_name);
            if let Some(scene) = self.scene.as_mut() {
                scene.pending_export = Some(shot);
            }
        }

        if let Some(n) = notice {
            self.notice = n;
        }
    }

    /// Called once the frame that produced the image has actually been submitted.
    fn flush_export(&mut self) {
        let Some(scene) = self.scene.as_mut() else { return };
        let Some(path) = scene.pending_export.take() else { return };
        // Exports what is on screen, samples and all, rather than re-rendering:
        // the accumulated image is the one being judged.
        let scene = self.scene.as_ref().expect("checked just above");
        let prov = self.provenance(scene);
        self.notice = match crate::capture::save_png(&self.gpu, &scene.renderer, Some(&prov), &path)
        {
            Ok(()) => Ok(format!("wrote {} at {} spp", path.display(), prov.samples)),
            Err(e) => {
                eprintln!("export failed: {e:#}");
                Err(format!("not saved: {e:#}"))
            }
        };
    }
}

/// The file an export box names, spelled out in full: what is typed is relative
/// to wherever the program was started, and the message has to say where the
/// image went.
fn shot_path(typed: &str) -> PathBuf {
    let mut path = PathBuf::from(typed.trim());
    if path.file_name().is_some() && path.extension().is_none() {
        path.set_extension("png");
    }
    std::path::absolute(&path).unwrap_or(path)
}

fn show_notice(ui: &mut egui::Ui, notice: &Result<String, String>) {
    match notice {
        Ok(n) if n.is_empty() => {}
        Ok(n) => {
            ui.small(n);
        }
        Err(e) => {
            ui.colored_label(egui::Color32::from_rgb(255, 120, 120), e);
        }
    }
}

/// Lay out a panel that scrolls once it is taller than the screen.
///
/// The knobs are about 900 points tall and the export button is at the bottom of
/// them, which a laptop at the 150% scaling Windows defaults to cannot show.
pub fn scroll_to_fit<R>(ui: &mut egui::Ui, add: impl FnOnce(&mut egui::Ui) -> R) -> R {
    // A window's own default height is 420 points, so the most it may take has to
    // be said here: the screen, less a title bar and the window's margins.
    let most = ui.ctx().content_rect().height() - 60.0;
    egui::ScrollArea::vertical().min_scrolled_height(most).show(ui, add).inner
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_export_box_names_a_whole_path_to_a_png() {
        let cwd = std::env::current_dir().unwrap();
        assert_eq!(shot_path(" renders/shot.png "), cwd.join("renders/shot.png"));
        assert_eq!(shot_path("hero"), cwd.join("hero.png"));
        assert_eq!(shot_path("hero.PNG"), cwd.join("hero.PNG"));
    }

    /// Where a panel of `rows` lines ends up on a screen of `height` points.
    fn panel(height: f32, rows: usize, scrolls: bool) -> egui::Rect {
        let ctx = egui::Context::default();
        let mut rect = egui::Rect::NOTHING;
        // The first frames only measure.
        for _ in 0..5 {
            ctx.begin_pass(egui::RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, height),
                )),
                ..Default::default()
            });
            let body = |ui: &mut egui::Ui| {
                for i in 0..rows {
                    ui.label(format!("row {i}"));
                }
            };
            let shown = egui::Window::new("panel").show(&ctx, |ui| {
                if scrolls { scroll_to_fit(ui, body) } else { body(ui) }
            });
            rect = shown.expect("open").response.rect;
            let _ = ctx.end_pass();
        }
        rect
    }

    /// Off the bottom of the screen is where the export button was on a laptop:
    /// 1080 lines at 150% leave 720 points, less the title bar and the taskbar.
    #[test]
    fn a_long_panel_stays_on_a_short_screen_and_is_unchanged_on_a_tall_one() {
        assert!(panel(650.0, 45, false).bottom() > 800.0, "the problem has gone away by itself");
        assert!(panel(650.0, 45, true).bottom() <= 650.0);
        assert_eq!(panel(1080.0, 45, true), panel(1080.0, 45, false));
        assert_eq!(panel(650.0, 5, true), panel(650.0, 5, false));
    }
}
