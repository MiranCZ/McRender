mod app;
mod bloom;
mod denoise;
mod builtin;
mod capture;
mod camera;
mod convergence;
mod gpu;
mod import;
mod job;
mod knobs;
mod launcher;
mod lights;
mod map;
mod pregen;
mod quick;
mod prepare;
mod preset;
mod renderer;
mod scenic;
mod server;
mod shaders;
mod survey_view;
mod timing;

use anyhow::Result;
use clap::{Parser, Subcommand};
use knobs::Preset;
use prepare::{prepare, world_ref};
use preset::{Bookmark, Provenance};

const TOOL: &str = concat!("mcrender ", env!("CARGO_PKG_VERSION"));

#[derive(Parser)]
#[command(name = "mcrender", about = "A path tracer for Minecraft landscapes")]
struct Cli {
    /// No subcommand opens the launcher: pick the world and the window there
    /// instead of on the command line.
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

/// Flags shared by every command that needs the compiled asset tables.
#[derive(clap::Args, Clone)]
struct AssetArgs {
    /// Minecraft version to fetch textures, models and biomes from.
    #[arg(long, default_value = mcassets::DEFAULT_VERSION)]
    mc_version: String,
    /// Where the unpacked game files are cached.
    #[arg(long, default_value = "assets/generated")]
    asset_cache: String,
    /// Your Minecraft client jar, if it is not in a launcher's usual folder.
    /// Only read the first time.
    #[arg(long)]
    client_jar: Option<std::path::PathBuf>,
    /// Which frame of every animated texture to bake in.
    #[arg(long, default_value_t = 0)]
    tex_frame: u32,
}

impl AssetArgs {
    fn load(&self) -> Result<mcassets::Assets> {
        let a = mcassets::Assets::load(
            std::path::Path::new(&self.asset_cache),
            &self.mc_version,
            self.client_jar.as_deref(),
            self.tex_frame,
        )?;
        a.report();
        Ok(a)
    }
}

#[derive(Subcommand)]
enum Cmd {
    /// Unpack and compile the asset tables, then report what came out.
    Assets {
        #[command(flatten)]
        assets: AssetArgs,
    },
    /// Open the interactive viewer on a generated save.
    View {
        /// Save folder, or a directory `pregen` made (contains `world/`).
        save: String,
        /// Folder of .wgsl sources, reloaded when you edit them. Defaults to
        /// `shaders/` if there is one here, and to the built-in ones if not.
        #[arg(long)]
        shaders: Option<String>,
        /// Horizontal extent of the baked window, in blocks.
        #[arg(long, default_value_t = 512)]
        extent: u32,
        /// Blocks across the coarse heightfield that continues the world past
        /// the voxel window. 0 bakes none, and the world ends at the window.
        #[arg(long, default_value_t = 8192)]
        horizon_extent: u32,
        /// Blocks per horizon cell. Finer resolves the seam better and costs
        /// memory, not survey time.
        #[arg(long, default_value_t = 4)]
        horizon_cell: u32,
        /// Vertical slice to bake, as `min..max`.
        #[arg(long, allow_hyphen_values = true, default_value = "-64..200")]
        y: String,
        /// Window centre in world coordinates, `x,z`. Defaults to the origin.
        #[arg(long, allow_hyphen_values = true, default_value = "0,0")]
        center: String,
        /// Look to start from, as written by the viewer into `assets/looks/`.
        #[arg(long)]
        preset: Option<String>,
        /// Camera bookmark to start from, from `assets/cams/`. Sets position and
        /// direction, but not --center, which chooses the window to bake.
        #[arg(long)]
        cam: Option<String>,
        #[command(flatten)]
        assets: AssetArgs,
    },
    /// Time the trace pass headlessly, for comparing structural changes.
    Bench {
        save: String,
        #[arg(long, default_value = "1920x1080")]
        res: String,
        /// Folder of .wgsl sources. Defaults to `shaders/` if there is one here,
        /// and to the built-in ones if not.
        #[arg(long)]
        shaders: Option<String>,
        #[arg(long, default_value_t = 512)]
        extent: u32,
        /// Blocks across the coarse heightfield that continues the world past
        /// the voxel window. 0 bakes none, and the world ends at the window.
        #[arg(long, default_value_t = 8192)]
        horizon_extent: u32,
        /// Blocks per horizon cell. Finer resolves the seam better and costs
        /// memory, not survey time.
        #[arg(long, default_value_t = 4)]
        horizon_cell: u32,
        #[arg(long, allow_hyphen_values = true, default_value = "-64..200")]
        y: String,
        #[arg(long, allow_hyphen_values = true, default_value = "0,0")]
        center: String,
        #[arg(long, default_value_t = 24)]
        frames: u32,
        /// Look to measure, from `assets/looks/` or any path. Fog, shafts and
        /// bounce depth all cost, so a look is part of what is being timed.
        #[arg(long)]
        preset: Option<String>,
        /// Camera bookmark, from `assets/cams/`. One specific framing instead of
        /// the three-angle sweep -- the way to time a view that is hard to reach
        /// by yaw and pitch alone, such as one underground.
        #[arg(long)]
        cam: Option<String>,
        #[command(flatten)]
        assets: AssetArgs,
    },
    /// Render every block on a flat plane as a contact sheet.
    ///
    /// The only practical way to check model resolution, face assignment, shape
    /// classification and tint across ~1200 blocks. Needs no save: the grid is
    /// synthesised straight from the material table.
    Sheet {
        #[arg(long, default_value = "renders/sheet.png")]
        out: String,
        #[arg(long, default_value = "2048x2048")]
        res: String,
        /// Folder of .wgsl sources. Defaults to `shaders/` if there is one here,
        /// and to the built-in ones if not.
        #[arg(long)]
        shaders: Option<String>,
        /// Only blocks whose name contains this, for looking at one family.
        #[arg(long)]
        filter: Option<String>,
        /// Block to pave the floor with. A flat field of one block isolates
        /// shading and shadowing from terrain shape.
        #[arg(long, default_value = "stone")]
        plinth: String,
        #[arg(long, default_value_t = 0)]
        debug: u32,
        /// Samples to accumulate. A contact sheet is ~1200 small silhouettes, so
        /// antialiasing is what makes a wrong shape legible rather than jaggy.
        #[arg(long, default_value_t = 16)]
        spp: u32,
        #[command(flatten)]
        assets: AssetArgs,
    },
    /// Render one frame headlessly to a PNG.
    Shoot {
        save: String,
        #[arg(long, default_value = "shot.png")]
        out: String,
        #[arg(long, default_value = "1920x1080")]
        res: String,
        /// Folder of .wgsl sources. Defaults to `shaders/` if there is one here,
        /// and to the built-in ones if not.
        #[arg(long)]
        shaders: Option<String>,
        #[arg(long, default_value_t = 512)]
        extent: u32,
        /// Blocks across the coarse heightfield that continues the world past
        /// the voxel window. 0 bakes none, and the world ends at the window.
        #[arg(long, default_value_t = 8192)]
        horizon_extent: u32,
        /// Blocks per horizon cell. Finer resolves the seam better and costs
        /// memory, not survey time.
        #[arg(long, default_value_t = 4)]
        horizon_cell: u32,
        #[arg(long, allow_hyphen_values = true, default_value = "-64..200")]
        y: String,
        #[arg(long, allow_hyphen_values = true, default_value = "0,0")]
        center: String,
        /// Camera yaw and pitch in degrees.
        #[arg(long, allow_hyphen_values = true, default_value = "45,-12")]
        look: String,
        /// Sun elevation and azimuth in degrees. Overrides the preset.
        #[arg(long, allow_hyphen_values = true)]
        sun: Option<String>,
        /// 0 shaded, 1 normals, 2 albedo, 3 step count, 4 sun visibility,
        /// 5 element count, 6 biome tint, 7 mip level.
        #[arg(long, default_value_t = 0)]
        debug: u32,
        /// Look to render with, from `assets/looks/` or any path.
        #[arg(long)]
        preset: Option<String>,
        /// Camera bookmark, from `assets/cams/`. Overrides --look and where the
        /// camera stands -- but not --center, which chooses the window to bake.
        /// A bookmark outside that window sees nothing.
        #[arg(long)]
        cam: Option<String>,
        /// Samples to accumulate. Soft shadows and antialiasing both converge
        /// with this; 1 is what one interactive frame looks like.
        #[arg(long, default_value_t = 128)]
        spp: u32,
        /// Smooth out the noise that is left. Cleaner from far fewer samples; it
        /// can soften fine detail, and does less the more samples there are.
        #[arg(long, default_value_t = false)]
        denoise: bool,
        /// Print how converged the frame is: the same estimate the viewer's
        /// render mode stops on. Two of these at different `--spp` say whether
        /// the noise is falling the way the estimator assumes.
        #[arg(long, default_value_t = false)]
        stats: bool,
        #[command(flatten)]
        assets: AssetArgs,
    },
    /// Generate a random world in memory and render a scenic view of it.
    ///
    /// Nothing is written but the PNG: the world comes from Pumpkin's generator
    /// straight into the bake, and the horizon from its height estimate. The
    /// seed and window it used are embedded, so `--seed` and `--center`
    /// reproduce the image.
    Scenic {
        /// World seed. Random when omitted.
        #[arg(long, allow_hyphen_values = true)]
        seed: Option<i64>,
        /// Defaults to `scenic-<seed>.png`.
        #[arg(long)]
        out: Option<String>,
        #[arg(long, default_value = "1920x1080")]
        res: String,
        /// Folder of .wgsl sources. Defaults to `shaders/` if there is one here,
        /// and to the built-in ones if not.
        #[arg(long)]
        shaders: Option<String>,
        /// Window centre, `x,z`. Chosen from the terrain estimate when omitted.
        #[arg(long, allow_hyphen_values = true)]
        center: Option<String>,
        #[arg(long, default_value_t = 1024)]
        extent: u32,
        #[arg(long, default_value_t = 8192)]
        horizon_extent: u32,
        #[arg(long, default_value_t = 4)]
        horizon_cell: u32,
        /// Tall enough for mountain peaks; the floor only has to reach the
        /// bottom of lakes and rivers a camera can see into.
        #[arg(long, allow_hyphen_values = true, default_value = "-16..320")]
        y: String,
        /// Sun elevation and azimuth in degrees. Placed relative to the chosen
        /// view when omitted.
        #[arg(long, allow_hyphen_values = true)]
        sun: Option<String>,
        /// Look to render with, from `assets/looks/` or any path.
        #[arg(long)]
        preset: Option<String>,
        #[arg(long, default_value_t = 256)]
        spp: u32,
        /// Smooth out the noise that is left. Cleaner from far fewer samples; it
        /// can soften fine detail, and does less the more samples there are.
        #[arg(long, default_value_t = false)]
        denoise: bool,
        /// Camera bookmark, from `assets/cams/` or any path, to use instead of
        /// looking for a view. The window is centred on it unless --center says
        /// otherwise.
        #[arg(long)]
        cam: Option<String>,
        /// Viewpoints scored on the heightmap.
        #[arg(long, default_value_t = 400)]
        candidates: usize,
        /// Of those, how many are path-traced as thumbnails to choose from.
        #[arg(long, default_value_t = 12)]
        finalists: usize,
        /// Write the finalists' thumbnails here, numbered as the log lists them.
        #[arg(long)]
        thumbs: Option<String>,
        #[command(flatten)]
        assets: AssetArgs,
    },
    /// Generate a world with the real Minecraft server, to `view` or `shoot`.
    ///
    /// Needs Java 25 or newer and the network. Downloads the server from Mojang
    /// once you have accepted Minecraft's EULA, then Fabric and Chunky, and
    /// reuses all of it when run again. `--pumpkin` needs none of that, but does
    /// not make quite the same world.
    Pregen {
        /// World seed.
        #[arg(allow_negative_numbers = true)]
        seed: String,
        /// Radius of the generated area, in blocks.
        radius: u32,
        /// Where to put the world. Defaults to `worlds/w<seed>`.
        outdir: Option<std::path::PathBuf>,
        /// Centre of the generated area, `x,z`. Defaults to the world border's.
        #[arg(long, allow_hyphen_values = true)]
        center: Option<String>,
        #[arg(long, default_value = "square", value_parser = launcher::SHAPES)]
        shape: String,
        /// Order the chunks are visited in.
        #[arg(long, default_value = "region",
              value_parser = ["concentric", "loop", "spiral", "csv", "region"])]
        pattern: String,
        /// Generate with Pumpkin, a separate rewrite of Minecraft's generator,
        /// instead of the real server: no Java, no download, no EULA.
        ///
        /// Close to the real world of the same seed, but not the same one: trees
        /// and plants stand elsewhere and amethyst geodes are missing. For
        /// rendering only; Minecraft itself may not open the save. Squares only.
        #[arg(long, conflicts_with_all = ["shape", "pattern", "xmx", "accept_eula"])]
        pumpkin: bool,
        /// Assert that the user has accepted Minecraft's EULA.
        #[arg(long)]
        accept_eula: bool,
        /// Server heap.
        #[arg(long, default_value = "8G")]
        xmx: String,
    },
    /// Print the settings embedded in a PNG this tool wrote.
    Read {
        image: String,
    },
    /// Check that the window shows what `shoot` writes.
    ///
    /// The two paths diverge after the post pass -- `shoot` reads the texture
    /// back directly, the viewer sends it through a fullscreen triangle -- so
    /// nothing else in the suite can catch them disagreeing. A vertical flip in
    /// the blit survived three milestones for exactly that reason: every image
    /// anyone looked at outside the viewer was correct.
    Blitcheck {
        /// Folder of .wgsl sources. Defaults to `shaders/` if there is one here,
        /// and to the built-in ones if not.
        #[arg(long)]
        shaders: Option<String>,
        #[command(flatten)]
        assets: AssetArgs,
    },
}

/// Where to look for sibling worlds of the one named on the command line.
/// A save given as a bare name sits in the current directory, whose siblings are
/// as good a guess as any.
fn parent_dir(save: &str) -> std::path::PathBuf {
    std::path::Path::new(save)
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .map(|p| p.to_path_buf())
        .unwrap_or_else(|| std::path::PathBuf::from("."))
}

/// Resolve a `--preset`/`--cam` argument: a bare name is a saved or built-in one,
/// anything with a separator or extension is a path.
fn resolve(dir: &str, name: &str) -> Result<preset::Source> {
    let p = std::path::Path::new(name);
    if p.extension().is_some() || has_separator(name, cfg!(windows)) {
        return Ok(preset::Source::File(p.to_path_buf()));
    }
    preset::find(dir, name)
}

fn has_separator(name: &str, windows: bool) -> bool {
    name.contains('/') || (windows && name.contains(['\\', ':']))
}

/// The nearest directory above the program that has the shaders in it.
///
/// Worlds and caches are found relative to the working directory, which is the
/// repository when the launcher is started with `cargo run` and
/// `target/release` when it is started by double-clicking it there.
fn repository_of(exe: &std::path::Path) -> Option<&std::path::Path> {
    exe.ancestors().skip(1).find(|d| d.join("shaders/trace.wgsl").is_file())
}

fn parse_pair<T: std::str::FromStr>(s: &str, sep: &str, what: &str) -> Result<(T, T)>
where
    T::Err: std::fmt::Display,
{
    let (a, b) = s
        .split_once(sep)
        .ok_or_else(|| anyhow::anyhow!("{what} must look like `a{sep}b`, got {s:?}"))?;
    let pa = a.trim().parse::<T>().map_err(|e| anyhow::anyhow!("{what}: {e}"))?;
    let pb = b.trim().parse::<T>().map_err(|e| anyhow::anyhow!("{what}: {e}"))?;
    Ok((pa, pb))
}


/// Lay every requested block out on a plinth, two blocks apart, with a floor.
///
/// Blocks sit on their own pad rather than on a shared slab so a cut-out or
/// non-cube shape is visible in silhouette against the gap beside it.
fn sheet_grid(
    assets: &mcassets::Assets,
    filter: Option<&str>,
    plinth_block: &str,
) -> (mcbake::VoxelGrid, Vec<String>) {
    let mut names: Vec<String> = assets
        .block_names()
        .filter(|b| filter.is_none_or(|f| b.contains(f)))
        .map(str::to_string)
        .collect();
    names.sort();

    let cols = (names.len() as f64).sqrt().ceil().max(1.0) as u32;
    let rows = (names.len() as u32).div_ceil(cols);
    let pitch = 2u32;
    let dims = [cols * pitch + 2, 8, rows * pitch + 2];
    let mut data = vec![0u16; (dims[0] * dims[1] * dims[2]) as usize];

    let plinth = assets.material_for(plinth_block, &std::collections::HashMap::new());
    let put = |data: &mut Vec<u16>, x: u32, y: u32, z: u32, m: u16| {
        data[mcbake::VoxelGrid::index(dims, x, y, z)] = m;
    };
    for z in 0..dims[2] {
        for x in 0..dims[0] {
            put(&mut data, x, 1, z, plinth);
        }
    }
    let mut stands = Vec::new();
    for (i, name) in names.iter().enumerate() {
        let (cx, cz) = (i as u32 % cols, i as u32 / cols);
        let m = assets.material_for(name, &std::collections::HashMap::new());
        put(&mut data, 1 + cx * pitch, 2, 1 + cz * pitch, m);
        stands.push([1 + cx * pitch, 2, 1 + cz * pitch]);
    }

    let biome_dims = [dims[0].div_ceil(mcbake::BIOME_CELL), dims[2].div_ceil(mcbake::BIOME_CELL)];
    // Plains, so grass and foliage tints read as the colours everyone knows.
    let plains = assets.biomes.id("plains").unwrap_or(0);
    let mut grid = mcbake::VoxelGrid {
        min: [0, 0, 0],
        dims,
        data,
        biomes: vec![plains; (biome_dims[0] * biome_dims[1]) as usize],
        biome_dims,
    };
    grid.spill(stands, assets);
    (grid, names)
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let Some(cmd) = cli.cmd else {
        // Only here, where no argument can be relative to where we started. A copy
        // of the program outside any repository stays where it was started.
        if !std::path::Path::new("shaders/trace.wgsl").is_file() {
            if let Some(root) = std::env::current_exe().ok().as_deref().and_then(repository_of) {
                std::env::set_current_dir(root)?;
            }
        }
        // Defaults deliberately identical to `AssetArgs`, so the launcher and a
        // bare `view` compile the same tables into the same cache.
        return app::App::new(
            app::Boot {
                shader_dir: None,
                asset_cache: "assets/generated".into(),
                client_jar: None,
                mc_version: mcassets::DEFAULT_VERSION.into(),
                tex_frame: 0,
                worlds_dir: "worlds".into(),
                assets: None,
            },
            None,
        )
        .run();
    };
    match cmd {
        Cmd::Assets { assets } => {
            assets.load()?;
            Ok(())
        }

        Cmd::Blitcheck { shaders, assets } => {
            let assets = assets.load()?;
            // A grid with one block sitting off-centre in y, so up and down are
            // distinguishable in the output.
            let dims = [8u32, 8, 8];
            let mut data = vec![0u16; 8 * 8 * 8];
            let m = assets.material_for("glowstone", &std::collections::HashMap::new());
            for z in 0..8 {
                for x in 0..8 {
                    data[mcbake::VoxelGrid::index(dims, x, 1, z)] = m;
                }
            }
            let grid = mcbake::VoxelGrid::dense([0, 0, 0], dims, data);
            let (vol, _) = mcbake::brick::BrickVolume::build(&grid, &assets.occluders(), &assets.bodies(), &assets.emissive_mask());
            let gpu = pollster::block_on(gpu::Gpu::headless())?;
            let (w, h) = (64u32, 64u32);
            let mut r = renderer::Renderer::new(&gpu, shaders.as_deref(), w, h, &vol, &assets, &mcbake::horizon::HorizonField::empty_words())?;

            let mut cam = camera::Camera::new(glam::Vec3::new(4.0, 5.0, -6.0));
            cam.yaw = 90f32.to_radians();
            // Down, so the bottom of the frame is emissive floor and the top is
            // sky. Anything less asymmetric makes the comparison inconclusive.
            cam.pitch = -0.55;
            let st = knobs::Settings { fog_density: 0.0, cloud_coverage: 0.0, ..Default::default() };
            r.upload_knobs(&gpu, &st.to_gpu(&cam, h))?;
            r.upload_post(&gpu, &knobs::PostSettings::default().to_gpu(0))?;
            r.invalidate();

            let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
                label: Some("blitcheck"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: gpu.surface_format,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let tv = target.create_view(&Default::default());

            let read = |tex: &wgpu::Texture, bpp: usize| -> Result<Vec<u8>> {
                let padded = (w as usize * bpp).div_ceil(256) * 256;
                let buf = gpu.device.create_buffer(&wgpu::BufferDescriptor {
                    label: None,
                    size: (padded * h as usize) as u64,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                });
                let mut e = gpu.device.create_command_encoder(&Default::default());
                e.copy_texture_to_buffer(
                    wgpu::TexelCopyTextureInfo { texture: tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
                    wgpu::TexelCopyBufferInfo { buffer: &buf, layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(padded as u32), rows_per_image: Some(h) } },
                    wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                );
                gpu.queue.submit([e.finish()]);
                let slice = buf.slice(..);
                let (tx, rx) = std::sync::mpsc::channel();
                slice.map_async(wgpu::MapMode::Read, move |x| { let _ = tx.send(x); });
                gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
                rx.recv()??;
                // The mapped range is a temporary and is released at the end of
                // this statement, which is what `unmap` requires.
                let v = slice.get_mapped_range().to_vec();
                buf.unmap();
                let mut rows = Vec::new();
                for y in 0..h as usize { rows.extend_from_slice(&v[y * padded..y * padded + w as usize * bpp]); }
                Ok(rows)
            };

            let mut e = gpu.device.create_command_encoder(&Default::default());
            r.frame_passes(&mut e, None);
            gpu.queue.submit([e.finish()]);
            let post = read(r.post_texture(), 8)?;

            let mut e = gpu.device.create_command_encoder(&Default::default());
            r.blit_pass(&mut e, &tv);
            gpu.queue.submit([e.finish()]);
            let shown = read(&target, 4)?;

            // Row brightness profiles, both in LINEAR light. The blit target is
            // sRGB, so its bytes are encoded and must be decoded before the two
            // can be compared at all.
            let srgb_to_linear = |c: f32| if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) };
            let post_rows: Vec<f32> = (0..h as usize).map(|y| {
                (0..w as usize).map(|x| {
                    let o = (y * w as usize + x) * 8 + 2;
                    let b = u16::from_le_bytes([post[o], post[o + 1]]);
                    let e = ((b >> 10) & 0x1f) as i32;
                    let f = (b & 0x3ff) as f32;
                    if e == 0 { f * 2f32.powi(-24) } else { (1.0 + f / 1024.0) * 2f32.powi(e - 15) }
                }).sum::<f32>() / w as f32
            }).collect();
            let shown_rows: Vec<f32> = (0..h as usize).map(|y| {
                (0..w as usize).map(|x| srgb_to_linear(shown[(y * w as usize + x) * 4 + 1] as f32 / 255.0))
                    .sum::<f32>() / w as f32
            }).collect();

            // Luminance-weighted mean row. If the blit flips, this lands at
            // (h-1) minus where the post pass put it.
            let com = |v: &Vec<f32>| {
                let t: f32 = v.iter().sum();
                v.iter().enumerate().map(|(i, x)| i as f32 * x).sum::<f32>() / t.max(1e-9)
            };
            let (a, b) = (post_rows, shown_rows);
            let (ca, cb) = (com(&a), com(&b));
            let same = (ca - cb).abs();
            let flip = (((h - 1) as f32 - ca) - cb).abs();
            let show = |v: &Vec<f32>| v.iter().step_by(8).map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(" ");
            println!("post  rows (top->bottom, every 8th): {}", show(&a));
            println!("blit  rows (top->bottom, every 8th): {}", show(&b));
            println!("brightness centre of mass: post row {ca:.1}, blit row {cb:.1} (of {h})");
            println!("  |post - blit| = {same:.1}   |mirror(post) - blit| = {flip:.1}");
            println!("verdict: blit is {}", if flip < same { "VERTICALLY FLIPPED vs what shoot writes" } else { "the same way up as shoot" });
            Ok(())
        }

        Cmd::Scenic {
            seed,
            out,
            res,
            shaders,
            center,
            extent,
            horizon_extent,
            horizon_cell,
            y,
            sun,
            preset: look_file,
            spp,
            denoise,
            cam,
            candidates,
            finalists,
            thumbs,
            assets,
        } => {
            let (y0, y1) = parse_pair::<i32>(&y, "..", "--y")?;
            anyhow::ensure!(y1 > y0, "--y range must be increasing");
            let seed = seed.unwrap_or_else(scenic::random_seed);
            let center = match &center {
                Some(c) => {
                    let (x, z) = parse_pair::<i32>(c, ",", "--center")?;
                    Some([x, z])
                }
                None => None,
            };
            let mut preset = match &look_file {
                Some(n) => preset::load_preset(&resolve(preset::LOOKS_DIR, n)?)?,
                None => Preset::default(),
            };
            preset.post.denoise |= denoise;
            let sun = sun.as_deref().map(|s| parse_pair::<f32>(s, ",", "--sun")).transpose()?;
            let cam = match &cam {
                Some(n) => Some(preset::load_json::<Bookmark>(&resolve(preset::CAMS_DIR, n)?)?),
                None => None,
            };
            let mc_version = assets.mc_version.clone();
            let assets = assets.load()?;
            scenic::run(
                scenic::Args {
                    seed,
                    center,
                    extent,
                    y: (y0, y1),
                    horizon_extent,
                    horizon_cell,
                    res: parse_pair::<u32>(&res, "x", "--res")?,
                    spp,
                    preset,
                    sun,
                    cam,
                    candidates,
                    finalists,
                    shaders,
                    out: out.unwrap_or_else(|| format!("scenic-{seed}.png")).into(),
                    thumbs: thumbs.map(Into::into),
                    mc_version,
                },
                &assets,
            )
        }

        Cmd::Pregen { seed, radius, outdir, center, shape, pattern, pumpkin, accept_eula, xmx } => {
            let center = match &center {
                Some(c) => {
                    let (x, z) = parse_pair::<i32>(c, ",", "--center")?;
                    Some([x, z])
                }
                None => None,
            };
            let outdir = outdir.unwrap_or_else(|| server::default_outdir(&seed));
            let run = if pumpkin { quick::run } else { server::run };
            run(&server::Options {
                seed,
                radius,
                center,
                shape,
                pattern,
                accept_eula,
                xmx,
                outdir,
            })
        }

        Cmd::Read { image } => {
            let p = Provenance::from_png(std::path::Path::new(&image))?;
            println!("{}", serde_json::to_string_pretty(&p)?);
            Ok(())
        }

        Cmd::Sheet { out, res, shaders, filter, plinth, debug, spp, assets } => {
            let (w, h) = parse_pair::<u32>(&res, "x", "--res")?;
            let assets = assets.load()?;
            let (grid, names) = sheet_grid(&assets, filter.as_deref(), &plinth);
            let span = grid.dims[0].max(grid.dims[2]) as f32;
            let (vol, _) = mcbake::brick::BrickVolume::build(&grid, &assets.occluders(), &assets.bodies(), &assets.emissive_mask());

            let gpu = pollster::block_on(gpu::Gpu::headless())?;
            let mut renderer = renderer::Renderer::new(&gpu, shaders.as_deref(), w, h, &vol, &assets, &mcbake::horizon::HorizonField::empty_words())?;

            // Down a narrow field of view from far enough back to be nearly
            // orthographic. Looking along the cube diagonal shows the top and two
            // sides of every block at once, which is what makes a wrong face
            // assignment or a wrong shape visible.
            let (yaw, pitch) = (45f32.to_radians(), -35.264f32.to_radians());
            let fwd = glam::Vec3::new(
                pitch.cos() * yaw.cos(),
                pitch.sin(),
                pitch.cos() * yaw.sin(),
            );
            let centre = glam::Vec3::new(span * 0.5, 2.0, span * 0.5);
            let mut cam = camera::Camera::new(centre - fwd * span * 1.45);
            cam.yaw = yaw;
            cam.pitch = pitch;
            let settings = knobs::Settings {
                fov_deg: 42.0,
                sun_elevation_deg: 55.0,
                sun_azimuth_deg: 215.0,
                max_dist: span * 6.0,
                debug_mode: debug,
                // No atmosphere on a contact sheet: fog over a synthetic grid
                // would only make the far corner harder to read, and clouds have
                // nothing to sit above.
                fog_density: 0.0,
                cloud_coverage: 0.0,
                ..knobs::Settings::default()
            };
            let post = knobs::PostSettings::default();
            eprintln!(
                ":: {} blocks, {} columns; index i is at column i%{}, row i/{}",
                names.len(),
                (names.len() as f64).sqrt().ceil() as u32,
                (names.len() as f64).sqrt().ceil() as u32,
                (names.len() as f64).sqrt().ceil() as u32,
            );
            for (i, n) in names.iter().enumerate() {
                println!("{i}\t{n}");
            }
            let shot = capture::Shot {
                knobs: &settings.to_gpu(&cam, h),
                post: &post.to_gpu(debug),
                samples: spp,
                provenance: None,
            };
            capture::shoot(&gpu, &mut renderer, &shot, std::path::Path::new(&out))
        }

        Cmd::View {
            save,
            shaders,
            extent,
            horizon_extent,
            horizon_cell,
            y,
            center,
            preset: look_file,
            cam,
            assets,
        } => {
            let (y0, y1) = parse_pair::<i32>(&y, "..", "--y")?;
            let (cx, cz) = parse_pair::<i32>(&center, ",", "--center")?;
            anyhow::ensure!(y1 > y0, "--y range must be increasing");

            let mc_version = assets.mc_version.clone();
            let tex_frame = assets.tex_frame;
            let cache = std::path::PathBuf::from(&assets.asset_cache);
            let assets = std::sync::Arc::new(assets.load()?);
            let prep =
                prepare(&save, [cx, cz], extent, (y0, y1), horizon_extent, horizon_cell, &cache, &assets)?;

            let preset = match &look_file {
                Some(n) => preset::load_preset(&resolve(preset::LOOKS_DIR, n)?)?,
                None => Preset::default(),
            };
            let camera = match &cam {
                Some(n) => preset::load_json::<Bookmark>(&resolve(preset::CAMS_DIR, n)?)?,
                // Above the highest voxel at the window's centre, looking level.
                None => Bookmark { pos: prep.camera, ..Bookmark::default() },
            };

            app::App::new(
                app::Boot {
                    shader_dir: shaders,
                    asset_cache: cache,
                    client_jar: None,
                    mc_version,
                    tex_frame,
                    // A world named on the command line still lists its
                    // neighbours, so swapping does not need a restart.
                    worlds_dir: parent_dir(&save),
                    assets: Some(assets),
                },
                Some(app::ViewerInit {
                    volume: prep.vol,
                    map: prep.map,
                    horizon: prep.horizon,
                    camera,
                    preset,
                    world: Some(world_ref(&save, [cx, cz], extent, (y0, y1), horizon_extent, prep.region_hash)),
                }),
            )
            .run()
        }

        Cmd::Bench {
            save,
            res,
            shaders,
            extent,
            horizon_extent,
            horizon_cell,
            y,
            center,
            frames,
            preset: look_file,
            cam: cam_file,
            assets,
        } => {
            let (y0, y1) = parse_pair::<i32>(&y, "..", "--y")?;
            let (cx, cz) = parse_pair::<i32>(&center, ",", "--center")?;
            let (w, h) = parse_pair::<u32>(&res, "x", "--res")?;

            let look = match &look_file {
                Some(n) => preset::load_preset(&resolve(preset::LOOKS_DIR, n)?)?,
                None => Preset::default(),
            };
            let bookmark = match &cam_file {
                Some(n) => Some(preset::load_json::<Bookmark>(&resolve(preset::CAMS_DIR, n)?)?),
                None => None,
            };

            let cache = std::path::PathBuf::from(&assets.asset_cache);
            let assets = assets.load()?;
            let prep =
                prepare(&save, [cx, cz], extent, (y0, y1), horizon_extent, horizon_cell, &cache, &assets)?;
            let start = prep.camera;
            let gpu = pollster::block_on(gpu::Gpu::headless())?;
            let mut renderer = renderer::Renderer::new(&gpu, shaders.as_deref(), w, h, &prep.vol, &assets, &prep.horizon)?;

            // A few angles: a ray that escapes to sky costs far less than one
            // grazing terrain, so a single view would not be representative. A
            // bookmark says which view to measure, so it stands alone.
            let views: &[(&str, f32, f32)] = match bookmark {
                Some(_) => &[("bookmark", 0.0, 0.0)],
                None => &[
                    ("horizon", 215.0, -10.0),
                    ("downward", 215.0, -45.0),
                    ("skyward", 215.0, 20.0),
                ],
            };
            for (name, yaw, pitch) in views {
                let mut cam = camera::Camera::new(glam::Vec3::from_array(start));
                cam.yaw = yaw.to_radians();
                cam.pitch = pitch.to_radians();
                if let Some(b) = &bookmark {
                    b.apply(&mut cam);
                }
                let k = look.settings.to_gpu(&cam, h);
                let p = look.post.to_gpu(0);
                let times = capture::bench(&gpu, &mut renderer, &k, &p, frames)?;
                capture::summarise(&format!("  {name} {w}x{h}"), times, w as u64 * h as u64);
            }
            Ok(())
        }

        Cmd::Shoot {
            save,
            out,
            res,
            shaders,
            extent,
            horizon_extent,
            horizon_cell,
            y,
            center,
            look,
            sun,
            debug,
            preset: look_file,
            cam: cam_file,
            spp,
            denoise,
            stats,
            assets,
        } => {
            let (y0, y1) = parse_pair::<i32>(&y, "..", "--y")?;
            let (cx, cz) = parse_pair::<i32>(&center, ",", "--center")?;
            let (w, h) = parse_pair::<u32>(&res, "x", "--res")?;
            let (yaw, pitch) = parse_pair::<f32>(&look, ",", "--look")?;
            anyhow::ensure!(y1 > y0, "--y range must be increasing");

            let mut p = match &look_file {
                Some(n) => preset::load_preset(&resolve(preset::LOOKS_DIR, n)?)?,
                None => Preset::default(),
            };
            // The command line overrides the preset, not the other way round: a
            // sun sweep is the archetypal batch, and it must not need a preset
            // rewritten per frame.
            if let Some(s) = &sun {
                let (el, az) = parse_pair::<f32>(s, ",", "--sun")?;
                p.settings.sun_elevation_deg = el;
                p.settings.sun_azimuth_deg = az;
            }
            p.settings.debug_mode = debug;
            p.post.denoise |= denoise;

            let mc_version = assets.mc_version.clone();
            let cache = std::path::PathBuf::from(&assets.asset_cache);
            let assets = assets.load()?;
            let prep =
                prepare(&save, [cx, cz], extent, (y0, y1), horizon_extent, horizon_cell, &cache, &assets)?;
            let gpu = pollster::block_on(gpu::Gpu::headless())?;
            let mut renderer = renderer::Renderer::new(&gpu, shaders.as_deref(), w, h, &prep.vol, &assets, &prep.horizon)?;

            let mut cam = camera::Camera::new(glam::Vec3::from_array(prep.camera));
            cam.yaw = yaw.to_radians();
            cam.pitch = pitch.to_radians();
            if let Some(n) = &cam_file {
                preset::load_json::<Bookmark>(&resolve(preset::CAMS_DIR, n)?)?.apply(&mut cam);
            }

            let prov = Provenance {
                tool: TOOL.into(),
                mc_version,
                resolution: [w, h],
                samples: spp.max(1),
                camera: Bookmark::of(&cam),
                preset: p,
                world: Some(world_ref(&save, [cx, cz], extent, (y0, y1), horizon_extent, prep.region_hash)),
                generated: None,
            };
            let shot = capture::Shot {
                knobs: &p.settings.to_gpu(&cam, h),
                post: &p.post.to_gpu(debug),
                samples: spp,
                provenance: Some(&prov),
            };
            capture::shoot(&gpu, &mut renderer, &shot, std::path::Path::new(&out))?;
            if stats {
                match capture::measure(&gpu, &mut renderer)? {
                    Some(e) => println!(
                        "convergence: {} samples   display RMSE {:.5} ({:.3}%)   still moving {:.2}% of pixels",
                        e.samples,
                        e.rmse,
                        e.rmse * 100.0,
                        e.noisy_frac * 100.0
                    ),
                    None => println!("convergence: nothing to estimate from yet"),
                }
            }
            Ok(())
        }
    }
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_windows_path_is_a_path_and_a_bare_name_is_a_bookmark() {
        assert!(has_separator(r"looks\mine", true));
        assert!(has_separator("C:mine", true));
        assert!(has_separator("looks/mine", true));
        assert!(!has_separator("golden-hour", true));
        // A backslash is an ordinary character everywhere else.
        assert!(!has_separator(r"looks\mine", false));
    }

    #[test]
    fn the_repository_is_found_from_the_program_inside_it() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        assert_eq!(repository_of(&root.join("target/release/mcrender")), Some(root.as_path()));
        assert_eq!(repository_of(std::path::Path::new("/nowhere/mcrender")), None);
    }

    /// The forms `scripts/pregen.sh` has always accepted.
    #[test]
    fn pregen_takes_what_the_script_took() {
        let parse = |args: &[&str]| {
            let argv = ["mcrender", "pregen"].iter().chain(args);
            match Cli::try_parse_from(argv).unwrap_or_else(|e| panic!("{e}")).cmd {
                Some(Cmd::Pregen { seed, radius, center, shape, .. }) => {
                    (seed, radius, center, shape)
                }
                _ => panic!("not a pregen command"),
            }
        };
        let square = || "square".to_string();
        assert_eq!(parse(&["12345", "512", "worlds/alpha"]), ("12345".into(), 512, None, square()));
        assert_eq!(parse(&["-5", "512"]), ("-5".into(), 512, None, square()));
        assert_eq!(
            parse(&["--center", "-3600,-2100", "--shape", "circle", "12345", "1024", "worlds/g"]),
            ("12345".into(), 1024, Some("-3600,-2100".into()), "circle".into())
        );
        assert_eq!(parse(&["--accept-eula", "1", "2"]), ("1".into(), 2, None, square()));
    }
}
