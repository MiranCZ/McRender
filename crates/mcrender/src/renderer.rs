use crate::{
    bloom::{self, Bloom},
    convergence::{self, Meter},
    denoise::{self, Denoiser},
    gpu::Gpu,
    knobs::{GpuFrame, GpuKnobs, GpuPost},
    lights::Lights,
    shaders::{module_to_shader, ShaderSet},
};
use anyhow::Result;
use encase::{ShaderType, UniformBuffer};
use mcassets::Assets;
use mcbake::{brick::BrickVolume, lights::LightField};
use wgpu::util::DeviceExt;

/// Mirrors `struct Volume` in trace.wgsl.
#[derive(ShaderType)]
struct GpuVolume {
    min: glam::IVec3,
    dims: glam::UVec3,
    brick_dims: glam::UVec3,
    /// Extent of the biome tint texture, in cells.
    biome_dims: glam::UVec2,
    /// Where the shape table starts in the brick pool.
    shapes: u32,
}

fn storage_buf(device: &wgpu::Device, label: &str, data: &[u32]) -> wgpu::Buffer {
    // An empty storage binding is invalid, so never hand wgpu a zero-length slice.
    let fallback = [0u32];
    let bytes: &[u32] = if data.is_empty() { &fallback } else { data };
    device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some(label),
        contents: bytemuck::cast_slice(bytes),
        usage: wgpu::BufferUsages::STORAGE,
    })
}

/// The light list and everything fixed about it, in one buffer: a header of the
/// light count and where the other three parts start, then
///
/// - stride-8 records of world position, luma, rgb power and how far the light
///   can be seen ([`BrickVolume::emitter_reach`]);
/// - per light its cluster and its place in it, and the clusters themselves
///   ([`LightField`]);
/// - the grid of nearby lights ([`light_grid`]).
///
/// Luma is precomputed and floored so no shader-side weight can divide by zero,
/// and a window with no emitters is just a count of 0.
fn emitter_words(vol: &BrickVolume, assets: &Assets) -> (Vec<u32>, LightField) {
    let occludes = assets.occluders();
    let reach = vol.emitter_reach(&occludes);
    let mut luma = Vec::with_capacity(vol.emitters.len());
    let mut w = vec![vol.emitters.len() as u32, 0, 0, 0];
    for (&(pos, mat), reach) in vol.emitters.iter().zip(&reach) {
        let p = assets.emitter_power(mat);
        let l = (0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]).max(1e-4);
        luma.push(l);
        w.extend(pos.map(|v| (v as f32 + 0.5).to_bits()));
        w.push(l.to_bits());
        w.extend(p.map(f32::to_bits));
        w.push(*reach);
    }
    let field = LightField::new(vol, luma, &reach, &occludes);
    w[1] = w.len() as u32;
    w.extend(field.member.iter().flat_map(|(c, upto)| [*c, upto.to_bits()]));
    w[2] = w.len() as u32;
    for c in &field.clusters {
        w.extend([0, 1, 2].map(|k| (c.mid[k] + vol.min[k] as f32).to_bits()));
        w.extend([c.luma.to_bits(), c.first, c.count]);
    }
    w[3] = w.len() as u32;
    let cells = vol
        .emitters
        .iter()
        .map(|&(pos, _)| [0, 1, 2].map(|k| (pos[k] - vol.min[k]) as u32 / LIGHT_CELL))
        .collect::<Vec<_>>();
    light_grid(&cells, vol.dims.map(|d| d.div_ceil(LIGHT_CELL)), &mut w);
    (w, field)
}

/// Blocks across one cell of the light grid.
const LIGHT_CELL: u32 = 16;

/// Append the light grid: which lights are close to each cell of the window.
///
/// Drawn from the whole list, a candidate light is nearly always one that cannot
/// matter -- seventeen thousand in a cave window, a few dozen in the room. This
/// gives the shader a short list to draw most of its candidates from.
///
/// A header of cell size and grid dimensions, then a start per cell and one past
/// the end, then light indices. A cell lists every light in the 3x3x3 block of
/// cells around it, so whether a light is on a point's list is a comparison of
/// two cell coordinates rather than a search, which is what lets the shader
/// weigh a draw from the short list against one from the full list exactly.
fn light_grid(cells: &[[u32; 3]], dims: [u32; 3], out: &mut Vec<u32>) {
    out.push(LIGHT_CELL);
    out.extend(dims);
    let around = move |c: [u32; 3]| {
        let span = move |k: usize| c[k].saturating_sub(1)..(c[k] + 2).min(dims[k]);
        span(2).flat_map(move |z| {
            span(1).flat_map(move |y| {
                span(0).map(move |x| ((z * dims[1] + y) * dims[0] + x) as usize)
            })
        })
    };
    let mut starts = vec![0u32; dims.iter().product::<u32>() as usize + 1];
    for &c in cells {
        around(c).for_each(|i| starts[i + 1] += 1);
    }
    for i in 1..starts.len() {
        starts[i] += starts[i - 1];
    }
    let mut next = starts.clone();
    let mut list = vec![0u32; starts[starts.len() - 1] as usize];
    for (light, &c) in cells.iter().enumerate() {
        for i in around(c) {
            list[next[i] as usize] = light as u32;
            next[i] += 1;
        }
    }
    out.append(&mut starts);
    out.append(&mut list);
}

pub struct Pipelines {
    pub clouds: wgpu::ComputePipeline,
    pub trace: wgpu::ComputePipeline,
    pub bloom: bloom::Pipelines,
    pub denoise: denoise::Pipelines,
    pub post: wgpu::ComputePipeline,
    pub blit: wgpu::RenderPipeline,
    pub converge: convergence::Pipelines,
}

/// Everything that has to be rebuilt when the render target changes size.
struct Targets {
    /// Held for its lifetime; everything downstream works from the view.
    _hdr: wgpu::Texture,
    hdr_view: wgpu::TextureView,
    post: wgpu::Texture,
    _post_view: wgpu::TextureView,
    _cloud: wgpu::Texture,
    _cloud_view: wgpu::TextureView,
    accum: wgpu::Buffer,
    lum_m2: wgpu::Buffer,
    guides: wgpu::Buffer,
    haze: wgpu::Buffer,
    /// Its textures are a third more memory, so it is made when first asked for.
    denoiser: Option<Denoiser>,
    bloom: Bloom,
    trace_bg: wgpu::BindGroup,
    cloud_bg: wgpu::BindGroup,
    post_bg: wgpu::BindGroup,
    blit_bg: wgpu::BindGroup,
    converge_bg: wgpu::BindGroup,
}

pub struct Renderer {
    /// Render resolution, deliberately independent of the swapchain: letting the
    /// window size drive buffer sizing leaks into every later decision.
    pub width: u32,
    pub height: u32,

    targets: Targets,

    sampler: wgpu::Sampler,
    linear: wgpu::Sampler,
    knob_buf: wgpu::Buffer,
    post_buf: wgpu::Buffer,
    volume_buf: wgpu::Buffer,
    material_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    pool_buf: wgpu::Buffer,
    horizon_buf: wgpu::Buffer,
    emitter_buf: wgpu::Buffer,
    lights: Lights,
    /// Where the camera is under water.
    pools: mcbake::water::Pools,
    /// What distant ridges shade, and the sun that was last worked out for.
    far_sun: Option<mcbake::horizon::FarSun>,
    far_sun_for: Option<(glam::Vec3, f32)>,
    atlas_view: wgpu::TextureView,
    tint_view: wgpu::TextureView,
    tex_sampler: wgpu::Sampler,

    trace_bgl: wgpu::BindGroupLayout,
    cloud_bgl: wgpu::BindGroupLayout,
    post_bgl: wgpu::BindGroupLayout,
    blit_bgl: wgpu::BindGroupLayout,
    bloom_bgl: wgpu::BindGroupLayout,
    denoise_bgl: wgpu::BindGroupLayout,
    converge_bgl: wgpu::BindGroupLayout,

    trace_layout: wgpu::PipelineLayout,
    cloud_layout: wgpu::PipelineLayout,
    bloom_layout: wgpu::PipelineLayout,
    denoise_layout: wgpu::PipelineLayout,
    post_layout: wgpu::PipelineLayout,
    blit_layout: wgpu::PipelineLayout,
    converge_layout: wgpu::PipelineLayout,

    /// Samples already summed into the accumulation buffer.
    samples: u32,
    /// Set when the accumulation buffer's contents can no longer be trusted --
    /// after a resize, the memory behind it is new and uninitialised.
    stale: bool,
    /// Whether to denoise before grading, and whether the image being graded has
    /// been.
    denoise: bool,
    denoised: bool,

    pub vram_bytes: usize,
    /// The framebuffer share of `vram_bytes`, so a resize can swap it out.
    target_bytes_reported: usize,
    pub pipelines: Pipelines,
    pub shaders: ShaderSet,
    pub meter: Meter,
}

const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The cloud slab is low-frequency by construction and the trace pass samples it
/// bilinearly, so a quarter of the rays carry all the information there is.
const CLOUD_DIV: u32 = 4;

impl Renderer {
    /// The same guard [`Self::reload_if_dirty`] uses, for the same reason: a
    /// shader that declares a binding the pipeline layout does not have fails at
    /// pipeline creation as an *uncaptured* device error, which panics and takes
    /// the window with it. Startup could once get away without it because there
    /// was no window yet to lose; a world swap builds a renderer mid-loop, when
    /// there very much is.
    pub fn new(
        gpu: &Gpu,
        shader_dir: Option<&str>,
        width: u32,
        height: u32,
        vol: &BrickVolume,
        assets: &Assets,
        horizon: &[u32],
    ) -> Result<Self> {
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let built = Self::build(gpu, shader_dir, width, height, vol, assets, horizon);
        // Popped on both paths, or the scope outlives the failure that filled it.
        let invalid = pollster::block_on(scope.pop());
        match (built, invalid) {
            (Ok(r), None) => Ok(r),
            (Ok(_), Some(e)) => anyhow::bail!("renderer validation failed:\n{e}"),
            (Err(e), _) => Err(e),
        }
    }

    fn build(
        gpu: &Gpu,
        shader_dir: Option<&str>,
        width: u32,
        height: u32,
        vol: &BrickVolume,
        assets: &Assets,
        horizon: &[u32],
    ) -> Result<Self> {
        let device = &gpu.device;
        let mut shaders = ShaderSet::new(shader_dir)?;

        let mut vol_bytes = UniformBuffer::new(Vec::<u8>::new());
        vol_bytes.write(&GpuVolume {
            min: glam::IVec3::from_array(vol.min),
            dims: glam::UVec3::from_array(vol.dims),
            brick_dims: glam::UVec3::from_array(vol.brick_dims),
            biome_dims: glam::UVec2::from_array(vol.biome_dims),
            shapes: vol.shapes,
        })?;
        let volume_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("volume"),
            contents: &vol_bytes.into_inner(),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let mats = assets.material_words();
        let material_buf = storage_buf(device, "materials", &mats);
        let index_buf = storage_buf(device, "brick-index", &vol.index);
        let pool_buf = storage_buf(device, "brick-pool", &vol.pool);
        let mut ring = horizon.to_vec();
        let open = mcbake::water::openness(vol, &assets.bodies(), &assets.occluders(), &mut ring);
        let far_sun = mcbake::horizon::FarSun::new(&mut ring, vol.min, vol.dims);
        let horizon_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("horizon"),
            contents: bytemuck::cast_slice(&ring),
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        });
        let (emitters, field) = emitter_words(vol, assets);
        let pools = mcbake::water::Pools::new(vol, &assets.bodies());
        let lights = Lights::new(device, field, vol.index.len());
        let emitter_buf = storage_buf(device, "emitters", &emitters);

        let atlas_view = upload_atlas(gpu, &assets.atlas);
        let tint_view = upload_tint(gpu, vol, assets, &open);
        let tex_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("atlas-sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            // No anisotropy: a compute shader has no implicit derivatives, so
            // every tap here is an explicit-LOD `textureSampleLevel` and the
            // hardware has no gradient to be anisotropic about.
            ..Default::default()
        });

        // The blit is 1:1 with the post texture, so filtering it would only cost
        // sharpness.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit-sampler"),
            mag_filter: wgpu::FilterMode::Nearest,
            min_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        // Bloom is the opposite case and is not optional. Both of its kernels
        // place taps at half-texel offsets on purpose -- that is how a 13-tap
        // downsample reads 2x2 groups and how a 3x3 tent widens on the way back
        // up -- so with point sampling each tap snaps to one texel, the kernel
        // degenerates, and the glow comes out as visible blocks. The post pass
        // needs it for the same reason: it magnifies bloom from half resolution.
        let linear = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear-clamp"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let knob_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("knobs"),
            size: GpuKnobs::min_size().get(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let post_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("post"),
            size: GpuPost::min_size().get(),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let trace_bgl = trace_bind_group_layout(device);
        let cloud_bgl = cloud_bind_group_layout(device);
        let post_bgl = post_bind_group_layout(device);
        let blit_bgl = blit_bind_group_layout(device);
        let bloom_bgl = bloom::bind_group_layout(device);
        let denoise_bgl = denoise::bind_group_layout(device);
        let converge_bgl = convergence::bind_group_layout(device);
        let meter = Meter::new(device);

        // Only the two passes that need a frame index take immediate data.
        let immediate_size = std::mem::size_of::<GpuFrame>() as u32;
        let layout = |label, bgls: &[Option<&wgpu::BindGroupLayout>], immediates| {
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some(label),
                bind_group_layouts: bgls,
                immediate_size: immediates,
            })
        };
        let trace_layout = layout("trace-layout", &[Some(&trace_bgl)], immediate_size);
        let cloud_layout = layout("cloud-layout", &[Some(&cloud_bgl)], immediate_size);
        let bloom_layout = layout("bloom-layout", &[Some(&bloom_bgl)], 0);
        let denoise_layout = layout("denoise-layout", &[Some(&denoise_bgl)], 4);
        let post_layout = layout("post-layout", &[Some(&post_bgl)], 0);
        let blit_layout = layout("blit-layout", &[Some(&blit_bgl)], 0);
        let converge_layout = layout("converge-layout", &[Some(&converge_bgl)], 0);

        let pipelines = build_pipelines(
            device,
            &mut shaders,
            &Layouts {
                trace: &trace_layout,
                clouds: &cloud_layout,
                bloom: &bloom_layout,
                denoise: &denoise_layout,
                post: &post_layout,
                blit: &blit_layout,
                converge: &converge_layout,
            },
            gpu.surface_format,
        )
        .map_err(|e| anyhow::anyhow!("initial shader compile failed:\n{e}"))?;

        let mut r = Self {
            width: width.max(1),
            height: height.max(1),
            // Replaced immediately by `rebuild_targets`; there is no useful
            // zero value for a bind group, so build the real one once.
            targets: Targets::new(
                device,
                &Bgls {
                    trace: &trace_bgl,
                    cloud: &cloud_bgl,
                    post: &post_bgl,
                    blit: &blit_bgl,
                    bloom: &bloom_bgl,
                    converge: &converge_bgl,
                },
                &Shared {
                    knob_buf: &knob_buf,
                    post_buf: &post_buf,
                    volume_buf: &volume_buf,
                    material_buf: &material_buf,
                    index_buf: &index_buf,
                    pool_buf: &pool_buf,
                    horizon_buf: &horizon_buf,
                    emitter_buf: &emitter_buf,
                    light_buf: &lights.buffer,
                    atlas_view: &atlas_view,
                    tint_view: &tint_view,
                    tex_sampler: &tex_sampler,
                    sampler: &sampler,
                    linear: &linear,
                    meter: &meter,
                },
                width.max(1),
                height.max(1),
            ),
            sampler,
            linear,
            knob_buf,
            post_buf,
            volume_buf,
            material_buf,
            index_buf,
            pool_buf,
            horizon_buf,
            emitter_buf,
            lights,
            pools,
            far_sun,
            far_sun_for: None,
            atlas_view,
            tint_view,
            tex_sampler,
            trace_bgl,
            cloud_bgl,
            post_bgl,
            blit_bgl,
            bloom_bgl,
            denoise_bgl,
            converge_bgl,
            trace_layout,
            cloud_layout,
            bloom_layout,
            denoise_layout,
            post_layout,
            blit_layout,
            converge_layout,
            samples: 0,
            stale: true,
            denoise: false,
            denoised: false,
            vram_bytes: 0,
            target_bytes_reported: 0,
            pipelines,
            shaders,
            meter,
        };

        let scene = (vol.index.len() + vol.pool.len() + mats.len() + horizon.len()) * 4
            + (r.emitter_buf.size() + r.lights.buffer.size()) as usize
            + assets.atlas.bytes()
            + (vol.biome_dims[0] * vol.biome_dims[1]) as usize * 4 * TINT_LAYERS as usize;
        r.target_bytes_reported = r.targets_bytes();
        r.vram_bytes = scene + r.target_bytes_reported;
        eprintln!(
            "volume: {}x{}x{} at {:?}   {} materials, atlas {:.0} MiB\n\
             {:.1} MiB scene + {:.1} MiB framebuffers  ->  {:.1} MiB on GPU",
            vol.dims[0],
            vol.dims[1],
            vol.dims[2],
            vol.min,
            assets.materials.len(),
            assets.atlas.bytes() as f64 / (1024.0 * 1024.0),
            scene as f64 / (1024.0 * 1024.0),
            r.targets_bytes() as f64 / (1024.0 * 1024.0),
            r.vram_bytes as f64 / (1024.0 * 1024.0),
        );
        Ok(r)
    }

    fn targets_bytes(&self) -> usize {
        let px = self.width as usize * self.height as usize;
        let cloud = (self.width / CLOUD_DIV).max(1) as usize * (self.height / CLOUD_DIV).max(1) as usize;
        // hdr + post at rgba16float, accum at rgba32float, the convergence
        // meter's one f32 per pixel and the denoiser's guides, plus what the
        // denoiser and the bloom chains pass through.
        px * 8 * 2 + px * 16 + px * 4 + px * 2 * denoise::GUIDE_BYTES as usize + cloud * 8
            + self.targets.denoiser.as_ref().map_or(0, Denoiser::bytes)
            + self.targets.bloom.bytes()
    }

    fn shared(&self) -> Shared<'_> {
        Shared {
            knob_buf: &self.knob_buf,
            post_buf: &self.post_buf,
            volume_buf: &self.volume_buf,
            material_buf: &self.material_buf,
            index_buf: &self.index_buf,
            pool_buf: &self.pool_buf,
            horizon_buf: &self.horizon_buf,
            emitter_buf: &self.emitter_buf,
            light_buf: &self.lights.buffer,
            atlas_view: &self.atlas_view,
            tint_view: &self.tint_view,
            tex_sampler: &self.tex_sampler,
            sampler: &self.sampler,
            linear: &self.linear,
            meter: &self.meter,
        }
    }

    fn bgls(&self) -> Bgls<'_> {
        Bgls {
            trace: &self.trace_bgl,
            cloud: &self.cloud_bgl,
            post: &self.post_bgl,
            blit: &self.blit_bgl,
            bloom: &self.bloom_bgl,
            converge: &self.converge_bgl,
        }
    }

    /// Discard the accumulated image, and with it whatever the meter last said
    /// about it. Every path that abandons the accumulation goes through here, so
    /// there is one place where those two facts cannot drift apart.
    fn mark_stale(&mut self) {
        self.stale = true;
        self.meter.reset();
    }

    /// Recompile on file change. On failure the previous pipelines stay bound and
    /// the diagnostic goes to the UI -- losing the window to a typo would make
    /// shader iteration miserable, and iteration is the whole point of the tool.
    pub fn reload_if_dirty(&mut self, gpu: &Gpu) {
        if !self.shaders.poll_dirty() {
            return;
        }
        let layouts = Layouts {
            trace: &self.trace_layout,
            clouds: &self.cloud_layout,
            bloom: &self.bloom_layout,
            denoise: &self.denoise_layout,
            post: &self.post_layout,
            blit: &self.blit_layout,
            converge: &self.converge_layout,
        };
        // Two entirely separate failure modes, and only one of them is a compile
        // error. A shader that composes cleanly but declares a binding the
        // pipeline layout does not have fails at pipeline creation instead, and
        // that surfaces as an uncaptured device error -- which panics, taking
        // the window with it. Adding a binding is exactly the kind of edit
        // someone makes mid-iteration, so the error scope is not optional if
        // "never lose the window to a typo" is to mean anything.
        let scope = gpu.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let built = build_pipelines(&gpu.device, &mut self.shaders, &layouts, gpu.surface_format);
        // Native wgpu validates at creation, so this future is already resolved.
        let invalid = pollster::block_on(scope.pop());

        let outcome = match (built, invalid) {
            (Ok(p), None) => Ok(p),
            (Ok(_), Some(e)) => Err(format!("pipeline validation failed:\n{e}")),
            (Err(e), _) => Err(e),
        };
        match outcome {
            Ok(p) => {
                self.pipelines = p;
                self.shaders.last_error = None;
                // A recompiled shader renders something different by definition,
                // so whatever has accumulated under the old one is not a partial
                // result of the new one.
                self.mark_stale();
                eprintln!("shaders reloaded");
            }
            Err(e) => {
                // Retained so the panel shows it; the previous pipelines stay bound.
                self.shaders.last_error = Some(e.clone());
                eprintln!("shader reload failed:\n{e}");
            }
        }
    }

    pub fn resize(&mut self, gpu: &Gpu, width: u32, height: u32) {
        if width == self.width && height == self.height {
            return;
        }
        self.width = width.max(1);
        self.height = height.max(1);
        self.targets = Targets::new(
            &gpu.device,
            &self.bgls(),
            &self.shared(),
            self.width,
            self.height,
        );
        // Framebuffer cost scales with the render target, so a HUD figure fixed
        // at the startup resolution would be wrong the moment the window moves.
        self.vram_bytes = self.vram_bytes - self.target_bytes_reported + self.targets_bytes();
        self.target_bytes_reported = self.targets_bytes();
        // The accumulation buffer is new memory, and nothing has written it yet.
        self.mark_stale();
    }

    /// The tonemapped, display-ready image. Linear: the swapchain is sRGB and
    /// applies the transfer function in hardware, and `capture` applies it by
    /// hand for exactly the same reason.
    pub fn post_texture(&self) -> &wgpu::Texture {
        &self.targets.post
    }

    pub fn samples(&self) -> u32 {
        self.samples
    }

    /// Discard the accumulated image. Call when the knobs the trace pass sees
    /// have changed.
    pub fn invalidate(&mut self) {
        self.mark_stale();
    }

    /// Whether the next frame will start a fresh accumulation. A render that has
    /// stopped because it converged reads this to notice that something -- a
    /// knob, a shader edit, a resize -- has made it unfinished again.
    pub fn stale(&self) -> bool {
        self.stale
    }

    /// Work out which block lights this view can see, before rendering it.
    pub fn wait_for_lights(&mut self, gpu: &Gpu, knobs: &GpuKnobs) {
        self.lights.wait_for(gpu, knobs, self.width as f32 / self.height as f32);
    }

    /// The same in the background, for a camera that may still be moving.
    pub fn follow_lights(&mut self, gpu: &Gpu, knobs: &GpuKnobs) {
        if self.lights.follow(gpu, knobs, self.width as f32 / self.height as f32) {
            self.invalidate();
        }
    }

    pub fn upload_knobs(&mut self, gpu: &Gpu, knobs: &GpuKnobs) -> Result<()> {
        let mut knobs = *knobs;
        let sun = (knobs.sun_dir, knobs.sun_cos_radius);
        if let Some(far) = self.far_sun.as_ref().filter(|_| self.far_sun_for != Some(sun)) {
            let table = far.table(sun.0.to_array(), sun.1.clamp(-1.0, 1.0).acos());
            gpu.queue.write_buffer(&self.horizon_buf, far.offset as u64 * 4, bytemuck::cast_slice(&table));
            self.far_sun_for = Some(sun);
        }
        knobs.cam_water = self.pools.surface_over(knobs.cam_pos.to_array()).unwrap_or(crate::knobs::DRY);
        let mut bytes = UniformBuffer::new(Vec::<u8>::new());
        bytes.write(&knobs)?;
        gpu.queue.write_buffer(&self.knob_buf, 0, &bytes.into_inner());
        Ok(())
    }

    fn make_denoiser(&mut self, device: &wgpu::Device) {
        if !self.denoise || self.targets.denoiser.is_some() {
            return;
        }
        let t = &self.targets;
        let inputs = denoise::Inputs {
            knobs: &self.knob_buf,
            accum: &t.accum,
            lum_m2: &t.lum_m2,
            guides: &t.guides,
            haze: &t.haze,
        };
        self.targets.denoiser =
            Some(Denoiser::new(device, &self.denoise_bgl, &inputs, &t.hdr_view, self.width, self.height));
        self.vram_bytes = self.vram_bytes - self.target_bytes_reported + self.targets_bytes();
        self.target_bytes_reported = self.targets_bytes();
    }

    pub fn upload_post(&mut self, gpu: &Gpu, post: &GpuPost) -> Result<()> {
        self.denoise = post.denoise != 0;
        self.make_denoiser(&gpu.device);
        let mut bytes = UniformBuffer::new(Vec::<u8>::new());
        bytes.write(post)?;
        gpu.queue.write_buffer(&self.post_buf, 0, &bytes.into_inner());
        Ok(())
    }

    /// Clouds, trace, bloom and post, in that order. Returns the number of
    /// samples now standing in the accumulation buffer.
    pub fn frame_passes(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> u32 {
        let samples = self.sample_passes(encoder, timestamp_writes);
        self.regrade_passes(encoder);
        samples
    }

    /// Take one more sample without grading it. An export looks at the picture
    /// once, at the end, so bloom and post for every sample on the way there is
    /// work nobody sees; it owes a [`Self::regrade_passes`] after the last.
    pub fn sample_passes(
        &mut self,
        encoder: &mut wgpu::CommandEncoder,
        timestamp_writes: Option<wgpu::ComputePassTimestampWrites<'_>>,
    ) -> u32 {
        let reset = self.stale;
        self.stale = false;
        self.denoised = false;
        self.samples = if reset { 1 } else { self.samples.saturating_add(1) };
        let frame = GpuFrame {
            index: self.samples - 1,
            reset: u32::from(reset),
        };
        let push = bytemuck::bytes_of(&frame);

        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("clouds"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.pipelines.clouds);
            pass.set_bind_group(0, &self.targets.cloud_bg, &[]);
            pass.set_immediates(0, push);
            let (cw, ch) = self.cloud_dims();
            pass.dispatch_workgroups(cw.div_ceil(8), ch.div_ceil(8), 1);
        }
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("trace"),
                timestamp_writes,
            });
            pass.set_pipeline(&self.pipelines.trace);
            pass.set_bind_group(0, &self.targets.trace_bg, &[]);
            pass.set_immediates(0, push);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }
        self.samples
    }

    /// Denoiser, bloom and post alone: everything downstream of the accumulated radiance.
    /// Separate from [`Self::frame_passes`] so a render that has stopped can
    /// still answer an exposure slider without taking another sample.
    pub fn regrade_passes(&mut self, encoder: &mut wgpu::CommandEncoder) {
        if let Some(denoiser) = &self.targets.denoiser {
            if self.denoise && !self.denoised {
                denoiser.record(encoder, &self.pipelines.denoise);
            } else if self.denoised && !self.denoise {
                denoiser.undo(encoder, &self.pipelines.denoise);
            }
        }
        self.denoised = self.denoise;
        self.targets.bloom.record(encoder, &self.pipelines.bloom);
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("post"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.pipelines.post);
        pass.set_bind_group(0, &self.targets.post_bg, &[]);
        pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
    }

    /// Measure how converged the accumulation is, leaving the result for
    /// `meter.latest` a frame or two from now. Pointless while the image is
    /// being discarded every frame, so the caller chooses when to spend it.
    pub fn stats_pass(&mut self, encoder: &mut wgpu::CommandEncoder) {
        self.meter
            .record(encoder, &self.pipelines.converge, &self.targets.converge_bg);
    }

    fn cloud_dims(&self) -> (u32, u32) {
        (
            (self.width / CLOUD_DIV).max(1),
            (self.height / CLOUD_DIV).max(1),
        )
    }

    pub fn blit_pass(&self, encoder: &mut wgpu::CommandEncoder, target: &wgpu::TextureView) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("blit"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                    store: wgpu::StoreOp::Store,
                },
            })],
            ..Default::default()
        });
        pass.set_pipeline(&self.pipelines.blit);
        pass.set_bind_group(0, &self.targets.blit_bg, &[]);
        pass.draw(0..3, 0..1);
    }
}

/// Resources that outlive a resize.
struct Shared<'a> {
    knob_buf: &'a wgpu::Buffer,
    post_buf: &'a wgpu::Buffer,
    volume_buf: &'a wgpu::Buffer,
    material_buf: &'a wgpu::Buffer,
    index_buf: &'a wgpu::Buffer,
    pool_buf: &'a wgpu::Buffer,
    horizon_buf: &'a wgpu::Buffer,
    emitter_buf: &'a wgpu::Buffer,
    light_buf: &'a wgpu::Buffer,
    atlas_view: &'a wgpu::TextureView,
    tint_view: &'a wgpu::TextureView,
    tex_sampler: &'a wgpu::Sampler,
    sampler: &'a wgpu::Sampler,
    linear: &'a wgpu::Sampler,
    /// Its fixed buffers are the far end of the convergence bind group, which
    /// has to be rebuilt with the accumulation it reads.
    meter: &'a Meter,
}

/// The layouts every per-resolution bind group is built against.
struct Bgls<'a> {
    trace: &'a wgpu::BindGroupLayout,
    cloud: &'a wgpu::BindGroupLayout,
    post: &'a wgpu::BindGroupLayout,
    blit: &'a wgpu::BindGroupLayout,
    bloom: &'a wgpu::BindGroupLayout,
    converge: &'a wgpu::BindGroupLayout,
}

impl Targets {
    fn new(device: &wgpu::Device, bgl: &Bgls<'_>, s: &Shared<'_>, width: u32, height: u32) -> Self {
        let storage_tex = |label: &str, w: u32, h: u32| {
            let t = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: HDR_FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
                view_formats: &[],
            });
            let v = t.create_view(&wgpu::TextureViewDescriptor::default());
            (t, v)
        };

        let (hdr, hdr_view) = storage_tex("hdr", width, height);
        let (post, post_view) = storage_tex("post", width, height);
        let (cloud, cloud_view) = storage_tex(
            "clouds",
            (width / CLOUD_DIV).max(1),
            (height / CLOUD_DIV).max(1),
        );

        let accum = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accum"),
            size: width as u64 * height as u64 * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let lum_m2 = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lum-m2"),
            size: width as u64 * height as u64 * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        let [guides, haze] = ["guides", "haze"].map(|label| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: Some(label),
                size: width as u64 * height as u64 * denoise::GUIDE_BYTES,
                usage: wgpu::BufferUsages::STORAGE,
                mapped_at_creation: false,
            })
        });

        let bloom = Bloom::new(device, bgl.bloom, &hdr_view, s.linear, s.post_buf, width, height);

        let trace_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("trace-bg"),
            layout: bgl.trace,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: s.knob_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry { binding: 2, resource: s.volume_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: s.material_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: s.index_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 5, resource: s.pool_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(s.atlas_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(s.tint_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::Sampler(s.tex_sampler),
                },
                wgpu::BindGroupEntry { binding: 9, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&cloud_view),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: s.horizon_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry { binding: 12, resource: lum_m2.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: s.emitter_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry { binding: 14, resource: s.light_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 15, resource: guides.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 16, resource: haze.as_entire_binding() },
            ],
        });

        let cloud_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("cloud-bg"),
            layout: bgl.cloud,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: s.knob_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&cloud_view),
                },
            ],
        });

        let post_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post-bg"),
            layout: bgl.post,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: s.post_buf.as_entire_binding() },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(bloom.output()),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(s.linear),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&post_view),
                },
            ],
        });

        let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit-bg"),
            layout: bgl.blit,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&post_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(s.sampler),
                },
            ],
        });

        let converge_bg = s.meter.bind_group(device, bgl.converge, &accum, &lum_m2, s.post_buf);

        Self {
            _hdr: hdr,
            hdr_view,
            post,
            _post_view: post_view,
            _cloud: cloud,
            _cloud_view: cloud_view,
            accum,
            lum_m2,
            guides,
            haze,
            denoiser: None,
            bloom,
            trace_bg,
            cloud_bg,
            post_bg,
            blit_bg,
            converge_bg,
        }
    }
}

fn sampled_entry(binding: u32, dim: wgpu::TextureViewDimension) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: dim,
            multisampled: false,
        },
        count: None,
    }
}

fn storage_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: HDR_FORMAT,
            view_dimension: wgpu::TextureViewDimension::D2,
        },
        count: None,
    }
}

fn buffer_entry(binding: u32, ty: wgpu::BufferBindingType, min: Option<wgpu::BufferSize>) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: min },
        count: None,
    }
}

fn trace_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let uniform = wgpu::BufferBindingType::Uniform;
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("trace-bgl"),
        entries: &[
            buffer_entry(0, uniform, Some(GpuKnobs::min_size())),
            storage_entry(1),
            buffer_entry(2, uniform, Some(GpuVolume::min_size())),
            buffer_entry(3, ro, None),
            buffer_entry(4, ro, None),
            buffer_entry(5, ro, None),
            sampled_entry(6, wgpu::TextureViewDimension::D2Array),
            sampled_entry(7, wgpu::TextureViewDimension::D2Array),
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            buffer_entry(9, wgpu::BufferBindingType::Storage { read_only: false }, None),
            sampled_entry(10, wgpu::TextureViewDimension::D2),
            buffer_entry(11, ro, None),
            buffer_entry(12, wgpu::BufferBindingType::Storage { read_only: false }, None),
            buffer_entry(13, ro, None),
            buffer_entry(14, ro, None),
            buffer_entry(15, wgpu::BufferBindingType::Storage { read_only: false }, None),
            buffer_entry(16, wgpu::BufferBindingType::Storage { read_only: false }, None),
        ],
    })
}

fn cloud_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cloud-bgl"),
        entries: &[
            buffer_entry(0, wgpu::BufferBindingType::Uniform, Some(GpuKnobs::min_size())),
            storage_entry(1),
        ],
    })
}

fn post_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("post-bgl"),
        entries: &[
            buffer_entry(0, wgpu::BufferBindingType::Uniform, Some(GpuPost::min_size())),
            sampled_entry(1, wgpu::TextureViewDimension::D2),
            sampled_entry(2, wgpu::TextureViewDimension::D2),
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            storage_entry(4),
        ],
    })
}

fn blit_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("blit-bgl"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::NonFiltering),
                count: None,
            },
        ],
    })
}

/// Layers of the biome tint texture: grass, foliage, dry foliage, water.
const TINT_LAYERS: u32 = 4;

/// Upload the atlas, one `write_texture` per mip level.
///
/// `Rgba8UnormSrgb` so the sampler decodes to linear in hardware and filters in
/// linear, which is what makes distant terrain the right brightness rather than
/// washed out.
fn upload_atlas(gpu: &Gpu, atlas: &mcassets::atlas::Atlas) -> wgpu::TextureView {
    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("block-atlas"),
        size: wgpu::Extent3d {
            width: mcassets::atlas::PAGE,
            height: mcassets::atlas::PAGE,
            depth_or_array_layers: atlas.layers,
        },
        mip_level_count: mcassets::atlas::MIPS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    for (m, data) in atlas.levels.iter().enumerate() {
        let w = mcassets::atlas::PAGE >> m;
        gpu.queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: m as u32,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(w * 4),
                rows_per_image: Some(w),
            },
            wgpu::Extent3d { width: w, height: w, depth_or_array_layers: atlas.layers },
        );
    }
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

/// Resolve the baked biome grid into per-cell tint colours.
///
/// Done on the CPU and sampled bilinearly rather than looked up per pixel from a
/// biome id: the interpolation is what softens biome boundaries, which is also
/// what Minecraft does, and it costs one texture fetch instead of two. `open`
/// is [`mcbake::water::openness`], one value per cell.
fn upload_tint(gpu: &Gpu, vol: &BrickVolume, assets: &Assets, open: &[u8]) -> wgpu::TextureView {
    let (w, h) = (vol.biome_dims[0].max(1), vol.biome_dims[1].max(1));
    let mut data = vec![0u8; (w * h * 4 * TINT_LAYERS) as usize];
    let plane = (w * h * 4) as usize;
    let enc = |c: f32| (c.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;

    for i in 0..(w * h) as usize {
        let id = vol.biomes.get(i).copied().unwrap_or(0);
        let t = assets.biomes.tint(id);
        for (layer, c) in [t.grass, t.foliage, t.dry_foliage, t.water].iter().enumerate() {
            let o = layer * plane + i * 4;
            data[o] = enc(c[0]);
            data[o + 1] = enc(c[1]);
            data[o + 2] = enc(c[2]);
            data[o + 3] = 255;
        }
        // Water is opaque to this texture too; its alpha says how open it is.
        data[(TINT_LAYERS as usize - 1) * plane + i * 4 + 3] = open.get(i).copied().unwrap_or(0);
    }

    let tex = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("biome-tint"),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: TINT_LAYERS },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    gpu.queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &tex,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        &data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(w * 4),
            rows_per_image: Some(h),
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: TINT_LAYERS },
    );
    tex.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        ..Default::default()
    })
}

struct Layouts<'a> {
    trace: &'a wgpu::PipelineLayout,
    clouds: &'a wgpu::PipelineLayout,
    bloom: &'a wgpu::PipelineLayout,
    denoise: &'a wgpu::PipelineLayout,
    post: &'a wgpu::PipelineLayout,
    blit: &'a wgpu::PipelineLayout,
    converge: &'a wgpu::PipelineLayout,
}

fn build_pipelines(
    device: &wgpu::Device,
    shaders: &mut ShaderSet,
    layouts: &Layouts<'_>,
    surface_format: wgpu::TextureFormat,
) -> Result<Pipelines, String> {
    let trace_mod = module_to_shader(device, shaders.compose("trace.wgsl")?);
    let cloud_mod = module_to_shader(device, shaders.compose("clouds.wgsl")?);
    let bloom_mod = module_to_shader(device, shaders.compose("bloom.wgsl")?);
    let denoise_mod = module_to_shader(device, shaders.compose("denoise.wgsl")?);
    let post_mod = module_to_shader(device, shaders.compose("post.wgsl")?);
    let blit_mod = module_to_shader(device, shaders.compose("blit.wgsl")?);
    let converge_mod = module_to_shader(device, shaders.compose("converge.wgsl")?);

    let compute = |label: &str, layout: &wgpu::PipelineLayout, module, entry: &str| {
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some(label),
            layout: Some(layout),
            module,
            entry_point: Some(entry),
            compilation_options: Default::default(),
            cache: None,
        })
    };

    let trace = compute("trace", layouts.trace, &trace_mod, "main");
    let clouds = compute("clouds", layouts.clouds, &cloud_mod, "main");
    let bloom = bloom::Pipelines {
        down_first: compute("bloom-down-first", layouts.bloom, &bloom_mod, "down_first"),
        down: compute("bloom-down", layouts.bloom, &bloom_mod, "down"),
        up: compute("bloom-up", layouts.bloom, &bloom_mod, "up"),
    };
    let denoise = denoise::Pipelines {
        prepare: compute("denoise-prepare", layouts.denoise, &denoise_mod, "prepare"),
        smooth: compute("denoise-smooth", layouts.denoise, &denoise_mod, "smooth_out"),
        finish: compute("denoise-finish", layouts.denoise, &denoise_mod, "finish"),
        restore: compute("denoise-restore", layouts.denoise, &denoise_mod, "restore"),
    };
    let post = compute("post", layouts.post, &post_mod, "main");
    let converge = convergence::Pipelines {
        reduce: compute("converge-reduce", layouts.converge, &converge_mod, "reduce"),
        finish: compute("converge-finish", layouts.converge, &converge_mod, "finish"),
    };

    let blit = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("blit"),
        layout: Some(layouts.blit),
        vertex: wgpu::VertexState {
            module: &blit_mod,
            entry_point: Some("vs"),
            buffers: &[],
            compilation_options: Default::default(),
        },
        fragment: Some(wgpu::FragmentState {
            module: &blit_mod,
            entry_point: Some("fs"),
            targets: &[Some(surface_format.into())],
            compilation_options: Default::default(),
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview_mask: None,
        cache: None,
    });

    Ok(Pipelines { clouds, trace, bloom, denoise, post, blit, converge })
}

#[cfg(test)]
mod light_grid_tests {
    use super::*;

    /// The shader decides whether a light is on a point's list by comparing
    /// cells, and weighs it by the answer. If the lists ever disagreed with that
    /// comparison, block lights would come out too bright or too dim.
    #[test]
    fn a_cell_lists_exactly_the_lights_within_one_cell_of_it() {
        let dims = [5u32, 3, 4];
        let lights = [[0, 0, 0], [4, 2, 3], [2, 1, 2], [2, 1, 2], [0, 2, 3], [3, 0, 1]];
        // The grid follows the light records, so it must not assume it is first.
        let mut w = vec![7u32; 9];
        light_grid(&lights, dims, &mut w);
        let grid = &w[9..];
        assert_eq!(grid[..4], [LIGHT_CELL, 5, 3, 4]);

        let cells = (dims[0] * dims[1] * dims[2]) as usize;
        let (starts, list) = grid[4..].split_at(cells + 1);
        assert_eq!(starts[cells] as usize, list.len());
        for z in 0..dims[2] {
            for y in 0..dims[1] {
                for x in 0..dims[0] {
                    let i = ((z * dims[1] + y) * dims[0] + x) as usize;
                    let got = &list[starts[i] as usize..starts[i + 1] as usize];
                    let want: Vec<u32> = (0u32..)
                        .zip(&lights)
                        .filter(|(_, l)| (0..3).all(|k| l[k].abs_diff([x, y, z][k]) <= 1))
                        .map(|(n, _)| n)
                        .collect();
                    assert_eq!(got, want, "cell {x},{y},{z}");
                }
            }
        }
    }

    #[test]
    fn a_window_without_lights_still_has_a_readable_grid() {
        let mut w = Vec::new();
        light_grid(&[], [2, 2, 2], &mut w);
        assert_eq!(w, [LIGHT_CELL, 2, 2, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    }
}
