use anyhow::{bail, Context, Result};
use std::sync::Arc;
use winit::window::Window;

pub struct Gpu {
    /// Held, not read: the surface borrows from the instance, and the adapter is
    /// what the device was created from. Dropping either invalidates the device.
    #[allow(dead_code)]
    pub instance: wgpu::Instance,
    #[allow(dead_code)]
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    /// Absent when running headless for `shoot`.
    pub surface: Option<wgpu::Surface<'static>>,
    pub surface_format: wgpu::TextureFormat,
    pub timestamps: bool,
}

/// Set to bypass the discrete-GPU requirement. Only useful for headless CI.
const ALLOW_SOFTWARE: &str = "MCRENDER_ALLOW_SOFTWARE";

impl Gpu {
    pub async fn new(window: Arc<Window>) -> Result<Self> {
        Self::build(Some(window)).await
    }

    /// No window, no surface: used by `shoot` to render straight to a file.
    pub async fn headless() -> Result<Self> {
        Self::build(None).await
    }

    async fn build(window: Option<Arc<Window>>) -> Result<Self> {
        // wgpu 29 wants the display handle at instance creation so the Wayland/X11
        // connection is shared with the surface rather than opened twice.
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..match &window {
                Some(w) => wgpu::InstanceDescriptor::new_with_display_handle_from_env(
                    Box::new(w.clone()),
                ),
                None => wgpu::InstanceDescriptor::new_without_display_handle_from_env(),
            }
        });

        let surface = match &window {
            Some(w) => Some(
                instance
                    .create_surface(w.clone())
                    .context("creating surface")?,
            ),
            None => None,
        };

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: surface.as_ref(),
                force_fallback_adapter: false,
            })
            .await
            .context("no Vulkan adapter")?;

        let info = adapter.get_info();

        // llvmpipe is enumerable on this machine and reports maxStorageBufferRange
        // = 128 MiB -- exactly the cap that requesting adapter.limits() exists to
        // lift. Picking it silently would cap the brick pool at 128 MiB and the
        // failure would surface much later as an inscrutable validation error.
        if info.device_type != wgpu::DeviceType::DiscreteGpu && std::env::var(ALLOW_SOFTWARE).is_err() {
            bail!(
                "refusing to run on non-discrete adapter {:?} ({:?}, {:?} backend).\n\
                 Set {ALLOW_SOFTWARE}=1 to override.",
                info.name,
                info.device_type,
                info.backend,
            );
        }

        // The adapter's real limits, not wgpu's conservative defaults: this is what
        // turns the 128 MiB default storage-buffer binding cap into the driver's
        // 4 GiB-1, so the brick pool needs no splitting across bindings.
        let limits = adapter.limits();

        // wgpu 29 renamed push constants to "immediate data" (WebGPU spec wording);
        // this is the small per-frame channel for the frame index, so the big
        // knob struct is only rewritten when a knob actually moves -- which is
        // also what lets the accumulation reset be one equality test on it.
        let wanted = wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::IMMEDIATES;
        let features = adapter.features() & wanted;
        let timestamps = features.contains(wgpu::Features::TIMESTAMP_QUERY);

        // Masking with the adapter's features silently drops anything missing,
        // and a missing IMMEDIATES would surface much later as a pipeline layout
        // that will not validate. Say so here, with the device that lacks it.
        if !features.contains(wgpu::Features::IMMEDIATES) {
            bail!(
                "adapter {:?} ({:?} backend) does not support immediate data \
                 (push constants), which the trace pass needs for its frame index.",
                info.name,
                info.backend,
            );
        }

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("mcrender"),
                required_features: features,
                required_limits: limits.clone(),
                memory_hints: wgpu::MemoryHints::Performance,
                ..Default::default()
            })
            .await
            .context("requesting device")?;

        let surface_format = match &surface {
            Some(s) => {
                let caps = s.get_capabilities(&adapter);
                caps.formats
                    .iter()
                    .copied()
                    .find(|f| f.is_srgb())
                    .unwrap_or(caps.formats[0])
            }
            None => wgpu::TextureFormat::Rgba8UnormSrgb,
        };

        eprintln!(
            "gpu: {} ({:?})\n     storage buffer binding max {:.2} GiB, workgroup storage {} KiB, timestamps {}",
            info.name,
            info.backend,
            limits.max_storage_buffer_binding_size as f64 / (1024.0 * 1024.0 * 1024.0),
            limits.max_compute_workgroup_storage_size / 1024,
            timestamps,
        );

        Ok(Self {
            instance,
            adapter,
            device,
            queue,
            surface,
            surface_format,
            timestamps,
        })
    }

    pub fn configure_surface(&self, width: u32, height: u32) {
        let Some(surface) = &self.surface else { return };
        surface.configure(
            &self.device,
            &wgpu::SurfaceConfiguration {
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
                format: self.surface_format,
                width: width.max(1),
                height: height.max(1),
                present_mode: wgpu::PresentMode::AutoVsync,
                alpha_mode: wgpu::CompositeAlphaMode::Auto,
                view_formats: vec![],
                desired_maximum_frame_latency: 2,
            },
        );
    }
}
