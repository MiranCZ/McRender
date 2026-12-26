//! The denoiser: a few passes between the accumulated image and the bloom, each
//! smoothing over twice the distance of the one before. What they do is in
//! `denoise.wgsl`; here is only where they read and write.

use crate::knobs::GpuKnobs;
use encase::ShaderType;

/// Smoothing passes. The last reaches 2 * 2^(PASSES-1) pixels each way.
const PASSES: u32 = 5;
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Bytes per pixel of each of the two buffers the trace pass keeps for this: the
/// guides and the haze.
pub const GUIDE_BYTES: u64 = 16;

pub struct Pipelines {
    pub prepare: wgpu::ComputePipeline,
    pub smooth: wgpu::ComputePipeline,
    pub finish: wgpu::ComputePipeline,
    pub restore: wgpu::ComputePipeline,
}

/// What the passes read besides each other's output.
pub struct Inputs<'a> {
    pub knobs: &'a wgpu::Buffer,
    pub accum: &'a wgpu::Buffer,
    pub lum_m2: &'a wgpu::Buffer,
    pub guides: &'a wgpu::Buffer,
    pub haze: &'a wgpu::Buffer,
}

pub struct Denoiser {
    dims: (u32, u32),
    /// Kept alive for their views.
    _tex: [wgpu::Texture; 5],
    /// Reading one of the two textures and writing the other.
    across: [wgpu::BindGroup; 2],
    /// Writing the image, from the texture the last pass left its result in.
    out: wgpu::BindGroup,
}

pub fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty,
        count: None,
    };
    let buffer = |ty, min_binding_size| wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size };
    let ro = wgpu::BufferBindingType::Storage { read_only: true };
    let sampled = wgpu::BindingType::Texture {
        sample_type: wgpu::TextureSampleType::Float { filterable: false },
        view_dimension: wgpu::TextureViewDimension::D2,
        multisampled: false,
    };
    let storage = wgpu::BindingType::StorageTexture {
        access: wgpu::StorageTextureAccess::WriteOnly,
        format: FORMAT,
        view_dimension: wgpu::TextureViewDimension::D2,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("denoise-bgl"),
        entries: &[
            entry(0, buffer(wgpu::BufferBindingType::Uniform, Some(GpuKnobs::min_size()))),
            entry(1, buffer(ro, None)),
            entry(2, buffer(ro, None)),
            entry(3, buffer(ro, None)),
            entry(4, sampled),
            entry(5, storage),
            entry(6, sampled),
            entry(7, storage),
            entry(8, buffer(ro, None)),
        ],
    })
}

impl Denoiser {
    /// `image` is what the bloom and the grade read: the trace pass writes the
    /// raw mean there, and [`Self::record`] the smoothed one over it.
    pub fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        inputs: &Inputs<'_>,
        image: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Self {
        let tex = ["light-a", "light-b", "haze-a", "haze-b", "haze-unused"].map(|label| {
            // The passes that write the image write no haze, but the slot is there.
            let (width, height) = if label == "haze-unused" { (1, 1) } else { (width, height) };
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: FORMAT,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        });
        let [a, b, ha, hb, unused] = [0, 1, 2, 3, 4].map(|i: usize| tex[i].create_view(&wgpu::TextureViewDescriptor::default()));
        let bg = |label, src: [_; 2], dst: [_; 2]| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: inputs.knobs.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: inputs.accum.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 2, resource: inputs.lum_m2.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 3, resource: inputs.guides.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(src[0]) },
                    wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(dst[0]) },
                    wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(src[1]) },
                    wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(dst[1]) },
                    wgpu::BindGroupEntry { binding: 8, resource: inputs.haze.as_entire_binding() },
                ],
            })
        };
        // `prepare` writes a, and each pass after it swaps the two.
        let last = if PASSES % 2 == 0 { [&a, &ha] } else { [&b, &hb] };
        Self {
            dims: (width, height),
            across: [bg("denoise-ab", [&a, &ha], [&b, &hb]), bg("denoise-ba", [&b, &hb], [&a, &ha])],
            out: bg("denoise-out", last, [image, &unused]),
            _tex: tex,
        }
    }

    pub fn record(&self, encoder: &mut wgpu::CommandEncoder, p: &Pipelines) {
        self.dispatch(encoder, &p.prepare, &self.across[1], 0);
        for i in 0..PASSES {
            self.dispatch(encoder, &p.smooth, &self.across[(i % 2) as usize], 1 << i);
        }
        self.dispatch(encoder, &p.finish, &self.out, 0);
    }

    /// Put the raw mean back, for a denoiser that was just switched off over an
    /// image that takes no more samples.
    pub fn undo(&self, encoder: &mut wgpu::CommandEncoder, p: &Pipelines) {
        self.dispatch(encoder, &p.restore, &self.out, 0);
    }

    /// A pass each, so that every one sees the one before it finished.
    fn dispatch(&self, encoder: &mut wgpu::CommandEncoder, pipeline: &wgpu::ComputePipeline, bg: &wgpu::BindGroup, step: u32) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("denoise"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.set_immediates(0, &step.to_ne_bytes());
        pass.dispatch_workgroups(self.dims.0.div_ceil(8), self.dims.1.div_ceil(8), 1);
    }

    pub fn bytes(&self) -> usize {
        self.dims.0 as usize * self.dims.1 as usize * 8 * 4
    }
}
