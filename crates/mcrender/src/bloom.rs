//! Progressive-blur bloom: a downsample chain and a tent upsample back up it.
//!
//! Each level is its own texture rather than a mip of one. Mips would be tidier
//! on paper, but every pass here reads one level while writing another, and
//! separate textures make that trivially free of subresource aliasing questions
//! instead of resting on how wgpu happens to track overlapping views.

use crate::knobs::GpuPost;
use encase::ShaderType;

/// Levels in the chain, counting from half resolution. Must match
/// `BLOOM_LEVELS` in post.wgsl, which divides the summed chain back out.
pub const MIPS: u32 = 6;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

pub struct Pipelines {
    pub down_first: wgpu::ComputePipeline,
    pub down: wgpu::ComputePipeline,
    pub up: wgpu::ComputePipeline,
}

pub struct Bloom {
    dims: Vec<(u32, u32)>,
    /// Kept alive for their views; never touched directly after construction.
    _down_tex: Vec<wgpu::Texture>,
    _up_tex: Vec<wgpu::Texture>,
    up_views: Vec<wgpu::TextureView>,
    down_bgs: Vec<wgpu::BindGroup>,
    up_bgs: Vec<wgpu::BindGroup>,
}

fn level_dims(width: u32, height: u32, level: u32) -> (u32, u32) {
    (((width / 2) >> level).max(1), ((height / 2) >> level).max(1))
}

fn make_texture(device: &wgpu::Device, label: &str, w: u32, h: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    })
}

pub fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let sampled = |binding: u32| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bloom-bgl"),
        entries: &[
            sampled(0),
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: FORMAT,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 3,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: Some(GpuPost::min_size()),
                },
                count: None,
            },
            sampled(4),
        ],
    })
}

impl Bloom {
    pub fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        source: &wgpu::TextureView,
        sampler: &wgpu::Sampler,
        post: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> Self {
        let dims: Vec<(u32, u32)> = (0..MIPS).map(|i| level_dims(width, height, i)).collect();

        let down_tex: Vec<_> = dims
            .iter()
            .enumerate()
            .map(|(i, (w, h))| make_texture(device, &format!("bloom-down-{i}"), *w, *h))
            .collect();
        // The coarsest level is never an upsample target: the chain starts by
        // pulling it into the level below.
        let up_tex: Vec<_> = dims[..dims.len() - 1]
            .iter()
            .enumerate()
            .map(|(i, (w, h))| make_texture(device, &format!("bloom-up-{i}"), *w, *h))
            .collect();

        let view = |t: &wgpu::Texture| t.create_view(&wgpu::TextureViewDescriptor::default());
        let down_views: Vec<_> = down_tex.iter().map(view).collect();
        let up_views: Vec<_> = up_tex.iter().map(view).collect();

        let bg = |label: &str, lo: &wgpu::TextureView, dst: &wgpu::TextureView, hi: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some(label),
                layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(lo) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(dst) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: post.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(hi) },
                ],
            })
        };

        // Level 0 reads the full-resolution HDR image; every other level reads
        // the one above it. `hi` is unused by the downsample entry points.
        let down_bgs: Vec<_> = (0..MIPS as usize)
            .map(|i| {
                let lo = if i == 0 { source } else { &down_views[i - 1] };
                bg(&format!("bloom-down-bg-{i}"), lo, &down_views[i], lo)
            })
            .collect();

        // Upsample level i blends the coarser upsample result into this level's
        // downsample result. The coarsest step has no upsample above it yet, so
        // it pulls straight from the end of the downsample chain.
        let up_bgs: Vec<_> = (0..up_views.len())
            .map(|i| {
                let lo = if i + 1 == up_views.len() { &down_views[i + 1] } else { &up_views[i + 1] };
                bg(&format!("bloom-up-bg-{i}"), lo, &up_views[i], &down_views[i])
            })
            .collect();

        Self {
            dims,
            _down_tex: down_tex,
            _up_tex: up_tex,
            up_views,
            down_bgs,
            up_bgs,
        }
    }

    /// The finished bloom, at half the render resolution.
    pub fn output(&self) -> &wgpu::TextureView {
        &self.up_views[0]
    }

    /// One compute pass per level rather than one pass with many dispatches:
    /// WebGPU's usage scopes are per-pass, so separate passes are what actually
    /// guarantees each level sees the finished level before it.
    pub fn record(&self, encoder: &mut wgpu::CommandEncoder, p: &Pipelines) {
        for (i, bg) in self.down_bgs.iter().enumerate() {
            let pipeline = if i == 0 { &p.down_first } else { &p.down };
            self.dispatch(encoder, "bloom-down", pipeline, bg, self.dims[i]);
        }
        for i in (0..self.up_bgs.len()).rev() {
            self.dispatch(encoder, "bloom-up", &p.up, &self.up_bgs[i], self.dims[i]);
        }
    }

    fn dispatch(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        label: &str,
        pipeline: &wgpu::ComputePipeline,
        bg: &wgpu::BindGroup,
        (w, h): (u32, u32),
    ) {
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some(label),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bg, &[]);
        pass.dispatch_workgroups(w.div_ceil(8), h.div_ceil(8), 1);
    }

    pub fn bytes(&self) -> usize {
        // rgba16float, down chain plus up chain.
        let px: usize = self.dims.iter().map(|(w, h)| *w as usize * *h as usize).sum();
        let up: usize = self.dims[..self.dims.len() - 1]
            .iter()
            .map(|(w, h)| *w as usize * *h as usize)
            .sum();
        (px + up) * 8
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_chain_halves_down_to_a_single_pixel_without_ever_reaching_zero() {
        // A zero-sized texture is a validation error, and 1080p/2 >> 5 is 16 --
        // fine -- but a narrow window is not: 64 wide reaches 0 at level 6.
        for (w, h) in [(1920, 1080), (64, 64), (16, 9), (1, 1)] {
            for level in 0..MIPS {
                let (lw, lh) = level_dims(w, h, level);
                assert!(lw >= 1 && lh >= 1, "{w}x{h} level {level} -> {lw}x{lh}");
            }
        }
    }
}
