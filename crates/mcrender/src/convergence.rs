//! How much of the accumulated image is still noise, and how long the rest of
//! it will take.
//!
//! Every other quality decision in this project is made by eye: the sample
//! counter says 400 and nothing says whether 400 was enough or whether the last
//! 300 changed a single pixel. This turns that into a number by keeping a second
//! moment per pixel -- `accum` has room for a sum and a count and nothing else
//! -- reducing it to a standard error, and extrapolating along Monte Carlo's
//! `1/sqrt(N)`.
//!
//! Readback is non-blocking for the same reason [`crate::timing`] is: the ETA is
//! built from measured frame time, and a blocking map would serialise CPU and
//! GPU and change the number it is built from.

use crate::knobs::GpuPost;
use encase::ShaderType;
use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc::{channel, Receiver, Sender},
        Arc,
    },
    time::Duration,
};

/// Workgroups the reduce stage launches. Must match `GROUPS` in converge.wgsl,
/// which also sizes the second stage's thread count.
const GROUPS: u32 = 256;

/// Bytes of the single reduced result: two sums, a count, a sample count.
const STATS_BYTES: u64 = 16;

/// Below this many samples the variance estimate is itself too noisy to
/// extrapolate from, and the honest answer is that there is not one yet. An ETA
/// reading "4 days" for the first second is worse than no ETA at all.
pub const MIN_SAMPLES: u32 = 16;

pub struct Pipelines {
    pub reduce: wgpu::ComputePipeline,
    pub finish: wgpu::ComputePipeline,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Estimate {
    /// Samples the measurement was taken at, carried back with the sums rather
    /// than read off the CPU counter, which by then has moved on.
    pub samples: u32,
    /// RMS error still left in the *displayed* image against its own converged
    /// limit, in sRGB units where 1.0 is full scale. Directly comparable to
    /// what `magick compare -metric RMSE` reports between two renders, which is
    /// how it was checked.
    pub rmse: f32,
    /// Fraction of pixels that would still move by more than one 8-bit code
    /// value. An RMS says how grainy the image is on average; this says whether
    /// what is left is spread over the frame or concentrated in a few pixels.
    pub noisy_frac: f32,
}

impl Estimate {
    /// `raw` is the reduced `(sum of squared display errors, noisy count, pixel
    /// count, sample count)`.
    fn from_raw(raw: [f32; 4]) -> Option<Self> {
        let (samples, pixels) = (raw[3] as u32, raw[2]);
        // One sample has no spread to measure, which is "ask again later"
        // rather than an error of zero. The range test rather than a bare
        // comparison so a NaN out of an unwritten buffer fails it too.
        if samples < 2 || !(1.0..=f32::MAX).contains(&pixels) {
            return None;
        }
        Some(Self {
            samples,
            rmse: (raw[0] / pixels).max(0.0).sqrt(),
            noisy_frac: raw[1] / pixels,
        })
    }
}

/// Samples still needed to reach `target`, or `None` while it is too early to
/// say. Monte Carlo error falls as `1/sqrt(N)`, so quartering it costs sixteen
/// times the samples -- which is why this is worth showing rather than leaving
/// the user to guess from a counter.
pub fn samples_remaining(e: &Estimate, target: f32) -> Option<u32> {
    if e.samples < MIN_SAMPLES {
        return None;
    }
    if e.rmse <= target {
        return Some(0);
    }
    let ratio = f64::from(e.rmse) / f64::from(target).max(1e-9);
    let need = f64::from(e.samples) * ratio * ratio;
    Some((need - f64::from(e.samples)).clamp(0.0, f64::from(u32::MAX)) as u32)
}

/// One frame is one sample, so wall-clock frame time is the conversion.
pub fn eta(remaining: u32, frame_ms: f32) -> Duration {
    let secs = f64::from(remaining) * f64::from(frame_ms.max(0.0)) / 1000.0;
    Duration::from_secs_f64(secs.clamp(0.0, 1e9))
}

pub fn human(d: Duration) -> String {
    let s = d.as_secs();
    match s {
        0..=59 => format!("{s} s"),
        60..=3599 => format!("{} m {:02} s", s / 60, s % 60),
        _ => format!("{} h {:02} m", s / 3600, (s / 60) % 60),
    }
}

pub struct Meter {
    /// One partial sum per workgroup of the first stage.
    partials: wgpu::Buffer,
    stats: wgpu::Buffer,
    readback: wgpu::Buffer,
    inflight: Arc<AtomicBool>,
    tx: Sender<()>,
    rx: Receiver<()>,
    pub latest: Option<Estimate>,
}

impl Meter {
    pub fn new(device: &wgpu::Device) -> Self {
        let partials = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("converge-partials"),
            size: u64::from(GROUPS) * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let stats = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("converge-stats"),
            size: STATS_BYTES,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("converge-readback"),
            size: STATS_BYTES,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let (tx, rx) = channel();
        Self { partials, stats, readback, inflight: Arc::new(AtomicBool::new(false)), tx, rx, latest: None }
    }

    /// Whatever was measured no longer describes what is in the buffer.
    pub fn reset(&mut self) {
        self.latest = None;
    }

    pub fn bind_group(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        accum: &wgpu::Buffer,
        lum_m2: &wgpu::Buffer,
        post: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("converge-bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: accum.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: lum_m2.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: self.partials.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: self.stats.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: post.as_entire_binding() },
            ],
        })
    }

    /// Collect a previous frame's result, then record this frame's reduction and
    /// queue its copy. Call once per measured frame with the frame's encoder.
    pub fn record(&mut self, encoder: &mut wgpu::CommandEncoder, p: &Pipelines, bg: &wgpu::BindGroup) {
        if self.rx.try_recv().is_ok() {
            {
                let view = self.readback.slice(..).get_mapped_range();
                let raw: &[f32] = bytemuck::cast_slice(&view);
                self.latest = Estimate::from_raw([raw[0], raw[1], raw[2], raw[3]]);
            }
            self.readback.unmap();
            self.inflight.store(false, Ordering::Release);
        }

        // Two passes, not two dispatches in one: the second stage reads what the
        // first wrote, and WebGPU's usage scopes are per-pass, so a pass boundary
        // is what actually orders them. Same reason bloom records a pass a level.
        for (label, pipeline, groups) in [
            ("converge-reduce", &p.reduce, GROUPS),
            ("converge-finish", &p.finish, 1),
        ] {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some(label),
                timestamp_writes: None,
            });
            pass.set_pipeline(pipeline);
            pass.set_bind_group(0, bg, &[]);
            pass.dispatch_workgroups(groups, 1, 1);
        }

        if !self.inflight.load(Ordering::Acquire) {
            encoder.copy_buffer_to_buffer(&self.stats, 0, &self.readback, 0, STATS_BYTES);
        }
    }

    /// Call after submitting the encoder.
    pub fn after_submit(&self) {
        if self.inflight.swap(true, Ordering::AcqRel) {
            return; // a map is already outstanding
        }
        let tx = self.tx.clone();
        let flag = self.inflight.clone();
        self.readback.slice(..).map_async(wgpu::MapMode::Read, move |res| {
            if res.is_ok() {
                let _ = tx.send(());
            } else {
                flag.store(false, Ordering::Release);
            }
        });
    }

    /// Read the result with the device driven to completion. Only for the
    /// headless path, where there is no next frame to read it on and stalling is
    /// exactly what is wanted.
    pub fn read_blocking(&mut self, device: &wgpu::Device) -> anyhow::Result<Option<Estimate>> {
        self.readback.slice(..).map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        {
            let view = self.readback.slice(..).get_mapped_range();
            let raw: &[f32] = bytemuck::cast_slice(&view);
            self.latest = Estimate::from_raw([raw[0], raw[1], raw[2], raw[3]]);
        }
        self.readback.unmap();
        Ok(self.latest)
    }
}

pub fn bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let buffer = |binding: u32, ty, min| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty, has_dynamic_offset: false, min_binding_size: min },
        count: None,
    };
    let storage = |read_only| wgpu::BufferBindingType::Storage { read_only };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("converge-bgl"),
        entries: &[
            buffer(0, storage(true), None),
            buffer(1, storage(true), None),
            buffer(2, storage(false), None),
            buffer(3, storage(false), None),
            buffer(4, wgpu::BufferBindingType::Uniform, Some(GpuPost::min_size())),
        ],
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(samples: u32, rmse: f32) -> Estimate {
        Estimate { samples, rmse, noisy_frac: 0.0 }
    }

    #[test]
    fn halving_the_target_error_asks_for_four_times_the_samples() {
        // The whole ETA rests on error falling as 1/sqrt(N). If this ratio is
        // not four, the progress bar lies about everything past the halfway mark.
        let e = at(100, 0.01);
        let coarse = samples_remaining(&e, 0.005).unwrap();
        let fine = samples_remaining(&e, 0.0025).unwrap();
        assert_eq!(coarse, 300, "0.01 -> 0.005 is 4x the samples, minus the 100 already taken");
        assert_eq!(fine, 1500, "0.01 -> 0.0025 is 16x");
        assert!((fine + 100) as f32 / (coarse + 100) as f32 - 4.0 < 1e-3);
    }

    #[test]
    fn an_image_already_at_target_asks_for_nothing_more() {
        assert_eq!(samples_remaining(&at(100, 0.002), 0.0025), Some(0));
        assert_eq!(samples_remaining(&at(100, 0.0), 0.0025), Some(0));
    }

    #[test]
    fn there_is_no_estimate_before_the_variance_itself_is_measurable() {
        // A handful of samples gives a variance estimate with enormous spread of
        // its own; extrapolating from it produces an ETA in days that then
        // collapses, which reads as a broken meter rather than an early one.
        assert_eq!(samples_remaining(&at(MIN_SAMPLES - 1, 0.5), 0.0025), None);
        assert!(samples_remaining(&at(MIN_SAMPLES, 0.5), 0.0025).is_some());
    }

    #[test]
    fn a_hostile_target_cannot_overflow_the_sample_count_or_the_clock() {
        // The target is a UI slider today, but nothing stops a zero reaching
        // here, and `Duration::from_secs_f64` panics rather than saturating.
        let n = samples_remaining(&at(64, 1.0), 0.0).unwrap();
        assert_eq!(n, u32::MAX);
        let d = eta(n, 33.0);
        assert!(d.as_secs() > 0 && d.as_secs() < 2_000_000_000);
        assert_eq!(eta(0, f32::NAN), Duration::ZERO);
    }

    #[test]
    fn a_reduction_with_nothing_in_it_yet_reports_no_estimate() {
        // A single sample has no spread to measure, and a zero pixel count is
        // what a readback collected before anything ran looks like. Both are
        // "ask again later" rather than an error of zero.
        assert_eq!(Estimate::from_raw([0.04, 7.0, 100.0, 1.0]), None);
        assert_eq!(Estimate::from_raw([0.04, 7.0, 0.0, 128.0]), None);
    }

    #[test]
    fn the_reduced_sums_become_a_display_rmse_and_a_noisy_fraction() {
        // 100 pixels, summed squared display error 0.04, 7 of them still moving
        // by more than a code value.
        let e = Estimate::from_raw([0.04, 7.0, 100.0, 128.0]).unwrap();
        assert_eq!(e.samples, 128);
        // sqrt(0.04/100) = 0.02, i.e. 2% of full scale.
        assert!((e.rmse - 0.02).abs() < 1e-6, "{}", e.rmse);
        assert!((e.noisy_frac - 0.07).abs() < 1e-6);
    }

    #[test]
    fn durations_read_as_durations() {
        assert_eq!(human(Duration::from_secs(9)), "9 s");
        assert_eq!(human(Duration::from_secs(69)), "1 m 09 s");
        assert_eq!(human(Duration::from_secs(3661)), "1 h 01 m");
    }
}
