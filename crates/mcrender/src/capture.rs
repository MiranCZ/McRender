//! Render headlessly and write a PNG.
//!
//! The readback is of the *post* pass, not the raw HDR image, so exposure, bloom
//! and the tonemap are the same code the window runs. All that is left on the CPU
//! is the sRGB transfer function -- which the windowed path gets from the sRGB
//! swapchain, and which is a fixed standard rather than a thing that can drift.

use crate::{
    convergence::Estimate,
    gpu::Gpu,
    knobs::{GpuKnobs, GpuPost},
    preset::{Provenance, PNG_KEYWORD},
    renderer::Renderer,
};
use anyhow::{Context, Result};
use std::path::Path;

/// IEEE half -> f32. Avoids pulling in `half` for one readback path.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = if bits >> 15 == 1 { -1.0f32 } else { 1.0 };
    let exp = ((bits >> 10) & 0x1f) as i32;
    let frac = (bits & 0x3ff) as f32;
    let mag = match exp {
        0 => frac * 2f32.powi(-24), // subnormal
        31 => f32::INFINITY,
        _ => (1.0 + frac / 1024.0) * 2f32.powi(exp - 15),
    };
    sign * mag
}

/// Linear -> sRGB, IEC 61966-2-1.
fn linear_to_srgb(c: f32) -> f32 {
    if c <= 0.003_130_8 {
        12.92 * c
    } else {
        1.055 * c.powf(1.0 / 2.4) - 0.055
    }
}

pub struct Shot<'a> {
    pub knobs: &'a GpuKnobs,
    pub post: &'a GpuPost,
    /// Samples to accumulate before reading back. One is what an interactive
    /// frame looks like; a few hundred is what a finished still looks like.
    pub samples: u32,
    pub provenance: Option<&'a Provenance>,
}

/// Accumulate `samples` frames, then read the tonemapped image back.
pub fn shoot(gpu: &Gpu, renderer: &mut Renderer, shot: &Shot<'_>, out: &Path) -> Result<()> {
    // Before the samples rather than after: a name that cannot be written should
    // not cost the render.
    prepare_out(out)?;
    renderer.upload_knobs(gpu, shot.knobs)?;
    renderer.wait_for_lights(gpu, shot.knobs);
    renderer.upload_post(gpu, shot.post)?;
    renderer.invalidate();
    accumulate(gpu, renderer, shot.samples.max(1))?;
    save_png(gpu, renderer, shot.provenance, out)
}

fn accumulate(gpu: &Gpu, renderer: &mut Renderer, samples: u32) -> Result<()> {
    let started = std::time::Instant::now();
    for i in 0..samples {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("sample") });
        renderer.sample_passes(&mut encoder, None);
        if i + 1 == samples {
            renderer.regrade_passes(&mut encoder);
        }
        gpu.queue.submit([encoder.finish()]);
        // Draining periodically rather than never: a few hundred queued frames
        // is a few hundred frames of command buffers and staging memory held at
        // once, and the driver has no reason to bound it for us.
        if i % 32 == 31 {
            gpu.device
                .poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
            eprint!("\r  {} / {samples} samples", i + 1);
        }
    }
    if samples > 32 {
        eprintln!(
            "\r  {samples} samples in {:.1}s          ",
            started.elapsed().as_secs_f32()
        );
    }
    Ok(())
}

/// Measure how converged whatever is in the accumulation buffer is.
///
/// The viewer reads this a frame or two late so it never stalls; here there is
/// no next frame to read it on, and a stall costs nothing. Exists so the
/// estimator can be checked against a real RMSE ladder from the command line
/// rather than believed because the maths looks right.
pub fn measure(gpu: &Gpu, renderer: &mut Renderer) -> Result<Option<Estimate>> {
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("stats") });
    renderer.stats_pass(&mut encoder);
    gpu.queue.submit([encoder.finish()]);
    renderer.meter.read_blocking(&gpu.device)
}

/// Read back whatever the post pass last produced and write it out. Separate
/// from [`shoot`] so the viewer can export the image already on screen instead of
/// re-rendering it.
pub fn save_png(
    gpu: &Gpu,
    renderer: &Renderer,
    provenance: Option<&Provenance>,
    out: &Path,
) -> Result<()> {
    let (w, h) = (renderer.width, renderer.height);
    let rgb = read_rgb(gpu, renderer)?;
    write_png(out, w, h, &rgb, provenance)?;
    eprintln!(
        "wrote {} ({w}x{h}, {} spp{})",
        out.display(),
        renderer.samples(),
        if provenance.is_some() { ", provenance embedded" } else { "" }
    );
    Ok(())
}

/// Write 8-bit sRGB pixels, making the folder they go in if it is not there.
///
/// Encoded in memory first, so that a failure leaves no half-written image
/// behind and none is lost in a destructor, where a file has nobody to tell.
pub fn write_png(
    out: &Path,
    w: u32,
    h: u32,
    rgb: &[u8],
    provenance: Option<&Provenance>,
) -> Result<()> {
    prepare_out(out)?;
    let mut bytes = Vec::new();
    let mut enc = png::Encoder::new(&mut bytes, w, h);
    enc.set_color(png::ColorType::Rgb);
    enc.set_depth(png::BitDepth::Eight);
    if let Some(p) = provenance {
        // Compressed: the JSON is a couple of kilobytes and deflates to a third.
        enc.add_ztxt_chunk(PNG_KEYWORD.to_string(), p.to_json())?;
    }
    let mut writer = enc.write_header().context("encoding the PNG")?;
    writer.write_image_data(rgb).context("encoding the PNG")?;
    writer.finish().context("encoding the PNG")?;
    std::fs::write(out, bytes).with_context(|| format!("writing {}", out.display()))
}

/// Check that `out` can name a file, and make the folder it goes in.
fn prepare_out(out: &Path) -> Result<()> {
    if cfg!(windows) {
        if let Some(c) = forbidden_on_windows(&out.to_string_lossy()) {
            anyhow::bail!("{}: Windows does not allow {c:?} in a file name", out.display());
        }
    }
    match out.parent() {
        Some(dir) => std::fs::create_dir_all(dir)
            .with_context(|| format!("creating {}", dir.display())),
        None => Ok(()),
    }
}

/// The first character of `path` that Windows would not take in a file name.
///
/// Most of them fail by themselves, if obscurely. A colon does not: `12:30.png`
/// is a hidden stream called `30.png` on an empty file called `12`, and writing
/// it succeeds.
fn forbidden_on_windows(path: &str) -> Option<char> {
    let path = path.strip_prefix(r"\\?\").unwrap_or(path);
    let mut chars = path.chars();
    let rest = match (chars.next(), chars.next()) {
        (Some(d), Some(':')) if d.is_ascii_alphabetic() => chars.as_str(),
        _ => path,
    };
    rest.chars().find(|c| c.is_control() || r#"<>:"|?*"#.contains(*c))
}

/// Accumulate `shot` and return the display-ready 8-bit sRGB pixels, row-major,
/// without writing anything.
pub fn render_rgb(gpu: &Gpu, renderer: &mut Renderer, shot: &Shot<'_>) -> Result<Vec<u8>> {
    renderer.upload_knobs(gpu, shot.knobs)?;
    renderer.wait_for_lights(gpu, shot.knobs);
    renderer.upload_post(gpu, shot.post)?;
    renderer.invalidate();
    accumulate(gpu, renderer, shot.samples.max(1))?;
    read_rgb(gpu, renderer)
}

/// The post pass's last image as 8-bit sRGB, row-major.
pub fn read_rgb(gpu: &Gpu, renderer: &Renderer) -> Result<Vec<u8>> {
    let (w, h) = (renderer.width, renderer.height);
    // Buffer rows must be a multiple of 256 bytes; the copy is padded and the
    // padding is dropped again when the rows are read back.
    let unpadded = w as usize * 8; // rgba16float
    let padded = unpadded.div_ceil(256) * 256;

    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("readback"),
        size: (padded * h as usize) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("shoot") });
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo {
            texture: renderer.post_texture(),
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded as u32),
                rows_per_image: Some(h),
            },
        },
        wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    let (tx, rx) = std::sync::mpsc::channel();
    slice.map_async(wgpu::MapMode::Read, move |r| {
        let _ = tx.send(r);
    });
    gpu.device.poll(wgpu::PollType::Wait {
        submission_index: None,
        timeout: None,
    })?;
    rx.recv().context("map channel closed")?.context("mapping readback buffer")?;

    let mapped = slice.get_mapped_range();
    let mut rgb = vec![0u8; w as usize * h as usize * 3];
    for y in 0..h as usize {
        let row = &mapped[y * padded..y * padded + unpadded];
        for x in 0..w as usize {
            let px: &[u8] = &row[x * 8..x * 8 + 8];
            for c in 0..3 {
                let half = u16::from_le_bytes([px[c * 2], px[c * 2 + 1]]);
                let v = linear_to_srgb(f16_to_f32(half).max(0.0));
                rgb[(y * w as usize + x) * 3 + c] = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            }
        }
    }
    drop(mapped);
    readback.unmap();
    Ok(rgb)
}

pub struct Timing {
    /// GPU time in the trace pass alone, comparable across milestones.
    pub trace_ms: f32,
    /// Wall clock for the whole pass chain, drained to completion.
    pub frame_ms: f32,
}

/// Time the pass chain over several frames, headlessly.
///
/// A benchmark can afford to block on the GPU between frames -- each frame is
/// then measured in isolation, which is what makes the number comparable across
/// a structural change like M0's dense grid versus M1's brickmap.
pub fn bench(
    gpu: &Gpu,
    renderer: &mut Renderer,
    knobs: &GpuKnobs,
    post: &GpuPost,
    frames: u32,
) -> Result<Vec<Timing>> {
    renderer.upload_knobs(gpu, knobs)?;
    renderer.wait_for_lights(gpu, knobs);
    renderer.upload_post(gpu, post)?;

    let period = gpu.queue.get_timestamp_period();
    let qs = gpu.device.create_query_set(&wgpu::QuerySetDescriptor {
        label: Some("bench-ts"),
        ty: wgpu::QueryType::Timestamp,
        count: 2,
    });
    let resolve = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench-resolve"),
        size: 16,
        usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
        mapped_at_creation: false,
    });
    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("bench-readback"),
        size: 16,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    let mut times = Vec::with_capacity(frames as usize);
    for _ in 0..frames {
        // Every frame is a first sample, which is the number that decides whether
        // the viewer feels live.
        renderer.invalidate();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("bench") });
        renderer.frame_passes(
            &mut encoder,
            Some(wgpu::ComputePassTimestampWrites {
                query_set: &qs,
                beginning_of_pass_write_index: Some(0),
                end_of_pass_write_index: Some(1),
            }),
        );
        encoder.resolve_query_set(&qs, 0..2, &resolve, 0);
        encoder.copy_buffer_to_buffer(&resolve, 0, &readback, 0, 16);

        let wall = std::time::Instant::now();
        gpu.queue.submit([encoder.finish()]);

        let slice = readback.slice(..);
        let (tx, rx) = std::sync::mpsc::channel();
        slice.map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        gpu.device.poll(wgpu::PollType::Wait { submission_index: None, timeout: None })?;
        let frame_ms = wall.elapsed().as_secs_f32() * 1000.0;
        rx.recv().context("map channel closed")?.context("mapping bench buffer")?;
        {
            let view = slice.get_mapped_range();
            let raw: &[u64] = bytemuck::cast_slice(&view);
            if raw[1] > raw[0] {
                times.push(Timing {
                    trace_ms: (raw[1] - raw[0]) as f32 * period / 1.0e6,
                    frame_ms,
                });
            }
        }
        readback.unmap();
    }
    Ok(times)
}

/// Report the trace pass and the whole chain, discarding warm-up frames.
///
/// The headline is the **minimum**, not the median. This is a desktop machine:
/// the compositor and whatever else is on screen share the GPU, and on a busy
/// desktop the median runs 2-3x the minimum while the minimum barely moves. The
/// minimum is the frame that got the card to itself, which is the number that
/// says something about the renderer. The median is printed beside it, because
/// the gap between them is how contended the run was -- and if they are close,
/// the measurement was clean.
pub fn summarise(label: &str, mut times: Vec<Timing>, rays: u64) {
    if times.len() > 4 {
        times.drain(0..2);
    }
    if times.is_empty() {
        eprintln!("{label}: no timings");
        return;
    }
    let mut frame: Vec<f32> = times.iter().map(|t| t.frame_ms).collect();
    let mut trace: Vec<f32> = times.iter().map(|t| t.trace_ms).collect();
    let sort = |v: &mut Vec<f32>| v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    sort(&mut frame);
    sort(&mut trace);

    eprintln!(
        "{label:<26} trace {:6.2} ms ({:5.0} Mrays/s)   frame {:6.2} ms ({:3.0} fps)   \
         [medians {:6.2} / {:6.2}]",
        trace[0],
        rays as f32 / (trace[0] / 1000.0) / 1.0e6,
        frame[0],
        1000.0 / frame[0],
        trace[trace.len() / 2],
        frame[frame.len() / 2],
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::preset::WorldRef;

    #[test]
    fn a_colon_is_only_allowed_after_a_drive_letter() {
        let bad = forbidden_on_windows;
        assert_eq!(bad(r"C:\Users\me\Pictures\shot.png"), None);
        assert_eq!(bad(r"\\?\D:\renders\shot.png"), None);
        assert_eq!(bad(r"\\server\share\shot.png"), None);
        assert_eq!(bad("renders/shot.png"), None);
        assert_eq!(bad("renders/12:30.png"), Some(':'));
        assert_eq!(bad(r"C:\renders\12:30.png"), Some(':'));
        assert_eq!(bad("what?.png"), Some('?'));
    }

    /// The folder does not exist on a fresh checkout, and the save's path is
    /// whatever the player called their world and themselves.
    #[test]
    fn an_image_saves_into_a_new_folder_whatever_the_world_is_called() {
        let dir = std::env::temp_dir().join(format!("mcrender-png-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let out = dir.join("renders").join("žluť.png");
        let prov = Provenance {
            world: Some(WorldRef {
                save: r"C:\Users\Miloš\saves\Nový svět 🌍".into(),
                ..Default::default()
            }),
            ..Default::default()
        };
        write_png(&out, 2, 1, &[255, 0, 0, 0, 0, 255], Some(&prov)).unwrap();
        assert_eq!(Provenance::from_png(&out).unwrap(), prov);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
