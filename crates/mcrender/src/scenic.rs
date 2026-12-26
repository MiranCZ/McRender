//! Generate a random world and find something worth looking at in it.
//!
//! Three stages, each cheaper per candidate than the next and each judging
//! fewer candidates:
//!
//! 1. **Where.** Dozens of candidate windows are compared on Pumpkin's height
//!    estimate alone -- relief, a little water, some high ground -- before any
//!    chunk exists.
//! 2. **From where, looking where.** Hundreds of viewpoints are scored by
//!    marching rays across the baked window's heightmap: a skyline that moves,
//!    ridges that occlude ridges, water in frame but not filling it, and no
//!    hillside a few blocks in front of the lens.
//! 3. **Does it actually look good.** The best dozen are path-traced as small
//!    thumbnails and ranked on the picture itself: exposure, contrast, colour,
//!    detail. The heightmap cannot see a tree trunk in the way or a framing
//!    that is all one shade of green; the thumbnail can.
//!
//! The two rankings are combined by rank, not by score, because their scales
//! have nothing to do with each other.

use crate::{
    camera::Camera,
    capture,
    gpu::Gpu,
    knobs::Preset,
    preset::{Bookmark, Generated, Provenance},
    renderer::Renderer,
};
use anyhow::Result;
use glam::Vec3;
use mcassets::Assets;
use mcbake::MapData;
use std::{collections::HashMap, path::PathBuf, time::Instant};

pub struct Args {
    pub seed: i64,
    pub center: Option<[i32; 2]>,
    pub extent: u32,
    pub y: (i32, i32),
    pub horizon_extent: u32,
    pub horizon_cell: u32,
    pub res: (u32, u32),
    pub spp: u32,
    pub preset: Preset,
    /// Sun elevation and azimuth from the command line; otherwise the sun is
    /// placed relative to the chosen view.
    pub sun: Option<(f32, f32)>,
    /// Where to stand, instead of looking for somewhere.
    pub cam: Option<Bookmark>,
    pub candidates: usize,
    pub finalists: usize,
    pub shaders: Option<String>,
    pub out: PathBuf,
    pub thumbs: Option<PathBuf>,
    pub mc_version: String,
}

/// splitmix64: the whole search is a function of the seed, so a picture can be
/// reproduced from what its provenance records.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(seed ^ 0x5ce1_1c00_0000_0000)
    }

    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform in `[lo, hi)`.
    pub fn range(&mut self, lo: f32, hi: f32) -> f32 {
        lo + (self.next() >> 40) as f32 / (1u64 << 24) as f32 * (hi - lo)
    }
}

/// A seed for when none was given: the clock, mixed with the process id so two
/// runs in the same nanosecond still differ.
pub fn random_seed() -> i64 {
    let t = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    Rng::new(t ^ (std::process::id() as u64) << 32).next() as i64
}

fn log(t: Instant, what: &str) {
    eprintln!(":: [{:6.1}s] {what}", t.elapsed().as_secs_f32());
}

pub fn run(args: Args, assets: &Assets) -> Result<()> {
    anyhow::ensure!(args.extent >= 64, "--extent must be at least 64 blocks");
    anyhow::ensure!(args.candidates > 0 && args.finalists > 0, "--candidates and --finalists must be at least 1");
    anyhow::ensure!(args.res.0 > 0 && args.res.1 > 0, "--res must not be zero");
    let t = Instant::now();
    let mut rng = Rng::new(args.seed as u64);
    let world = mcpumpkin::World::new(args.seed);
    log(t, &format!("seed {}", args.seed));

    let center = match (args.center, &args.cam) {
        (Some(c), _) => c,
        (None, Some(cam)) => [cam.pos[0], cam.pos[2]].map(|v| (v as i32).div_euclid(16) * 16),
        (None, None) => pick_center(&world, &mut rng, args.extent),
    };
    log(t, &format!("window {} blocks around {},{}", args.extent, center[0], center[1]));

    let progress = |stage: &str, f: f32| eprint!("\r   {stage} {:5.1}%   ", f * 100.0);
    let grid = world.window(center, args.extent, args.y, assets, &progress);
    eprintln!();
    log(t, "window generated");

    let map = MapData::build(&grid, &assets.from_above());
    let (vol, _) = mcbake::brick::BrickVolume::build(
        &grid,
        &assets.occluders(),
        &assets.bodies(),
        &assets.emissive_mask(),
    );
    drop(grid);

    let water = assets.material_for("water", &HashMap::new());
    let horizon = if args.horizon_extent == 0 {
        mcbake::horizon::HorizonField::empty_words()
    } else {
        let cal = world.calibrate(&map, assets);
        log(
            t,
            &format!(
                "horizon calibration: ground +{:.0}, canopy +{:.0} ({} columns)",
                cal.ground, cal.canopy, cal.samples
            ),
        );
        let mut field = world.horizon(center, args.horizon_extent, args.horizon_cell, assets, &cal);
        let (before, after) = field.stitch(&map, assets, water, world.sea_level() as f32);
        log(t, &format!("horizon seam: {before:.1} -> {after:.1} blocks mean gap"));
        field.punch(center, args.extent);
        field.to_words()
    };
    log(t, "baked");

    let (w, h) = args.res;
    let aspect = w as f32 / h as f32;
    let vfov = args.preset.settings.fov_deg.to_radians();
    let views = match &args.cam {
        Some(b) => vec![View {
            pos: Vec3::from_array(b.pos),
            yaw: b.yaw_deg.to_radians(),
            pitch: b.pitch_deg.to_radians(),
            score: 0.0,
        }],
        None => {
            let views = candidates(&map, water, vfov, aspect, &mut rng, args.candidates, args.finalists);
            anyhow::ensure!(!views.is_empty(), "no viewpoint in the window could see anything");
            log(t, &format!("{} finalists from {} viewpoints", views.len(), args.candidates));
            views
        }
    };

    let tw = 320u32;
    let th = ((tw as f32 / aspect).round() as u32).max(1);
    let gpu = pollster::block_on(Gpu::headless())?;
    let mut renderer = Renderer::new(&gpu, args.shaders.as_deref(), tw, th, &vol, assets, &horizon)?;

    // Sun relative to each view, chosen up front so the thumbnail is lit the
    // way the final image will be.
    let suns: Vec<(f32, f32)> = views
        .iter()
        .map(|v| match args.sun {
            Some(s) => s,
            None => {
                let side = if rng.next() & 1 == 0 { 1.0 } else { -1.0 };
                // Side to three-quarter back light: long shadows across the
                // terrain toward the camera, which is what reads as relief.
                let off = rng.range(55.0, 125.0) * side;
                (rng.range(7.0, 28.0), v.yaw.to_degrees() + off)
            }
        })
        .collect();

    let mut image_scores = Vec::with_capacity(views.len());
    for (i, (v, sun)) in views.iter().zip(&suns).enumerate() {
        if args.cam.is_some() {
            // Nothing to choose between.
            image_scores.push(0.0);
            break;
        }
        let mut p = args.preset;
        // The choice of view must not depend on how the picture is finished.
        p.post.denoise = false;
        (p.settings.sun_elevation_deg, p.settings.sun_azimuth_deg) = *sun;
        let cam = v.camera();
        let rgb = capture::render_rgb(
            &gpu,
            &mut renderer,
            &capture::Shot { knobs: &p.settings.to_gpu(&cam, th), post: &p.post.to_gpu(0), samples: 24, provenance: None },
        )?;
        let s = image_score(&rgb, tw as usize, th as usize);
        if let Some(dir) = &args.thumbs {
            capture::write_png(&dir.join(format!("{i:02}.png")), tw, th, &rgb, None)?;
        }
        eprintln!(
            "   #{i:02} heightfield {:5.2}  image {:5.2}  at {:.0},{:.0},{:.0} yaw {:.0} pitch {:.0}",
            v.score,
            s,
            v.pos.x,
            v.pos.y,
            v.pos.z,
            v.yaw.to_degrees(),
            v.pitch.to_degrees()
        );
        image_scores.push(s);
    }

    // Rank sum. Views arrive sorted by heightfield score, so index is that rank.
    let mut by_image: Vec<usize> = (0..views.len()).collect();
    by_image.sort_by(|&a, &b| image_scores[b].total_cmp(&image_scores[a]));
    let mut image_rank = vec![0usize; views.len()];
    for (r, &i) in by_image.iter().enumerate() {
        image_rank[i] = r;
    }
    let best = (0..views.len()).min_by_key(|&i| (i + image_rank[i], image_rank[i])).unwrap_or(0);
    if args.cam.is_none() {
        log(t, &format!("chose #{best:02}"));
    }

    let v = &views[best];
    let mut p = args.preset;
    (p.settings.sun_elevation_deg, p.settings.sun_azimuth_deg) = suns[best];
    let cam = v.camera();
    renderer.resize(&gpu, w, h);
    let prov = Provenance {
        tool: crate::TOOL.into(),
        mc_version: args.mc_version.clone(),
        resolution: [w, h],
        samples: args.spp.max(1),
        camera: Bookmark::of(&cam),
        preset: p,
        world: None,
        generated: Some(Generated {
            generator: format!("pumpkin@{}", mcpumpkin::PUMPKIN_REV),
            seed: args.seed,
            center,
            extent: args.extent,
            y: [args.y.0, args.y.1],
            horizon_extent: args.horizon_extent,
        }),
    };
    let shot = capture::Shot {
        knobs: &p.settings.to_gpu(&cam, h),
        post: &p.post.to_gpu(0),
        samples: args.spp,
        provenance: Some(&prov),
    };
    capture::shoot(&gpu, &mut renderer, &shot, &args.out)?;
    log(t, &format!("done: seed {} centre {},{}", args.seed, center[0], center[1]));
    Ok(())
}

/// Highest-scoring of a few dozen random windows, judged on the estimate alone.
fn pick_center(world: &mcpumpkin::World, rng: &mut Rng, extent: u32) -> [i32; 2] {
    const TRIES: usize = 48;
    const REACH: f32 = 16384.0;
    let sea = world.sea_level() as f32;
    let mut best = ([0, 0], f32::MIN);
    for _ in 0..TRIES {
        let c = [
            (rng.range(-REACH, REACH) as i32).div_euclid(16) * 16,
            (rng.range(-REACH, REACH) as i32).div_euclid(16) * 16,
        ];
        let s = window_score(&world.sketch(c, extent, 24), sea);
        if s > best.1 {
            best = (c, s);
        }
    }
    best.0
}

fn window_score(heights: &[f32], sea: f32) -> f32 {
    let wet = heights.iter().filter(|&&h| h < sea).count() as f32 / heights.len() as f32;
    let mut top: Vec<f32> = heights.iter().map(|&h| h.max(sea)).collect();
    top.sort_by(f32::total_cmp);
    let q = |f: f32| top[((top.len() - 1) as f32 * f) as usize];
    let relief = q(0.9) - q(0.1);
    let peak = q(0.97) - sea;
    (relief / 80.0).min(1.5) + 0.5 * (peak / 100.0).clamp(0.0, 1.0) + water_term(wet)
}

/// Some water is good, a sea is not. Peaks at a fifth of the frame, zero at
/// none and at 45%, negative past that.
fn water_term(f: f32) -> f32 {
    if f <= 0.2 {
        f / 0.2
    } else {
        (1.0 - (f - 0.2) / 0.25).max(-1.0)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct View {
    pub pos: Vec3,
    pub yaw: f32,
    pub pitch: f32,
    pub score: f32,
}

impl View {
    fn camera(&self) -> Camera {
        let mut c = Camera::new(self.pos);
        c.yaw = self.yaw;
        c.pitch = self.pitch;
        c
    }
}

/// Score `n` random viewpoints over the heightmap and keep the best `keep`,
/// spread out rather than clustered on one good hilltop.
fn candidates(map: &MapData, water: u16, vfov: f32, aspect: f32, rng: &mut Rng, n: usize, keep: usize) -> Vec<View> {
    let hfov = 2.0 * ((vfov * 0.5).tan() * aspect).atan();
    let margin = (map.dims[0].min(map.dims[1]) as f32 * 0.08).max(8.0);
    let mut all = Vec::with_capacity(n);
    for _ in 0..n * 4 {
        if all.len() >= n {
            break;
        }
        let x = rng.range(margin, map.dims[0] as f32 - margin);
        let z = rng.range(margin, map.dims[1] as f32 - margin);
        let i = z as usize * map.dims[0] as usize + x as usize;
        if map.height[i] == MapData::EMPTY {
            continue;
        }
        // Log-uniform: low viewpoints are where most good pictures are, but a
        // few should be high enough to see over the nearest ridge.
        let lift = (rng.range(2f32.ln(), 48f32.ln())).exp();
        let eye = map.height[i] as f32 + 1.0 + lift;
        let wx = map.min[0] as f32 + x;
        let wz = map.min[2] as f32 + z;
        let jitter = rng.range(0.0, std::f32::consts::TAU);
        let mut best: Option<View> = None;
        for k in 0..12 {
            let yaw = jitter + k as f32 * std::f32::consts::TAU / 12.0;
            let (score, pitch) = score_view(map, water, [wx, eye, wz], yaw, hfov, vfov);
            if best.is_none_or(|b| score > b.score) {
                best = Some(View { pos: Vec3::new(wx, eye, wz), yaw, pitch, score });
            }
        }
        all.extend(best);
    }
    all.sort_by(|a, b| b.score.total_cmp(&a.score));

    let mut out: Vec<View> = Vec::with_capacity(keep);
    for v in all {
        if out.len() >= keep {
            break;
        }
        let near = out.iter().any(|o| {
            let d = (o.pos - v.pos).length();
            let turn = ((o.yaw - v.yaw + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI).abs();
            d < 48.0 && turn < 1.2
        });
        if !near {
            out.push(v);
        }
    }
    out
}

/// What a viewpoint sees, judged from the heightmap: (score, pitch).
fn score_view(map: &MapData, water: u16, eye: [f32; 3], yaw: f32, hfov: f32, vfov: f32) -> (f32, f32) {
    const RAYS: usize = 24;
    const STEP: f32 = 2.0;
    /// Past this, terrain counts as part of the view rather than the foreground.
    const VISTA: f32 = 64.0;
    let reach = map.dims[0].max(map.dims[1]) as f32;
    let mut skylines = Vec::with_capacity(RAYS);
    // Per ray, every surface that rises into view: (elevation angle, distance).
    let mut seen: Vec<Vec<(f32, f32)>> = Vec::with_capacity(RAYS);
    let (mut blocked, mut visible, mut wet, mut layers) = (0usize, 0usize, 0usize, 0usize);
    let (mut lo, mut hi) = (f32::MAX, f32::MIN);
    let mut far = Vec::with_capacity(RAYS);

    for r in 0..RAYS {
        let a = yaw + hfov * ((r as f32 + 0.5) / RAYS as f32 - 0.5);
        let (dx, dz) = (a.cos(), a.sin());
        let mut horizon = f32::MIN;
        let mut last_seen = 0.0f32;
        let mut hidden = false;
        let mut ray = Vec::new();
        let mut d = STEP;
        while d < reach {
            let (x, z) = (eye[0] + dx * d - map.min[0] as f32, eye[2] + dz * d - map.min[2] as f32);
            if x < 0.0 || z < 0.0 || x >= map.dims[0] as f32 || z >= map.dims[1] as f32 {
                break;
            }
            let i = z as usize * map.dims[0] as usize + x as usize;
            let h = map.height[i];
            if h == MapData::EMPTY {
                break;
            }
            let top = h as f32 + 1.0;
            let theta = ((top - eye[1]) / d).atan();
            if d <= 12.0 && theta > vfov * 0.3 {
                blocked += 1;
                break;
            }
            if theta > horizon {
                // A surface reappearing after a hidden stretch is a ridge seen
                // behind a ridge -- the layering that gives a vista depth.
                if hidden && d > 24.0 {
                    layers += 1;
                }
                hidden = false;
                horizon = theta;
                visible += 1;
                last_seen = d;
                ray.push((theta, d));
                wet += (map.top[i] == water) as usize;
                lo = lo.min(top);
                hi = hi.max(top);
            } else {
                hidden = true;
            }
            d += STEP * (1.0 + d / 128.0);
        }
        skylines.push(horizon.max(-0.3));
        far.push(last_seen);
        seen.push(ray);
    }

    let mut sorted = skylines.clone();
    sorted.sort_by(f32::total_cmp);
    far.sort_by(f32::total_cmp);
    let median = sorted[RAYS / 2];
    // Put the median skyline a third of the way down from the top of the
    // frame: ground fills the rest, and the sky still has room.
    let pitch = (median - ((vfov * 0.5).tan() / 3.0).atan()).clamp(-0.5, 0.2);

    // Share of the frame, by elevation angle, that is sky or distant terrain.
    // A surface seen at angle t covers the band from the previous visible
    // surface up to t; everything above the last one is sky. A framing whose
    // view is a thin strip behind a hillside or an iceberg scores low here
    // however good the strip is.
    let (bottom, top) = (pitch - vfov * 0.5, pitch + vfov * 0.5);
    let band = |a: f32, b: f32| (b.min(top) - a.max(bottom)).max(0.0);
    let mut vista = 0.0f32;
    for (ray, &sky) in seen.iter().zip(&skylines) {
        let mut below = bottom;
        for &(theta, d) in ray {
            if d >= VISTA {
                vista += band(below, theta);
            }
            below = below.max(theta);
        }
        vista += band(sky.max(bottom), top);
    }
    let vista = vista / (RAYS as f32 * vfov);

    let mean = skylines.iter().sum::<f32>() / RAYS as f32;
    let spread = (skylines.iter().map(|s| (s - mean).powi(2)).sum::<f32>() / RAYS as f32).sqrt();
    let wet_frac = if visible > 0 { wet as f32 / visible as f32 } else { 0.0 };
    let depth = far[RAYS / 2] / 512.0;

    let score = -3.0 * blocked as f32 / RAYS as f32
        + 1.5 * (vista / 0.55).min(1.0)
        + 0.8 * (spread.to_degrees() / 4.0).min(1.5)
        + 0.6 * ((hi - lo).max(0.0) / 60.0).min(1.5)
        + 0.8 * water_term(wet_frac)
        + 0.6 * depth.min(1.0)
        + 0.3 * (layers as f32 / RAYS as f32 / 2.0).min(1.0);
    (score, pitch)
}

/// How good a thumbnail looks, on display-referred sRGB pixels.
///
/// Deliberately crude measures -- exposure, contrast, colourfulness (Hasler and
/// Süsstrunk's), edge density -- because they only need to separate a
/// flat, murky or blown-out framing from a lively one among a dozen that the
/// heightfield already liked.
pub fn image_score(rgb: &[u8], w: usize, h: usize) -> f32 {
    let n = (w * h) as f32;
    let px = |i: usize| [rgb[i * 3] as f32 / 255.0, rgb[i * 3 + 1] as f32 / 255.0, rgb[i * 3 + 2] as f32 / 255.0];
    let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

    let (mut sl, mut sl2, mut clip) = (0.0f32, 0.0f32, 0.0f32);
    let (mut rg, mut rg2, mut yb, mut yb2) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    for i in 0..w * h {
        let c = px(i);
        let l = luma(c);
        sl += l;
        sl2 += l * l;
        clip += (l > 0.98 || l < 0.02) as u8 as f32;
        let (a, b) = (c[0] - c[1], 0.5 * (c[0] + c[1]) - c[2]);
        rg += a;
        rg2 += a * a;
        yb += b;
        yb2 += b * b;
    }
    let mean = sl / n;
    let std = (sl2 / n - mean * mean).max(0.0).sqrt();
    let (mrg, myb) = (rg / n, yb / n);
    let colour = ((rg2 / n - mrg * mrg).max(0.0) + (yb2 / n - myb * myb).max(0.0)).sqrt()
        + 0.3 * (mrg * mrg + myb * myb).sqrt();

    // Edges on a 2x box-filtered image, so that sample noise at low spp does not
    // pass for detail.
    let (hw, hh) = (w / 2, h / 2);
    let small: Vec<f32> = (0..hw * hh)
        .map(|i| {
            let (x, y) = ((i % hw) * 2, (i / hw) * 2);
            [(x, y), (x + 1, y), (x, y + 1), (x + 1, y + 1)].iter().map(|&(x, y)| luma(px(y * w + x))).sum::<f32>() / 4.0
        })
        .collect();
    let mut grad = 0.0f32;
    for y in 0..hh.saturating_sub(1) {
        for x in 0..hw.saturating_sub(1) {
            let c = small[y * hw + x];
            grad += (small[y * hw + x + 1] - c).abs() + (small[(y + 1) * hw + x] - c).abs();
        }
    }
    let detail = grad / ((hw.max(2) - 1) * (hh.max(2) - 1)) as f32;

    (colour / 0.2).min(1.5) + (std / 0.18).min(1.3) + 0.8 * (detail / 0.04).min(1.5)
        - 2.0 * clip / n
        - 1.5 * (mean - 0.45).abs()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_rng_is_a_function_of_its_seed() {
        let (mut a, mut b) = (Rng::new(7), Rng::new(7));
        for _ in 0..100 {
            assert_eq!(a.next(), b.next());
        }
        let mut c = Rng::new(8);
        assert_ne!(Rng::new(7).next(), c.next());
        for _ in 0..1000 {
            let v = c.range(-3.0, 5.0);
            assert!((-3.0..5.0).contains(&v));
        }
    }

    #[test]
    fn water_is_rewarded_in_moderation() {
        assert_eq!(water_term(0.0), 0.0);
        assert!((water_term(0.2) - 1.0).abs() < 1e-6);
        assert!(water_term(0.45).abs() < 1e-6);
        assert!(water_term(0.9) < 0.0);
    }

    #[test]
    fn a_flat_grey_frame_scores_below_a_varied_one() {
        let (w, h) = (64usize, 36usize);
        let flat = vec![128u8; w * h * 3];
        let mut varied = Vec::with_capacity(w * h * 3);
        for y in 0..h {
            for x in 0..w {
                let sky = y < h / 3;
                let stripe = (x / 4 + y / 4) % 2 == 0;
                varied.extend_from_slice(&match (sky, stripe) {
                    (true, _) => [120, 170, 230],
                    (false, true) => [70, 120, 40],
                    (false, false) => [140, 110, 70],
                });
            }
        }
        assert!(image_score(&varied, w, h) > image_score(&flat, w, h) + 0.5);
    }

    /// A wall in front of the lens is the one framing the heightfield must
    /// never prefer, whatever else is in view.
    #[test]
    fn a_wall_in_front_of_the_camera_is_penalised() {
        let dims = [64u32, 64u32];
        let mut height = vec![64i32; 64 * 64];
        for z in 0..64 {
            for x in 40..44 {
                height[z * 64 + x] = 120;
            }
        }
        let map = MapData { min: [0, -64, 0], dims, height, top: vec![1; 64 * 64], biomes: vec![0; 256], biome_dims: [16, 16] };
        let vfov = 70f32.to_radians();
        let eye = [36.0, 68.0, 32.0];
        let (toward, _) = score_view(&map, 2, eye, 0.0, 1.6, vfov);
        let (away, _) = score_view(&map, 2, eye, std::f32::consts::PI, 1.6, vfov);
        assert!(away > toward, "facing the wall {toward} should score below facing away {away}");
    }
}
