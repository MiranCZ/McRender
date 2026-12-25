//! Top-down map of the whole save, for choosing which window to bake.
//!
//! The viewer's [`crate::map`] shows one baked window in real material colour;
//! this shows everything the save has generated, at one pixel per chunk, before
//! anything has been baked at all. That difference is why it cannot reuse the
//! same shading: there is no asset table yet, so terrain is drawn from height,
//! relief and water alone -- a hypsometric ramp with a hillshade, which is what
//! a map is for when it cannot know what the ground is made of.

use mcbake::survey::SurveyMap;

/// Sea level in vanilla worldgen, and the hinge of the colour ramp.
const SEA: f32 = 62.0;

pub struct SurveyView {
    data: SurveyMap,
    /// Built once on the CPU, handed to egui on first draw.
    image: Option<egui::ColorImage>,
    tex: Option<egui::TextureHandle>,
    /// World block at the centre of the view, and blocks per screen point.
    pan: egui::Vec2,
    zoom: f32,
    fitted: bool,
}

impl SurveyView {
    /// Replacing the whole struct is the only way to change the data: `image` is
    /// consumed on first draw, so clearing `tex` without re-supplying it panics.
    pub fn new(data: SurveyMap) -> Self {
        let image = shade(&data);
        Self { data, image: Some(image), tex: None, pan: egui::Vec2::ZERO, zoom: 1.0, fitted: false }
    }

    /// Draw the map inside whatever space `ui` has, and return a world position
    /// if the user clicked one.
    ///
    /// `center`/`extent` are the window about to be baked, drawn back as a
    /// rectangle; `generated` is the area a pregeneration run covered, when the
    /// save records one.
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        center: [i32; 2],
        extent: u32,
        generated: Option<[i32; 4]>,
    ) -> Option<[i32; 2]> {
        let Self { data, image, tex, pan, zoom, fitted } = self;
        let tex = tex.get_or_insert_with(|| {
            ui.ctx().load_texture(
                "survey",
                image.take().expect("the survey image is built exactly once"),
                egui::TextureOptions {
                    // Nearest zoomed in keeps chunks as crisp cells; linear
                    // zoomed out averages instead of aliasing the terrain into
                    // shimmer, exactly as the baked map does.
                    magnification: egui::TextureFilter::Nearest,
                    minification: egui::TextureFilter::Linear,
                    ..Default::default()
                },
            )
        });

        let [x0, z0, x1, z1] = data.world_bounds();
        let (span_x, span_z) = ((x1 - x0) as f32, (z1 - z0) as f32);
        let avail = ui.available_size_before_wrap();
        let view = egui::vec2(avail.x.max(120.0), avail.y.clamp(160.0, 520.0));

        // First frame fits the whole save, which is the only view that answers
        // "where is there anything" without the user hunting for it.
        if !*fitted {
            *fitted = true;
            *pan = egui::vec2((x0 as f32 + x1 as f32) * 0.5, (z0 as f32 + z1 as f32) * 0.5);
            *zoom = (view.x / span_x).min(view.y / span_z);
        }

        let (rect, resp) = ui.allocate_exact_size(view, egui::Sense::click_and_drag());
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 0.0, egui::Color32::from_rgb(10, 10, 14));

        // Scroll zooms about the pointer, so the thing under the cursor stays
        // under it -- panning afterwards to recover is what makes a map tiring.
        if resp.hovered() {
            // Taken, not read: the panel around this scrolls on a small screen.
            let scroll = ui.input_mut(|i| std::mem::take(&mut i.smooth_scroll_delta.y));
            if scroll != 0.0 {
                let before = resp.hover_pos().map(|p| screen_to_world(p, rect, *pan, *zoom));
                *zoom = (*zoom * (1.0 + scroll * 0.002)).clamp(
                    (view.x / span_x).min(view.y / span_z) * 0.5,
                    4.0,
                );
                if let (Some(b), Some(p)) = (before, resp.hover_pos()) {
                    let after = screen_to_world(p, rect, *pan, *zoom);
                    *pan += egui::vec2(b.0 - after.0, b.1 - after.1);
                }
            }
        }
        if resp.dragged() {
            *pan -= resp.drag_delta() / *zoom;
        }

        let to_screen = |wx: f32, wz: f32| {
            rect.center() + (egui::vec2(wx, wz) - *pan) * *zoom
        };
        let tl = to_screen(x0 as f32, z0 as f32);
        let br = to_screen(x1 as f32, z1 as f32);
        painter.image(
            tex.id(),
            egui::Rect::from_min_max(tl, br),
            egui::Rect::from_min_max(egui::pos2(0.0, 0.0), egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );

        // What a pregeneration run covered. Drawn under the bake window because
        // it is the constraint, and the window is the choice made inside it.
        if let Some([gx0, gz0, gx1, gz1]) = generated {
            painter.rect_stroke(
                egui::Rect::from_min_max(
                    to_screen(gx0 as f32, gz0 as f32),
                    to_screen(gx1 as f32, gz1 as f32),
                ),
                0.0,
                egui::Stroke::new(1.0, egui::Color32::from_rgb(90, 120, 160)),
                egui::StrokeKind::Middle,
            );
        }

        let half = extent as f32 * 0.5;
        let win = egui::Rect::from_min_max(
            to_screen(center[0] as f32 - half, center[1] as f32 - half),
            to_screen(center[0] as f32 + half, center[1] as f32 + half),
        );
        painter.rect_stroke(
            win,
            0.0,
            egui::Stroke::new(2.0, egui::Color32::from_rgb(255, 225, 130)),
            egui::StrokeKind::Middle,
        );

        let hover = resp.hover_pos().map(|p| screen_to_world(p, rect, *pan, *zoom));
        let mut picked = None;
        if resp.clicked() {
            if let Some(p) = resp.interact_pointer_pos() {
                let (wx, wz) = screen_to_world(p, rect, *pan, *zoom);
                picked = Some([wx as i32, wz as i32]);
            }
        }

        ui.small(match hover {
            Some((wx, wz)) => {
                let (cx, cz) = ((wx as i32).div_euclid(16), (wz as i32).div_euclid(16));
                match data.at(cx, cz) {
                    Some((h, r, w)) => format!(
                        "x {}  z {}   surface y {h}  relief {r}  water {}%",
                        wx as i32,
                        wz as i32,
                        w as u32 * 100 / 255
                    ),
                    None => format!("x {}  z {}   (not generated)", wx as i32, wz as i32),
                }
            }
            None => "drag to pan · scroll to zoom · click to centre the bake window".into(),
        });
        picked
    }
}

fn screen_to_world(p: egui::Pos2, rect: egui::Rect, pan: egui::Vec2, zoom: f32) -> (f32, f32) {
    let v = (p - rect.center()) / zoom + pan;
    (v.x, v.y)
}

/// A hypsometric ramp, hillshaded, with water flooded over it.
///
/// No asset table exists at this point, so the colours are cartographic rather
/// than material: what the user needs from this map is where the land is, how
/// broken it is, and where the water goes.
fn shade(data: &SurveyMap) -> egui::ColorImage {
    let [w, d] = data.dims;
    let mut rgba = vec![0u8; (w * d) as usize * 4];

    let hget = |x: i64, z: i64| -> f32 {
        let x = x.clamp(0, w as i64 - 1) as u32;
        let z = z.clamp(0, d as i64 - 1) as u32;
        match data.height[(z * w + x) as usize] {
            SurveyMap::EMPTY => SEA,
            h => h as f32,
        }
    };

    for z in 0..d as usize {
        for x in 0..w as usize {
            let i = z * w as usize + x;
            let o = i * 4;
            if data.height[i] == SurveyMap::EMPTY {
                // Ungenerated reads as a hole, not as low ground: the whole
                // point of the map is telling those two apart.
                rgba[o..o + 4].copy_from_slice(&[10, 10, 14, 255]);
                continue;
            }

            let h = data.height[i] as f32;
            let water = data.water[i] as f32 / 255.0;
            let mut c = ramp((h - SEA) / 96.0);
            if water > 0.05 {
                // Deeper water is darker, so a lake bed reads as a lake bed.
                let depth = ((SEA - h) / 24.0).clamp(0.0, 1.0);
                let blue = [
                    0.10 - 0.06 * depth,
                    0.28 - 0.16 * depth,
                    0.52 - 0.22 * depth,
                ];
                for k in 0..3 {
                    c[k] = c[k] * (1.0 - water) + blue[k] * water;
                }
            }

            // Light from the north-west, the cartographic convention that reads
            // ridges as ridges rather than valleys -- the same choice the baked
            // map makes, so the two do not disagree about which way is up.
            let (xi, zi) = (x as i64, z as i64);
            let dx = hget(xi + 1, zi) - hget(xi - 1, zi);
            let dz = hget(xi, zi + 1) - hget(xi, zi - 1);
            // One cell is 16 blocks across, so a given height step tilts the
            // normal far less here than on the per-block map.
            let n = normalize([-dx, 32.0, -dz]);
            let lit = 0.55 + 0.5 * (n[0] * -0.45 + n[1] * 0.8 + n[2] * -0.45).max(0.0);
            for v in c.iter_mut() {
                *v *= lit;
            }

            rgba[o] = to_srgb(c[0]);
            rgba[o + 1] = to_srgb(c[1]);
            rgba[o + 2] = to_srgb(c[2]);
            rgba[o + 3] = 255;
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([w as usize, d as usize], &rgba)
}

/// Sea-level green through highland brown to snow, in linear light.
fn ramp(t: f32) -> [f32; 3] {
    const STOPS: [(f32, [f32; 3]); 5] = [
        (-0.2, [0.10, 0.22, 0.12]),
        (0.05, [0.16, 0.34, 0.14]),
        (0.35, [0.34, 0.32, 0.16]),
        (0.70, [0.32, 0.24, 0.18]),
        (1.10, [0.80, 0.80, 0.84]),
    ];
    let t = t.clamp(STOPS[0].0, STOPS[STOPS.len() - 1].0);
    for pair in STOPS.windows(2) {
        let (t0, c0) = pair[0];
        let (t1, c1) = pair[1];
        if t <= t1 {
            let k = ((t - t0) / (t1 - t0)).clamp(0.0, 1.0);
            return [
                c0[0] + (c1[0] - c0[0]) * k,
                c0[1] + (c1[1] - c0[1]) * k,
                c0[2] + (c1[2] - c0[2]) * k,
            ];
        }
    }
    STOPS[STOPS.len() - 1].1
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-6);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let e = if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (e * 255.0 + 0.5) as u8
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map() -> SurveyMap {
        // 3x1: ungenerated, deep water, highland.
        SurveyMap {
            min: [0, 0],
            dims: [3, 1],
            height: vec![SurveyMap::EMPTY, 40, 140],
            relief: vec![0, 2, 40],
            water: vec![0, 255, 0],
        }
    }

    /// The map's whole job is telling "nothing here" from "low ground" and
    /// "water" from "land"; if those three read alike it is not worth drawing.
    #[test]
    fn the_ramp_separates_the_void_from_water_from_high_ground() {
        let img = shade(&map());
        let px = |i: usize| img.pixels[i];

        let (void, water, high) = (px(0), px(1), px(2));
        assert_eq!(void, egui::Color32::from_rgb(10, 10, 14));
        assert!(water.b() > water.r() + 20, "water should read blue: {water:?}");
        assert!(high.r() > water.r() && high.g() > water.g(), "highland vs water");
        // Highland is above the treeline stop, so it lightens rather than
        // saturating into another green.
        assert!(high.r() > 100 && high.b() > 100, "high ground should be pale: {high:?}");
    }

    #[test]
    fn the_ramp_is_monotonic_and_clamped_outside_its_stops() {
        let low = ramp(-99.0);
        let high = ramp(99.0);
        assert_eq!(low, ramp(-0.2));
        assert_eq!(high, ramp(1.1));
        // Brightness rises with altitude across the whole range.
        let lum = |c: [f32; 3]| c[0] + c[1] + c[2];
        let mut last = f32::MIN;
        for i in 0..=10 {
            let v = lum(ramp(-0.2 + i as f32 * 0.13));
            assert!(v >= last - 0.05, "ramp dipped at step {i}");
            last = v;
        }
    }

    #[test]
    fn panning_and_zooming_are_inverses_of_the_projection() {
        let rect = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(400.0, 300.0));
        let pan = egui::vec2(1234.0, -567.0);
        let zoom = 0.25;

        let world = (1500.0f32, -400.0f32);
        let screen = rect.center() + (egui::vec2(world.0, world.1) - pan) * zoom;
        let back = screen_to_world(screen, rect, pan, zoom);
        assert!((back.0 - world.0).abs() < 0.01, "{back:?}");
        assert!((back.1 - world.1).abs() < 0.01, "{back:?}");
    }
}
