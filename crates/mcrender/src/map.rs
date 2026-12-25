//! Top-down map of the baked window, with click-to-place-camera.
//!
//! For a fixed-bubble tool, choosing where to stand is the workflow, so this is
//! not a minimap decoration: it is the primary way to move. Colours come from
//! the same data the renderer shades with -- each column's surface material
//! albedo times its biome tint -- hillshaded from the height grid, so a birch
//! stand, a river and a ravine are tellable at a glance.

use crate::camera::Camera;
use glam::Vec3;
use mcassets::{material, Assets};
use mcbake::MapData;

/// How far above the clicked surface the camera lands. Roughly standing eye
/// height: the point of clicking is to see the shot from a place, not to hover
/// over it, and gaining altitude is one key.
const EYE_HEIGHT: f32 = 2.0;

pub struct MapView {
    data: MapData,
    /// Built once on the CPU, handed to egui on first draw.
    image: Option<egui::ColorImage>,
    tex: Option<egui::TextureHandle>,
    pub open: bool,
}

impl MapView {
    pub fn new(data: MapData, assets: &Assets) -> Self {
        let image = shade(&data, assets);
        Self { data, image: Some(image), tex: None, open: false }
    }

    /// Draw the window if open. Returns a new camera position when the user
    /// clicked terrain.
    pub fn ui(&mut self, ctx: &egui::Context, camera: &Camera) -> Option<Vec3> {
        let Self { data, image, tex, open } = self;
        if !*open {
            return None;
        }
        let mut clicked = None;
        egui::Window::new("Map")
            .open(open)
            .default_size([460.0, 480.0])
            .show(ctx, |ui| {
                let tex = tex.get_or_insert_with(|| {
                    ctx.load_texture(
                        "map",
                        image.take().expect("map image is built exactly once"),
                        egui::TextureOptions {
                            // Nearest when zoomed in keeps columns as crisp
                            // texels; linear when zoomed out averages instead
                            // of aliasing the forest into shimmer.
                            magnification: egui::TextureFilter::Nearest,
                            minification: egui::TextureFilter::Linear,
                            ..Default::default()
                        },
                    )
                });

                let [w, d] = data.dims;
                // One line stays reserved under the image so the window does
                // not resize every time the pointer enters or leaves it.
                let avail = ui.available_size() - egui::vec2(0.0, 20.0);
                let scale = (avail.x / w as f32).min(avail.y / d as f32).max(0.02);
                let size = egui::vec2(w as f32 * scale, d as f32 * scale);
                let resp = ui
                    .add(egui::Image::new((tex.id(), size)).sense(egui::Sense::click()));
                let rect = resp.rect;

                let to_screen = |x: f32, z: f32| {
                    rect.min
                        + egui::vec2(
                            (x - data.min[0] as f32) / w as f32 * rect.width(),
                            (z - data.min[2] as f32) / d as f32 * rect.height(),
                        )
                };
                // Camera marker, clamped so it stays visible when the camera
                // has flown outside the baked window.
                let at = to_screen(camera.pos.x, camera.pos.z)
                    .clamp(rect.min, rect.max);
                let dir = egui::vec2(camera.yaw.cos(), camera.yaw.sin()) * 14.0;
                let painter = ui.painter_at(rect);
                painter.arrow(at, dir, egui::Stroke::new(3.5, egui::Color32::BLACK));
                painter.arrow(at, dir, egui::Stroke::new(1.5, egui::Color32::WHITE));

                let world = |p: egui::Pos2| {
                    (
                        data.min[0] + ((p.x - rect.min.x) / rect.width() * w as f32) as i32,
                        data.min[2] + ((p.y - rect.min.y) / rect.height() * d as f32) as i32,
                    )
                };
                ui.small(match resp.hover_pos() {
                    Some(p) => {
                        let (wx, wz) = world(p);
                        match data.height_at(wx, wz) {
                            Some(h) => format!("x {wx}  z {wz}  surface y {h}"),
                            None => format!("x {wx}  z {wz}  (no terrain)"),
                        }
                    }
                    None => "click to move the camera there".into(),
                });
                if resp.clicked() {
                    if let Some(p) = resp.interact_pointer_pos() {
                        let (wx, wz) = world(p);
                        if let Some(h) = data.height_at(wx, wz) {
                            clicked = Some(Vec3::new(
                                wx as f32 + 0.5,
                                h as f32 + 1.0 + EYE_HEIGHT,
                                wz as f32 + 0.5,
                            ));
                        }
                    }
                }
            });
        clicked
    }
}

fn linear_to_srgb(c: f32) -> u8 {
    let c = c.clamp(0.0, 1.0);
    let e = if c <= 0.003_130_8 { 12.92 * c } else { 1.055 * c.powf(1.0 / 2.4) - 0.055 };
    (e * 255.0 + 0.5) as u8
}

/// Colour every column: surface albedo, biome tint, hillshade.
fn shade(data: &MapData, assets: &Assets) -> egui::ColorImage {
    let [w, d] = data.dims;
    let mut rgba = vec![0u8; (w * d) as usize * 4];

    // Height with edges clamped and holes flattened, so the shading gradient is
    // defined everywhere without branching per neighbour.
    let hget = |x: i64, z: i64| -> f32 {
        let x = x.clamp(0, w as i64 - 1) as u32;
        let z = z.clamp(0, d as i64 - 1) as u32;
        match data.height[(z * w + x) as usize] {
            MapData::EMPTY => 0.0,
            h => h as f32,
        }
    };
    // Light from the north-west, the cartographic convention that reads
    // ridges as ridges rather than valleys.
    let light = Vec3::new(-0.45, 0.8, -0.45).normalize();

    for z in 0..d as usize {
        for x in 0..w as usize {
            let i = z * w as usize + x;
            let o = i * 4;
            if data.height[i] == MapData::EMPTY {
                rgba[o..o + 4].copy_from_slice(&[12, 12, 16, 255]);
                continue;
            }

            let mat = data.top[i] as usize;
            let mut c = Vec3::from_array(assets.avg_color[mat]);

            // Same convention as the trace shader: the tint is a raw 0-1 colour
            // multiplied onto linear albedo. Only the up face matters here.
            let m = &assets.materials[mat];
            if assets.geom.face(m.geom.face_base, 1).is_some_and(|f| f.tinted) {
                let t = assets.biomes.tint(biome_at(data, x as u32, z as u32));
                let tint = match m.tint_source {
                    material::TINT_GRASS => t.grass,
                    material::TINT_FOLIAGE => t.foliage,
                    material::TINT_DRY_FOLIAGE => t.dry_foliage,
                    material::TINT_WATER => t.water,
                    material::TINT_CONST => {
                        let c = m.const_tint;
                        [
                            ((c >> 16) & 0xff) as f32 / 255.0,
                            ((c >> 8) & 0xff) as f32 / 255.0,
                            (c & 0xff) as f32 / 255.0,
                        ]
                    }
                    _ => [1.0, 1.0, 1.0],
                };
                c *= Vec3::from_array(tint);
            }

            let (xi, zi) = (x as i64, z as i64);
            let dx = hget(xi + 1, zi) - hget(xi - 1, zi);
            let dz = hget(xi, zi + 1) - hget(xi, zi - 1);
            // The 2.0 sets how much a one-block step tilts the normal; smaller
            // exaggerates relief. Chosen so single-block terraces are visible
            // but a forest canopy does not strobe.
            let n = Vec3::new(-dx, 2.0, -dz).normalize();
            c *= 0.55 + 0.5 * n.dot(light).max(0.0);

            rgba[o] = linear_to_srgb(c.x);
            rgba[o + 1] = linear_to_srgb(c.y);
            rgba[o + 2] = linear_to_srgb(c.z);
            rgba[o + 3] = 255;
        }
    }
    egui::ColorImage::from_rgba_unmultiplied([w as usize, d as usize], &rgba)
}

fn biome_at(data: &MapData, x: u32, z: u32) -> u16 {
    let cx = (x / mcbake::BIOME_CELL).min(data.biome_dims[0].saturating_sub(1));
    let cz = (z / mcbake::BIOME_CELL).min(data.biome_dims[1].saturating_sub(1));
    data.biomes[(cz * data.biome_dims[0] + cx) as usize]
}

/// Ground truth against the real compiled asset table, like mcanvil's
/// real-world tests: synthetic materials cannot catch a wrong tint convention
/// or a mixed-up channel order, and those are exactly the bugs a map has.
/// Skipped when there is no Minecraft client to read them from.
#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::path::Path;

    fn real_assets() -> Option<Assets> {
        let cache = Path::new("../../assets/generated");
        let v = mcassets::DEFAULT_VERSION;
        if !mcassets::jar::available(cache, v) {
            eprintln!("skipped: no Minecraft client on this machine");
            return None;
        }
        // With the assets present a load failure is a real bug, not a skip.
        Some(Assets::load(cache, v, None, 0).expect("cached assets load"))
    }

    #[test]
    fn the_map_tints_shades_and_marks_the_void_like_the_renderer_would() {
        let Some(assets) = real_assets() else { return };
        let mat = |n: &str| assets.material_for(n, &HashMap::new());
        let (grass, water, stone) = (mat("grass_block"), mat("water"), mat("stone"));
        let plains = assets.biomes.id("plains").expect("plains exists");

        // 4 columns x 7 rows. Row 0 (duplicated as row 1 so its z-gradient is
        // zero): grass, water, stone, empty. Rows 2-4: a stone ramp rising
        // east. Rows 5-6: a stone ramp rising west.
        let (w, d) = (4usize, 7usize);
        let mut height = vec![MapData::EMPTY; w * d];
        let mut top = vec![0u16; w * d];
        for z in 0..2 {
            for (x, (m, h)) in [(grass, 64), (water, 62), (stone, 64)].iter().enumerate() {
                height[z * w + x] = *h;
                top[z * w + x] = *m;
            }
        }
        for z in 2..5 {
            for x in 0..w {
                height[z * w + x] = 64 + x as i32;
                top[z * w + x] = stone;
            }
        }
        for z in 5..7 {
            for x in 0..w {
                height[z * w + x] = 67 - x as i32;
                top[z * w + x] = stone;
            }
        }
        let data = MapData {
            min: [0, 0, 0],
            dims: [w as u32, d as u32],
            height,
            top,
            biomes: vec![plains; 2],
            biome_dims: [1, 2],
        };

        let img = shade(&data, &assets);
        let px = |x: usize, z: usize| img.pixels[z * w + x];

        // Plains grass is green because the biome tint made it so; the sprite
        // itself is greyscale. Water is blue the same way.
        let g = px(0, 0);
        assert!(g.g() > g.r() + 10 && g.g() > g.b() + 10, "grass not green: {g:?}");
        let wa = px(1, 0);
        assert!(wa.b() > wa.r() + 20, "water not blue: {wa:?}");
        let s = px(2, 0);
        assert!(
            s.r().abs_diff(s.g()) < 14 && s.g().abs_diff(s.b()) < 14,
            "stone not grey: {s:?}"
        );

        // Light is in the north-west sky, so the slope rising east (its face
        // leaning west) catches it and the opposite slope falls into shade.
        let (lit, dark) = (px(1, 3), px(1, 6));
        assert!(
            lit.r() as i32 + lit.g() as i32 + lit.b() as i32
                > dark.r() as i32 + dark.g() as i32 + dark.b() as i32 + 30,
            "hillshade flat or inverted: lit {lit:?} vs dark {dark:?}"
        );

        assert_eq!(
            px(3, 0),
            egui::Color32::from_rgb(12, 12, 16),
            "empty column is not the void colour"
        );
    }
}
