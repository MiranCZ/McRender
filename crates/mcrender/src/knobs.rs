use encase::ShaderType;
use glam::{Vec2, Vec3};
use serde::{Deserialize, Serialize};

/// `GpuKnobs::cam_water` for a camera in the air. Must match `DRY` in common.wgsl.
pub const DRY: f32 = -1.0e30;

/// The exact bytes the trace pass sees.
///
/// encase derives WGSL layout rules (vec3 aligned to 16 but sized 12, so a
/// following scalar packs into the gap). Hand-mirroring this against a
/// `#[repr(C)]` struct is the classic source of "the roughness slider moves the
/// fog" bugs, and it degrades every time a knob is added.
///
/// `PartialEq` is load-bearing: accumulation reset is one comparison against the
/// previous frame's struct rather than a per-knob dirty-flag maze. That only
/// works because everything a re-grade can change lives in [`GpuPost`] instead.
#[derive(ShaderType, Clone, Copy, PartialEq, Debug)]
pub struct GpuKnobs {
    pub cam_pos: Vec3,
    pub cam_fwd: Vec3,
    pub cam_right: Vec3,
    pub cam_up: Vec3,
    pub sun_dir: Vec3,
    pub sun_color: Vec3,
    pub ground_albedo: Vec3,
    pub fog_tint: Vec3,
    pub cloud_wind: Vec2,
    pub tan_half_fov: f32,
    pub sun_intensity: f32,
    pub sun_cos_radius: f32,
    pub sun_solid_angle: f32,
    /// The same two numbers for the disc a stochastic mirror is allowed to see.
    /// Never narrower than the real one.
    pub spec_sun_cos_radius: f32,
    pub spec_sun_solid_angle: f32,
    pub sky_intensity: f32,
    pub turbidity: f32,
    pub max_dist: f32,
    /// Angular size of one pixel, in radians. A compute shader has no implicit
    /// derivatives, so the texture LOD is derived from this and the hit distance
    /// rather than from a gradient.
    pub pixel_cone: f32,
    pub lod_bias: f32,
    pub tint_strength: f32,
    pub tint_saturation: f32,
    pub alpha_cutoff: f32,
    pub fog_density: f32,
    pub fog_falloff: f32,
    pub fog_base: f32,
    pub fog_g: f32,
    pub cloud_coverage: f32,
    pub cloud_density: f32,
    pub cloud_base: f32,
    pub cloud_thickness: f32,
    pub cloud_scale: f32,
    pub wave_amplitude: f32,
    pub wave_scale: f32,
    pub wave_phase: f32,
    pub water_clarity: f32,
    /// Thin-lens aperture radius in blocks; 0 is the pinhole path. The UI
    /// toggle is folded in here so "off" needs no second field.
    pub dof_aperture: f32,
    pub dof_focus: f32,
    pub volumetric_intensity: f32,
    /// Multiplier on the light the emitter list casts; 0 is the off switch,
    /// folded in from the toggle the way the lens and the shafts are.
    pub emissive_intensity: f32,
    /// Fraction of sunlight a leaf passes through: the backlit glow and the
    /// softened canopy shadows both scale with it, and 0 is both off.
    pub leaf_transmission: f32,
    pub debug_mode: u32,
    pub gi_bounces: u32,
    pub horizon_enabled: u32,
    /// Height of the water surface over the camera, or [`DRY`]. The renderer
    /// fills it in, being the one that knows where the water is.
    pub cam_water: f32,
    /// Shadowed fog samples per camera ray per frame; 0 is the off switch.
    pub volumetric_samples: u32,
}

/// What the post pass sees.
///
/// Split out from [`GpuKnobs`] on one rule: if changing it can be applied to an
/// image that has already converged, it belongs here. Exposure, bloom and the
/// AgX grade all re-render in a fraction of a millisecond from the accumulated
/// radiance, so moving them must not throw away 400 samples.
#[derive(ShaderType, Clone, Copy, PartialEq, Debug)]
pub struct GpuPost {
    pub exposure: f32,
    pub bloom_intensity: f32,
    pub bloom_radius: f32,
    pub vignette: f32,
    pub agx_offset: f32,
    pub agx_slope: f32,
    pub agx_power: f32,
    pub agx_saturation: f32,
    pub debug_mode: u32,
    /// Read by the renderer, which runs the passes or does not.
    pub denoise: u32,
}

/// Per-frame volatiles, pushed as immediate data rather than written into the
/// uniform buffer: keeping the frame index out of [`GpuKnobs`] is what lets the
/// accumulation reset be a single equality test.
///
/// `repr(C)` rather than `ShaderType` because immediate data follows storage
/// layout rules, where two `u32` are simply eight bytes -- encase would round the
/// struct up to a uniform buffer's 16.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct GpuFrame {
    /// Zero-based index of the sample being taken into the current
    /// accumulation, so the low-discrepancy sequence restarts on every reset.
    pub index: u32,
    pub reset: u32,
}

/// Artist-facing state that invalidates accumulated samples.
/// Angles live here in degrees; the shader gets vectors and cosines.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub sun_elevation_deg: f32,
    pub sun_azimuth_deg: f32,
    pub sun_intensity: f32,
    /// Full angular diameter of the solar disc. The real sun is 0.53 degrees;
    /// widening it softens shadows without changing how much light arrives.
    pub sun_angular_deg: f32,
    /// Full angular diameter of the sun *as a mirror sees it*, when the mirror
    /// is a stochastic one -- a wave normal, or anything reached after a
    /// diffuse bounce. Such a lobe is a delta, so the sun cannot be sampled at
    /// it and has to be caught by the ray; at half a degree that is one hit in
    /// 10^5 carrying 60,000 radiance, which averages to a white dot rather than
    /// to a highlight at any sample count anyone will render. Widening it dims
    /// the disc in exact proportion, so the light a surface receives is
    /// unchanged and only the sharpness of the sun's reflected *image* is
    /// traded away -- and a rippled surface has no sharp image of it anyway.
    /// Below `sun_angular_deg` it has no effect: this only ever widens.
    pub sun_specular_deg: f32,
    pub sun_temperature_k: f32,
    pub sky_intensity: f32,
    pub turbidity: f32,
    pub ground_albedo: [f32; 3],
    pub fov_deg: f32,
    /// Hard on/off for depth of field. Kept separate from the aperture value so
    /// toggling it back on returns to the previous look, not to a default.
    pub dof_enabled: bool,
    /// Thin-lens aperture radius, in blocks. Bigger blurs more; at Minecraft
    /// scale ~1.0 already reads as a miniature diorama.
    pub dof_aperture: f32,
    /// Distance to the plane in perfect focus, in blocks.
    pub dof_focus: f32,
    pub max_dist: f32,
    pub lod_bias: f32,
    pub tint_strength: f32,
    pub tint_saturation: f32,
    /// Raising this thins foliage; lowering it fills canopies in.
    pub alpha_cutoff: f32,
    pub fog_density: f32,
    /// Scale height of the fog layer, in blocks.
    pub fog_height: f32,
    pub fog_base: f32,
    pub fog_g: f32,
    pub fog_tint: [f32; 3],
    /// Whether emissive blocks cast light on their surroundings, via the baked
    /// light list. Off restores glow-on-direct-hit-only exactly.
    pub emissive_enabled: bool,
    /// Strength of the cast light. 1.0 makes a directly-seen glowstone face and
    /// the light it throws the same radiance.
    pub emissive_intensity: f32,
    /// Fraction of sunlight a leaf passes through: backlit canopies glow and
    /// canopy shadows soften toward the leaf colour. 0 restores opaque foliage.
    pub leaf_transmission: f32,
    /// Whether the fog's solar in-scatter is shadowed by terrain -- the
    /// difference between a glow around the sun and beams through a treeline.
    /// Off restores the unshadowed analytic lobe exactly.
    pub volumetric_enabled: bool,
    /// Shadowed fog samples per camera ray per frame. Each costs one shadow
    /// ray; the accumulation converges the same image from any of them, so this
    /// buys a calmer live preview rather than a better export.
    pub volumetric_samples: u32,
    /// Strength of the shafts. 1.0 is the physical single-scatter term.
    pub volumetric_intensity: f32,
    pub cloud_coverage: f32,
    pub cloud_density: f32,
    pub cloud_base: f32,
    pub cloud_thickness: f32,
    pub cloud_scale: f32,
    pub cloud_wind: [f32; 2],
    /// Steepness of the waves on open water, 0 = mirror-flat. Smaller water is
    /// calmer by itself.
    pub wave_amplitude: f32,
    /// Wavelength of the longest wave on open water, in blocks.
    pub wave_scale: f32,
    /// Placement of the wave field, like `cloud_wind`: a stills tool wants to
    /// place the waves, not animate them.
    pub wave_phase: f32,
    /// Metres of water after which the biome tint has applied once; smaller is
    /// murkier.
    pub water_clarity: f32,
    pub debug_mode: u32,
    /// Indirect bounces per path. 0 is the pre-M4 analytic ambient, kept as the
    /// fast preview and as the A/B reference for the path-traced result.
    pub gi_bounces: u32,
    /// Whether camera rays that leave the voxel window fall back to the baked
    /// horizon heightfield. Only meaningful when one was baked: this can turn a
    /// ring off, never on.
    pub horizon_enabled: bool,
}

/// How much the preview spends per frame.
///
/// Deliberately not part of [`Preset`]: a look must render the same wherever it
/// is loaded, so this belongs to the person at the keyboard rather than to the
/// image, and it must never reach a PNG's provenance or `shoot`.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Quality {
    /// The cheap knobs, always. For scrubbing and for finding a framing.
    Fast,
    /// Cheap while the camera moves, the full preset once it stops.
    #[default]
    Auto,
    /// The preset as written -- which is also what render mode and `shoot` do.
    Full,
}

impl Quality {
    pub const ALL: [Quality; 3] = [Quality::Fast, Quality::Auto, Quality::Full];

    pub fn label(self) -> &'static str {
        match self {
            Quality::Fast => "fast",
            Quality::Auto => "auto",
            Quality::Full => "full",
        }
    }

    /// The settings to render with. `moving` has to be a wall-clock fact about
    /// the camera and not something read back out of the knobs: dropping quality
    /// changes the knobs, so a knob-derived "something moved" would see its own
    /// downgrade as movement and hold the preview cheap for ever.
    pub fn apply(self, s: &Settings, moving: bool) -> Settings {
        match self {
            Quality::Fast => s.fast(),
            Quality::Auto if moving => s.fast(),
            _ => *s,
        }
    }
}

/// Artist-facing state that can be applied after the fact.
#[derive(Clone, Copy, PartialEq, Debug, Serialize, Deserialize)]
#[serde(default)]
pub struct PostSettings {
    pub exposure_ev: f32,
    pub bloom_intensity: f32,
    pub bloom_radius: f32,
    pub vignette: f32,
    pub agx_offset: f32,
    pub agx_slope: f32,
    pub agx_power: f32,
    pub agx_saturation: f32,
    /// Smooth out the noise that is left. Not a knob of the look so much as of
    /// how long one is willing to wait for it.
    pub denoise: bool,
}

/// A named look: everything needed to reproduce an image except where the camera
/// stands and which world it is looking at.
#[derive(Clone, Copy, PartialEq, Debug, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Preset {
    pub settings: Settings,
    pub post: PostSettings,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            sun_elevation_deg: 24.0,
            sun_azimuth_deg: 135.0,
            sun_intensity: 3.0,
            sun_angular_deg: 0.53,
            sun_specular_deg: 12.0,
            sun_temperature_k: 5600.0,
            sky_intensity: 1.0,
            turbidity: 2.8,
            ground_albedo: [0.25, 0.24, 0.20],
            fov_deg: 70.0,
            dof_enabled: false,
            dof_aperture: 0.15,
            dof_focus: 40.0,
            max_dist: 2048.0,
            lod_bias: 0.0,
            tint_strength: 1.0,
            tint_saturation: 1.0,
            alpha_cutoff: 0.5,
            fog_density: 0.0007,
            fog_height: 90.0,
            fog_base: 62.0,
            fog_g: 0.76,
            fog_tint: [1.0, 1.0, 1.0],
            emissive_enabled: true,
            emissive_intensity: 1.0,
            leaf_transmission: 0.3,
            volumetric_enabled: true,
            volumetric_samples: 2,
            volumetric_intensity: 1.0,
            cloud_coverage: 0.45,
            cloud_density: 0.06,
            cloud_base: 480.0,
            cloud_thickness: 180.0,
            cloud_scale: 300.0,
            cloud_wind: [0.0, 0.0],
            wave_amplitude: 0.35,
            wave_scale: 12.0,
            wave_phase: 0.0,
            water_clarity: 8.0,
            debug_mode: 0,
            gi_bounces: 2,
            horizon_enabled: true,
        }
    }
}

impl Default for PostSettings {
    fn default() -> Self {
        Self {
            // Film speed, not a fudge: the sky model hands back photometric
            // units scaled by `SKY_UNIT`, and this is what lands a clear-day
            // scene on the middle of AgX's curve. Measured by sweeping it.
            exposure_ev: 1.5,
            bloom_intensity: 0.045,
            bloom_radius: 1.0,
            vignette: 0.25,
            agx_offset: 0.0,
            agx_slope: 1.0,
            agx_power: 1.0,
            agx_saturation: 1.0,
            denoise: false,
        }
    }
}

/// Linear sRGB of a blackbody at `kelvin`, normalised to unit luminance.
///
/// Normalised deliberately: an un-normalised Planckian curve makes the colour
/// temperature slider double as a brightness slider, and then the two fight every
/// time the look is adjusted.
///
/// Kim et al.'s cubic fit to the Planckian locus in CIE 1931 xy, valid over
/// 1667-25000 K, then xyY -> XYZ -> linear sRGB.
pub fn blackbody_rgb(kelvin: f32) -> Vec3 {
    let t = kelvin.clamp(1667.0, 25000.0) as f64;
    let (i1, i2, i3) = (1.0 / t, 1.0 / (t * t), 1.0 / (t * t * t));
    let x = if t < 4000.0 {
        -0.266_123_9e9 * i3 - 0.234_358_9e6 * i2 + 0.877_695_6e3 * i1 + 0.179_910
    } else {
        -3.025_846_9e9 * i3 + 2.107_037_9e6 * i2 + 0.222_634_7e3 * i1 + 0.240_390
    };
    let (x2, x3) = (x * x, x * x * x);
    let y = if t < 2222.0 {
        -1.106_381_4 * x3 - 1.348_110_20 * x2 + 2.185_558_32 * x - 0.202_196_83
    } else if t < 4000.0 {
        -0.954_947_6 * x3 - 1.374_185_93 * x2 + 2.091_370_15 * x - 0.167_488_67
    } else {
        3.081_758_0 * x3 - 5.873_386_70 * x2 + 3.751_129_97 * x - 0.370_014_83
    };

    // xyY with Y = 1: X = x/y, Z = (1 - x - y)/y.
    let yy = y.max(1e-4);
    let (cx, cz) = (x / yy, (1.0 - x - y) / yy);
    let rgb = Vec3::new(
        (3.240_454_2 * cx - 1.537_138_5 - 0.498_531_4 * cz) as f32,
        (-0.969_266_0 * cx + 1.876_010_8 + 0.041_556_0 * cz) as f32,
        (0.055_643_4 * cx - 0.204_025_9 + 1.057_225_2 * cz) as f32,
    )
    .max(Vec3::ZERO);
    let l = rgb.dot(Vec3::new(0.2126, 0.7152, 0.0722));
    if l <= 1e-5 {
        Vec3::ONE
    } else {
        rgb / l
    }
}

impl Settings {
    /// Extinction of the direct sunbeam by the air it crosses, per channel.
    ///
    /// Preetham models the sky but not the beam, and without this a two-degree
    /// sun is as white and nearly as bright as a noon one -- so a sunset renders
    /// as noon with long shadows.
    ///
    /// Air mass from Kasten-Young, which stays finite at the horizon where a
    /// plain `1/sin(elevation)` diverges.
    fn sun_extinction(&self) -> Vec3 {
        let h = self.sun_elevation_deg.max(-3.0);
        let m = 1.0 / (h.to_radians().sin() + 0.50572 * (h + 6.07995).max(0.5).powf(-1.6364));

        // Rayleigh, 0.00879 * lambda^-4.09 at 680/550/440 nm.
        let rayleigh = Vec3::new(0.0444, 0.1050, 0.2640);
        // Aerosol, Angstrom beta * lambda^-1.3. Kept as its own term rather than
        // folded in as a multiplier on Rayleigh: haze is nearly grey next to
        // Rayleigh's fourth power, and scaling the Rayleigh vector by turbidity
        // would turn a merely hazy noon sun orange.
        let beta = 0.02 * (self.turbidity - 1.8).max(0.0);
        let tau = rayleigh + Vec3::new(1.651, 2.175, 2.907) * beta;

        // Capped because past ~30 air masses the beam is a hard monochromatic
        // red and the remaining difference is invisible under any exposure.
        (-tau * m.clamp(1.0, 30.0)).exp()
    }

    /// The same look with the three knobs the preview can afford to drop.
    ///
    /// Each is already an exact skip test in the shader -- zero bounces takes
    /// the analytic ambient, zero shaft samples takes the unshadowed lobe, zero
    /// aperture takes the pinhole -- so the cheap path is knobs, not a second
    /// code path that could drift from the first.
    pub fn fast(&self) -> Settings {
        Settings {
            gi_bounces: 0,
            volumetric_enabled: false,
            dof_enabled: false,
            emissive_enabled: false,
            leaf_transmission: 0.0,
            ..*self
        }
    }

    pub fn sun_dir(&self) -> Vec3 {
        let el = self.sun_elevation_deg.to_radians();
        let az = self.sun_azimuth_deg.to_radians();
        Vec3::new(el.cos() * az.cos(), el.sin(), el.cos() * az.sin()).normalize()
    }

    /// Build the trace uniform. `height` is the render target's, not the window's.
    pub fn to_gpu(&self, cam: &crate::camera::Camera, height: u32) -> GpuKnobs {
        // Clamped because a preset is a hand-editable JSON file: 0 degrees makes
        // every ray identical, and 180 sends tan() to infinity.
        let tan_half_fov = (self.fov_deg.clamp(1.0, 179.0).to_radians() * 0.5).tan();
        // In f64 because the solid angle of a half-degree disc is ~7e-5, and
        // 1 - cos(r) computed in f32 throws away five of its seven digits.
        let r = (self.sun_angular_deg.clamp(0.01, 45.0) as f64).to_radians() * 0.5;
        let half_sin = (r * 0.5).sin();
        // Only ever wider: a preset that already asked for a soft sun gets the
        // sun it asked for in reflections too.
        let sr = ((self.sun_specular_deg.clamp(0.01, 90.0) as f64).to_radians() * 0.5).max(r);
        let spec_half_sin = (sr * 0.5).sin();
        GpuKnobs {
            cam_pos: cam.pos,
            cam_fwd: cam.forward(),
            cam_right: cam.right(),
            cam_up: cam.up(),
            sun_dir: self.sun_dir(),
            // Extinction folded in here rather than applied in the shader, so
            // every consumer of the sun -- direct light, the disc, the fog lobe,
            // the cloud march -- reddens and dims together by construction.
            sun_color: blackbody_rgb(self.sun_temperature_k) * self.sun_extinction(),
            ground_albedo: Vec3::from_array(self.ground_albedo),
            fog_tint: Vec3::from_array(self.fog_tint),
            cloud_wind: Vec2::from_array(self.cloud_wind),
            tan_half_fov,
            sun_intensity: self.sun_intensity,
            sun_cos_radius: r.cos() as f32,
            // 2*pi*(1 - cos r), written as 4*pi*sin^2(r/2) to keep the digits.
            sun_solid_angle: (4.0 * std::f64::consts::PI * half_sin * half_sin) as f32,
            spec_sun_cos_radius: sr.cos() as f32,
            spec_sun_solid_angle: (4.0 * std::f64::consts::PI * spec_half_sin * spec_half_sin)
                as f32,
            sky_intensity: self.sky_intensity,
            turbidity: self.turbidity,
            max_dist: self.max_dist,
            pixel_cone: 2.0 * tan_half_fov / height.max(1) as f32,
            lod_bias: self.lod_bias,
            tint_strength: self.tint_strength,
            tint_saturation: self.tint_saturation,
            alpha_cutoff: self.alpha_cutoff,
            fog_density: self.fog_density,
            fog_falloff: 1.0 / self.fog_height.max(1.0),
            fog_base: self.fog_base,
            fog_g: self.fog_g.clamp(-0.95, 0.95),
            cloud_coverage: self.cloud_coverage,
            cloud_density: self.cloud_density,
            cloud_base: self.cloud_base,
            cloud_thickness: self.cloud_thickness.max(1.0),
            cloud_scale: self.cloud_scale.max(1.0),
            wave_amplitude: self.wave_amplitude.clamp(0.0, 1.0),
            // Both divide: a zero from a hand-edited preset is a NaN surface.
            wave_scale: self.wave_scale.max(1.0),
            wave_phase: self.wave_phase,
            water_clarity: self.water_clarity.max(0.5),
            // The toggle collapses to aperture 0, which is the shader's "skip
            // the lens" test -- off costs nothing and needs no uniform of its
            // own. Focus is floored because rays converging on the camera
            // itself are a degenerate lens, not a look.
            dof_aperture: if self.dof_enabled { self.dof_aperture.clamp(0.0, 8.0) } else { 0.0 },
            dof_focus: self.dof_focus.max(0.1),
            volumetric_intensity: self.volumetric_intensity.clamp(0.0, 8.0),
            // The toggle collapses to intensity 0, the shader's own skip test,
            // like the lens and the shafts.
            emissive_intensity: if self.emissive_enabled {
                self.emissive_intensity.clamp(0.0, 100.0)
            } else {
                0.0
            },
            leaf_transmission: self.leaf_transmission.clamp(0.0, 1.0),
            debug_mode: self.debug_mode,
            // Clamped because a preset is hand-editable JSON and this is a
            // per-pixel loop bound: an absurd value is a device timeout.
            gi_bounces: self.gi_bounces.min(4),
            horizon_enabled: u32::from(self.horizon_enabled),
            cam_water: DRY,
            // Like the lens, the toggle collapses to the shader's own skip test
            // -- zero samples is what selects the unshadowed lobe -- so off
            // needs no uniform of its own. Clamped for the same reason
            // `gi_bounces` is: this bounds a per-pixel loop that casts rays.
            volumetric_samples: if self.volumetric_enabled {
                self.volumetric_samples.clamp(1, 8)
            } else {
                0
            },
        }
    }
}

impl PostSettings {
    pub fn to_gpu(&self, debug_mode: u32) -> GpuPost {
        GpuPost {
            exposure: self.exposure_ev,
            bloom_intensity: self.bloom_intensity,
            bloom_radius: self.bloom_radius,
            vignette: self.vignette,
            agx_offset: self.agx_offset,
            agx_slope: self.agx_slope,
            agx_power: self.agx_power,
            agx_saturation: self.agx_saturation,
            debug_mode,
            // The debug views are not light, except for the one that is.
            denoise: u32::from(self.denoise && matches!(debug_mode, 0 | 8)),
        }
    }
}

pub const DEBUG_MODES: [&str; 9] = [
    "shaded",
    "normals",
    "albedo",
    "step count",
    "sun visibility",
    "element count",
    "biome tint",
    "mip level",
    "indirect only",
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn denoising_is_asked_for_and_leaves_the_debug_views_alone() {
        assert_eq!(PostSettings::default().to_gpu(0).denoise, 0);
        let on = PostSettings { denoise: true, ..PostSettings::default() };
        assert_eq!(on.to_gpu(0).denoise, 1);
        // Normals, depth and the like are not light, and must be shown as they are.
        assert_eq!(on.to_gpu(1).denoise, 0);
    }

    #[test]
    fn a_wider_sun_dims_its_disc_by_exactly_the_solid_angle_it_gained() {
        // The angular-diameter knob must only soften shadows. If disc radiance
        // did not fall as 1/omega, widening the sun would also brighten the sky
        // around it, and the knob would be unusable as a shadow control.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let narrow = Settings { sun_angular_deg: 0.5, ..Settings::default() }.to_gpu(&cam, 1080);
        let wide = Settings { sun_angular_deg: 5.0, ..Settings::default() }.to_gpu(&cam, 1080);

        let ratio = wide.sun_solid_angle / narrow.sun_solid_angle;
        assert!(
            (ratio - 100.0).abs() < 1.0,
            "ten times the diameter must be ~100x the solid angle, got {ratio}"
        );
        assert!(narrow.sun_cos_radius > wide.sun_cos_radius);
    }

    #[test]
    fn the_disc_a_stochastic_mirror_sees_only_ever_widens() {
        // The regularisation exists to bound variance, so it must never be able
        // to make the sun *smaller* than the one the preset asked for -- that
        // would turn a soft-sun look into a firefly source instead of curing
        // one.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let soft = Settings {
            sun_angular_deg: 20.0,
            sun_specular_deg: 12.0,
            ..Settings::default()
        }
        .to_gpu(&cam, 1080);
        assert_eq!(soft.spec_sun_solid_angle, soft.sun_solid_angle);
        assert_eq!(soft.spec_sun_cos_radius, soft.sun_cos_radius);

        // And where it does widen, it widens by exactly the solid angle the
        // diameter gained, so dividing intensity by it conserves irradiance.
        let d = Settings::default().to_gpu(&cam, 1080);
        assert!(d.spec_sun_cos_radius < d.sun_cos_radius);
        let ratio = d.spec_sun_solid_angle / d.sun_solid_angle;
        let expect = (12.0f32 / 0.53).powi(2);
        assert!(
            (ratio / expect - 1.0).abs() < 0.01,
            "12 degrees against 0.53 is ~{expect}x the solid angle, got {ratio}"
        );
    }

    #[test]
    fn colour_temperature_shifts_hue_without_shifting_brightness() {
        let luma = |c: Vec3| c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        for k in [1800.0, 3200.0, 5600.0, 6500.0, 12000.0] {
            let c = blackbody_rgb(k);
            assert!((luma(c) - 1.0).abs() < 1e-3, "{k}K has luminance {}", luma(c));
        }
        // Warm is red-dominant, cool is blue-dominant; the crossover is daylight.
        assert!(blackbody_rgb(2000.0).x > blackbody_rgb(2000.0).z);
        assert!(blackbody_rgb(12000.0).z > blackbody_rgb(12000.0).x);
    }

    #[test]
    fn a_low_sun_is_dimmer_and_redder_than_a_high_one() {
        let at = |deg| Settings { sun_elevation_deg: deg, ..Settings::default() }.sun_extinction();
        let luma = |c: Vec3| c.dot(Vec3::new(0.2126, 0.7152, 0.0722));
        let noon = at(90.0);
        let set = at(0.0);

        // One air mass costs little and tints only slightly warm.
        assert!(luma(noon) > 0.8, "noon extinction {noon:?}");
        assert!(noon.x / noon.z < 1.5, "noon should be near-neutral, got {noon:?}");
        // Nearly forty air masses at the horizon, and blue goes first.
        assert!(set.x > 5.0 * set.z, "sunset should be red-dominant, got {set:?}");
        assert!(luma(set) < 0.35 * luma(noon), "sunset should be much dimmer, got {set:?}");

        // Monotone: no elevation is dimmer than one below it.
        let mut prev = 0.0;
        for deg in [0.0, 5.0, 15.0, 35.0, 60.0, 90.0] {
            let l = luma(at(deg));
            assert!(l >= prev, "{deg} deg is dimmer than the elevation below it");
            prev = l;
        }
    }

    #[test]
    fn a_hostile_bounce_count_cannot_become_a_gpu_loop_bound() {
        // Presets are hand-editable JSON, and gi_bounces bounds a per-pixel
        // loop: unclamped, a stray value is a device timeout, not a bad image.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let s = Settings { gi_bounces: 100_000, ..Settings::default() };
        assert_eq!(s.to_gpu(&cam, 1080).gi_bounces, 4);
    }

    #[test]
    fn hostile_water_knobs_cannot_reach_the_shader_unclamped() {
        // wave_scale and water_clarity are divisors in the shader: a zero or a
        // negative from a hand-edited preset is a NaN water surface.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let s = Settings {
            wave_scale: -5.0,
            water_clarity: 0.0,
            wave_amplitude: 900.0,
            ..Settings::default()
        };
        let g = s.to_gpu(&cam, 1080);
        assert_eq!(g.wave_scale, 1.0);
        assert_eq!(g.water_clarity, 0.5);
        assert_eq!(g.wave_amplitude, 1.0);
    }

    #[test]
    fn the_dof_toggle_is_a_real_off_switch() {
        // Off must reach the shader as aperture exactly 0.0 -- that zero is the
        // branch test that keeps the pinhole path untouched -- regardless of
        // what the aperture slider holds. On, hostile preset values clamp.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let off = Settings { dof_enabled: false, dof_aperture: 5.0, ..Settings::default() };
        assert_eq!(off.to_gpu(&cam, 1080).dof_aperture, 0.0);

        let hostile = Settings {
            dof_enabled: true,
            dof_aperture: 900.0,
            dof_focus: -3.0,
            ..Settings::default()
        };
        let g = hostile.to_gpu(&cam, 1080);
        assert_eq!(g.dof_aperture, 8.0);
        assert_eq!(g.dof_focus, 0.1);
    }

    #[test]
    fn the_volumetric_toggle_is_a_real_off_switch() {
        // Off must reach the shader as exactly zero samples whatever the sample
        // slider holds -- that zero is the branch that keeps the unshadowed
        // analytic lobe, and therefore the pre-shaft image, untouched.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let off = Settings {
            volumetric_enabled: false,
            volumetric_samples: 8,
            ..Settings::default()
        };
        assert_eq!(off.to_gpu(&cam, 1080).volumetric_samples, 0);

        // On, the sample count bounds a per-pixel loop that casts a ray each
        // time round: a hand-edited preset must not be able to hang the device.
        let hostile = Settings {
            volumetric_enabled: true,
            volumetric_samples: 100_000,
            volumetric_intensity: -4.0,
            ..Settings::default()
        };
        let g = hostile.to_gpu(&cam, 1080);
        assert_eq!(g.volumetric_samples, 8);
        assert_eq!(g.volumetric_intensity, 0.0);

        // Zero samples with the toggle on would silently mean "off" and then
        // divide by zero in the shader; it has to floor at one.
        let zero = Settings {
            volumetric_enabled: true,
            volumetric_samples: 0,
            ..Settings::default()
        };
        assert_eq!(zero.to_gpu(&cam, 1080).volumetric_samples, 1);

        // And the toggle must be part of the equality that resets accumulation,
        // or flipping it would average a shafted image into an unshafted one.
        let on = Settings { volumetric_enabled: true, ..Settings::default() };
        assert_ne!(on.to_gpu(&cam, 1080), off.to_gpu(&cam, 1080));
    }

    #[test]
    fn the_emissive_toggle_is_a_real_off_switch() {
        // Off must reach the shader as intensity exactly 0.0 -- that zero is
        // the branch test that skips emitter sampling entirely -- whatever the
        // strength slider holds. On, hostile preset values clamp.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let off = Settings {
            emissive_enabled: false,
            emissive_intensity: 7.0,
            ..Settings::default()
        };
        assert_eq!(off.to_gpu(&cam, 1080).emissive_intensity, 0.0);

        let hostile = Settings {
            emissive_enabled: true,
            emissive_intensity: 1e9,
            ..Settings::default()
        };
        assert_eq!(hostile.to_gpu(&cam, 1080).emissive_intensity, 100.0);

        // The toggle must be part of the equality that resets accumulation, or
        // flipping it would average a lit image into an unlit one.
        let on = Settings { emissive_enabled: true, ..Settings::default() };
        assert_ne!(on.to_gpu(&cam, 1080), off.to_gpu(&cam, 1080));
    }

    #[test]
    fn leaf_transmission_reaches_the_shader_clamped_and_zero_is_exact() {
        // Zero is the branch test that restores opaque foliage bit-for-bit, so
        // it must arrive as exactly 0.0, and a hand-edited preset cannot push
        // a leaf past passing all the light through.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let zero = Settings { leaf_transmission: 0.0, ..Settings::default() };
        assert_eq!(zero.to_gpu(&cam, 1080).leaf_transmission, 0.0);
        let hostile = Settings { leaf_transmission: 40.0, ..Settings::default() };
        assert_eq!(hostile.to_gpu(&cam, 1080).leaf_transmission, 1.0);
        let neg = Settings { leaf_transmission: -3.0, ..Settings::default() };
        assert_eq!(neg.to_gpu(&cam, 1080).leaf_transmission, 0.0);
    }

    #[test]
    fn the_horizon_toggle_reaches_the_shader_as_a_flag() {
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let on = Settings { horizon_enabled: true, ..Settings::default() };
        let off = Settings { horizon_enabled: false, ..Settings::default() };
        assert_eq!(on.to_gpu(&cam, 1080).horizon_enabled, 1);
        assert_eq!(off.to_gpu(&cam, 1080).horizon_enabled, 0);
        // It must also be part of the equality that resets accumulation, or
        // toggling would blend two different images together.
        assert_ne!(on.to_gpu(&cam, 1080), off.to_gpu(&cam, 1080));
    }

    #[test]
    fn the_cheap_preview_reaches_the_shader_as_the_skips_it_already_has() {
        // Each override has to land on the exact value the shader branches on,
        // not merely on something small: a preview at one bounce and a hundredth
        // of an aperture would cost nearly full price for no visible difference.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let s = Settings {
            gi_bounces: 4,
            volumetric_enabled: true,
            dof_enabled: true,
            dof_aperture: 2.0,
            ..Settings::default()
        };
        let g = s.fast().to_gpu(&cam, 1080);
        assert_eq!(g.gi_bounces, 0);
        assert_eq!(g.volumetric_samples, 0);
        assert_eq!(g.dof_aperture, 0.0);
        assert_eq!(g.emissive_intensity, 0.0);
        assert_eq!(g.leaf_transmission, 0.0);

        // And nothing else moves, or the preview would be showing a different
        // look rather than a cheaper render of the same one.
        assert_eq!(g.sun_dir, s.to_gpu(&cam, 1080).sun_dir);
        assert_eq!(g.fog_density, s.to_gpu(&cam, 1080).fog_density);
    }

    #[test]
    fn full_quality_is_the_preset_untouched_and_fast_is_not() {
        // Render mode renders at Full, and the whole point of that is that the
        // viewer and `shoot` agree. If Full ever diverged from `to_gpu`, the
        // image on screen would stop being the image the preset describes.
        let cam = crate::camera::Camera::new(Vec3::ZERO);
        let s = Settings::default();
        let plain = s.to_gpu(&cam, 1080);
        for moving in [false, true] {
            assert_eq!(Quality::Full.apply(&s, moving).to_gpu(&cam, 1080), plain);
            assert_eq!(Quality::Fast.apply(&s, moving).to_gpu(&cam, 1080), s.fast().to_gpu(&cam, 1080));
        }
        assert_eq!(Quality::Auto.apply(&s, false).to_gpu(&cam, 1080), plain);
        assert_eq!(Quality::Auto.apply(&s, true).to_gpu(&cam, 1080), s.fast().to_gpu(&cam, 1080));

        // The two must differ under the equality that drives accumulation, or
        // stopping the camera would average a cheap image into an expensive one.
        assert_ne!(s.fast().to_gpu(&cam, 1080), plain);
    }

    #[test]
    fn a_preset_round_trips_through_json() {
        let mut p = Preset::default();
        p.settings.turbidity = 6.25;
        p.post.exposure_ev = -1.5;
        let json = serde_json::to_string(&p).unwrap();
        assert_eq!(serde_json::from_str::<Preset>(&json).unwrap(), p);
    }

    #[test]
    fn a_preset_written_by_an_older_build_still_loads() {
        // Every field is #[serde(default)], so a preset saved before a knob
        // existed loads with that knob at its default rather than failing.
        let p: Preset = serde_json::from_str(r#"{"settings":{"turbidity":9.0}}"#).unwrap();
        assert_eq!(p.settings.turbidity, 9.0);
        assert_eq!(p.settings.fov_deg, Settings::default().fov_deg);
        assert_eq!(p.post, PostSettings::default());
    }
}
