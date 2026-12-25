// Quarter-resolution cloud slab.
//
// Vanilla ships `clouds.png` as a 256x256 *1-bit* image, so there is nothing to
// sample and the sky is a wholly authored subsystem. This marches a single
// horizontal slab of 3D FBM with a short light march per step, which is the
// cheapest thing that gives clouds a lit side, a shadowed side and a soft edge.
//
// Quarter resolution because the result is low-frequency by construction; the
// trace pass samples this bilinearly, and the per-frame march jitter means the
// remaining noise averages out through the same accumulation buffer that
// antialiases everything else.

#import mcrender::common::{Knobs, Frame, PI, pcg, fbm3, henyey_greenstein}
#import mcrender::sky::sky_dome

@group(0) @binding(0) var<uniform> knobs: Knobs;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;

var<immediate> frame: Frame;

const STEPS: u32 = 24u;
const LIGHT_STEPS: u32 = 4u;
/// Longest span of slab a single ray will integrate. A near-horizontal ray can
/// stay inside the slab for tens of thousands of blocks; past this the march is
/// undersampled either way and the result reads as haze.
const MAX_SPAN: f32 = 12000.0;
/// Cloud droplets scatter almost everything they intercept.
const ALBEDO: f32 = 0.92;

/// Density at a point, 0..1 before the density knob scales it.
fn cloud_shape(p: vec3<f32>, octaves: i32) -> f32 {
    let h = (p.y - knobs.cloud_base) / max(knobs.cloud_thickness, 1e-3);
    if (h < 0.0 || h > 1.0) {
        return 0.0;
    }
    // Flat-bottomed and rounded on top, which is what makes a slab read as
    // cumulus rather than as fog in a box.
    let profile = smoothstep(0.0, 0.18, h) * smoothstep(1.0, 0.5, h);

    let q = p / max(knobs.cloud_scale, 1.0) + vec3<f32>(knobs.cloud_wind.x, 0.0, knobs.cloud_wind.y);
    let n = fbm3(q, octaves);
    // Coverage is a threshold on the field, so 0 clears the sky and 1 overcasts
    // it, with the same field underneath at every setting.
    let edge = 1.0 - knobs.cloud_coverage;
    return smoothstep(edge, edge + 0.22, n) * profile;
}

/// Transmittance from a point towards the sun.
///
/// The second, shallower exponential is the standard cheap stand-in for multiple
/// scattering: without it a thick cloud's interior goes black, which no real
/// cloud does.
fn light_transmittance(p: vec3<f32>) -> f32 {
    var tau = 0.0;
    var step = 6.0;
    var t = 0.0;
    for (var i = 0u; i < LIGHT_STEPS; i++) {
        t += step;
        tau += cloud_shape(p + knobs.sun_dir * t, 2) * knobs.cloud_density * step;
        step *= 2.0;
    }
    return max(exp(-tau), 0.7 * exp(-0.25 * tau));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    // Clear sky, fully transmitting.
    var scattered = vec3<f32>(0.0);
    var transmittance = 1.0;

    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    let aspect = f32(dims.x) / f32(dims.y);
    let ndc = vec2<f32>((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0) * knobs.tan_half_fov;
    let ro = knobs.cam_pos;
    let rd = normalize(knobs.cam_fwd + knobs.cam_right * ndc.x + knobs.cam_up * ndc.y);

    let top = knobs.cloud_base + knobs.cloud_thickness;
    let clear = knobs.cloud_coverage <= 0.001 || knobs.cloud_density <= 0.0
        || (rd.y <= 0.0 && ro.y <= knobs.cloud_base)
        || (rd.y >= 0.0 && ro.y >= top)
        || abs(rd.y) < 1e-4;

    if (!clear) {
        let ta = (knobs.cloud_base - ro.y) / rd.y;
        let tb = (top - ro.y) / rd.y;
        let t0 = max(min(ta, tb), 0.0);
        let t1 = min(max(ta, tb), t0 + MAX_SPAN);

        if (t1 > t0) {
            let dt = (t1 - t0) / f32(STEPS);
            // Jittered start, decorrelated per pixel and per frame. Without this
            // the fixed step lattice shows as banded shells inside the cloud.
            var seed = pcg(gid.x * 1973u + gid.y * 9277u + frame.index * 26699u);
            seed = pcg(seed);
            let jitter = f32(seed) * 2.3283064e-10;

            let cos_sun = dot(rd, knobs.sun_dir);
            // Two lobes: a strong forward one for the silver lining looking into
            // the sun, and a weak backward one so the far side is not flat.
            let phase = 4.0 * PI * mix(
                henyey_greenstein(0.62, cos_sun),
                henyey_greenstein(-0.28, cos_sun),
                0.35,
            );
            let sun_e = knobs.sun_color * knobs.sun_intensity * phase;
            let sky_e = sky_dome(knobs, vec3<f32>(0.0, 1.0, 0.0)) * 0.7;

            for (var i = 0u; i < STEPS; i++) {
                let t = t0 + (f32(i) + jitter) * dt;
                let p = ro + rd * t;
                let sigma = cloud_shape(p, 4) * knobs.cloud_density;
                if (sigma <= 1e-5) {
                    continue;
                }
                let h = clamp((p.y - knobs.cloud_base) / max(knobs.cloud_thickness, 1e-3), 0.0, 1.0);
                let source = (sun_e * light_transmittance(p) + sky_e * (0.35 + 0.65 * h)) * ALBEDO;

                // Analytic integral of a constant source across the step, rather
                // than source * dt: at high density the latter overshoots badly.
                let step_t = exp(-sigma * dt);
                scattered += transmittance * source * (1.0 - step_t);
                transmittance *= step_t;
                if (transmittance < 0.008) {
                    break;
                }
            }
        }
    }

    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(scattered, transmittance));
}
