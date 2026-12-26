// Smooth out what noise is left, as far as each pixel's own error allows.
//
// An edge-avoiding a-trous filter in the manner of SVGF (Schied et al. 2017),
// for a still that accumulates: the variance is measured over the samples of a
// pixel rather than guessed from its neighbours, and it is the variance of their
// mean. So the filter narrows as the image converges, and on a finished one it
// does nothing.
//
// What it works on is light, not colour, and in two layers. The light on the
// surface has the surface's own colour divided out first and multiplied back at
// the end, which keeps the texture of a block out of its reach however strongly
// it smooths. The haze in front never touched the surface: it is smoothed across
// whatever edges lie behind it, and only where it ends is a depth of its own.

#import mcrender::common::{Knobs, Post, luminance}

@group(0) @binding(0) var<uniform> knobs: Knobs;
/// Radiance sum in rgb, sample count in a. Written by trace.wgsl.
@group(0) @binding(1) var<storage, read> accum: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> lum_m2: array<f32>;
/// What the camera ray met, as `pack_guide` in trace.wgsl leaves it.
@group(0) @binding(3) var<storage, read> guides: array<vec4<u32>>;
/// Light on the surface in rgb, and the standard error of its luminance in a.
@group(0) @binding(4) var src: texture_2d<f32>;
@group(0) @binding(5) var dst: texture_storage_2d<rgba16float, write>;
/// The same for the haze.
@group(0) @binding(6) var haze_src: texture_2d<f32>;
@group(0) @binding(7) var haze_dst: texture_storage_2d<rgba16float, write>;
/// The haze's share of `accum`, and its own M2 in a.
@group(0) @binding(8) var<storage, read> haze_accum: array<vec4<f32>>;

struct Pass {
    /// Pixels between the taps of this pass.
    step: u32,
}
var<immediate> pc: Pass;

/// How many of its own standard errors a pixel may differ from its neighbour by
/// before the two stop being the same light.
const SIGMA: f32 = 2.0;
/// Haze has no detail to lose, only shafts.
const SIGMA_HAZE: f32 = 4.0;
/// How fast haze stops matching as the distance behind it changes.
const HAZE_DEPTH: f32 = 16.0;
/// Squared distance between two mean normals at which they stop matching.
const MIXED: f32 = 0.004;
/// Under this many samples the spread among them says less than the spread
/// among the neighbours.
const TRUSTED: f32 = 8.0;
/// A pixel that outshines all its neighbours is a stray sample rather than a small
/// lamp if its error is at least this share of it.
const STRAY: f32 = 0.2;
/// Samples at which the raw mean counts for as much as the smoothed one. Noise
/// falls with more of them and what smoothing gets wrong does not.
const HANDOVER: f32 = 300.0;
/// Keeps half floats in range. Only the sun is brighter, and it is not filtered.
const BRIGHTEST: f32 = 3e4;

struct Guide {
    albedo: vec3<f32>,
    /// One over the distance; 0 for the sky.
    near: f32,
    /// Shorter than one where the samples of the pixel met different faces.
    normal: vec3<f32>,
}

fn guide(i: u32) -> Guide {
    let g = guides[i];
    let a = unpack2x16float(g.x);
    let b = unpack2x16float(g.y);
    let c = unpack2x16float(g.z);
    var out: Guide;
    out.albedo = max(vec3<f32>(a, b.x), vec3<f32>(0.02));
    out.near = b.y;
    out.normal = vec3<f32>(c, unpack2x16float(g.w).x);
    return out;
}

/// Not normalised: a unit along the view axis, so that dividing by a guide's
/// `near` lands on the surface to within how far the pixel is off centre.
fn ray(p: vec2<i32>, dims: vec2<u32>) -> vec3<f32> {
    let uv = (vec2<f32>(p) + 0.5) / vec2<f32>(dims);
    let ndc = vec2<f32>((uv.x * 2.0 - 1.0) * f32(dims.x) / f32(dims.y), 1.0 - uv.y * 2.0) * knobs.tan_half_fov;
    return normalize(knobs.cam_fwd + knobs.cam_right * ndc.x + knobs.cam_up * ndc.y);
}

/// How far the geometry says two pixels are the same surface.
fn same_surface(p: Guide, pp: vec3<f32>, n: vec3<f32>, slack: f32, q: Guide, pq: vec3<f32>) -> f32 {
    if (q.near <= 0.0) { return 0.0; }
    // Lengths and all: a pixel that is one part another face is antialiasing, and
    // taking its neighbours' word for it would undo that.
    let turned = p.normal - q.normal;
    let off = abs(dot(n, pq - pp));
    return exp(-dot(turned, turned) / MIXED - off / slack);
}

/// The kernel of every pass, a B3 spline: 3/8, 1/4, 1/16 out from the middle.
fn tap(x: i32, y: i32) -> f32 {
    let k = vec2<f32>(vec2<i32>(abs(x), abs(y)));
    let w = select(select(vec2<f32>(0.0625), vec2<f32>(0.25), k < vec2<f32>(1.5)), vec2<f32>(0.375), k < vec2<f32>(0.5));
    return w.x * w.y;
}

/// The two layers of a pixel as they were accumulated.
struct Layers {
    light: vec3<f32>,
    haze: vec3<f32>,
}

fn layers(i: u32, albedo: vec3<f32>) -> Layers {
    let n = max(accum[i].a, 1.0);
    var out: Layers;
    out.haze = min(haze_accum[i].rgb / n, vec3<f32>(BRIGHTEST));
    out.light = min(max(accum[i].rgb / n - out.haze, vec3<f32>(0.0)) / albedo, vec3<f32>(BRIGHTEST));
    return out;
}

fn at_index(p: vec2<i32>, dims: vec2<u32>) -> u32 {
    return u32(p.y) * dims.x + u32(p.x);
}

@compute @workgroup_size(8, 8, 1)
fn prepare(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let at = vec2<i32>(gid.xy);
    let i = at_index(at, dims);
    let hi = vec2<i32>(dims) - 1;
    let g = guide(i);
    let own = layers(i, g.albedo);
    let n = accum[i].a;

    // Of the two layers' means. The haze and the light are drawn independently,
    // so what the haze does not account for is the light's.
    var spread = vec2<f32>(0.0);
    if (n > 1.5) {
        let scale = luminance(g.albedo);
        let all = max(lum_m2[i], 0.0);
        let hazy = max(haze_accum[i].a, 0.0);
        spread = vec2<f32>(max(all - hazy, 0.02 * all) / (scale * scale), hazy) / ((n - 1.0) * n);
    }

    // Under a few samples the neighbours, which are samples of nearly the same
    // thing, know better.
    if (n < TRUSTED) {
        let nrm = g.normal / max(length(g.normal), 1e-3);
        var sum = vec4<f32>(0.0);
        var count = vec2<f32>(0.0);
        for (var y = -3; y <= 3; y++) {
            for (var x = -3; x <= 3; x++) {
                let j = at_index(clamp(at + vec2<i32>(x, y), vec2<i32>(0), hi), dims);
                let q = guide(j);
                let l = layers(j, q.albedo);
                let lum = vec2<f32>(luminance(l.light), luminance(l.haze));
                let use_it = vec2<f32>(f32(q.near > 0.0 && dot(nrm, q.normal) > 0.9), 1.0);
                sum += vec4<f32>(lum, lum * lum) * use_it.xyxy;
                count += use_it;
            }
        }
        count = max(count, vec2<f32>(1.0));
        let m = sum.xy / count;
        let around = max(sum.zw / count - m * m, vec2<f32>(0.0));
        spread = mix(around, spread, clamp((n - 1.0) / (TRUSTED - 1.0), 0.0, 1.0));
    }

    var err = sqrt(spread);
    let lum = vec2<f32>(luminance(own.light), luminance(own.haze));
    var keep = vec2<f32>(1.0);
    // Not where a pixel is part one thing and part another: a sliver of sky does
    // outshine what is around it.
    let whole = length(g.normal);
    if (any(err > STRAY * lum) && (whole > 0.98 || whole < 0.02)) {
        var most = vec2<f32>(0.0);
        for (var k = 0; k < 9; k++) {
            if (k == 4) { continue; }
            let j = at_index(clamp(at + vec2<i32>(k % 3 - 1, k / 3 - 1), vec2<i32>(0), hi), dims);
            let l = layers(j, guide(j).albedo);
            most = max(most, vec2<f32>(luminance(l.light), luminance(l.haze)));
        }
        keep = select(vec2<f32>(1.0), min(most / max(lum, vec2<f32>(1e-9)), vec2<f32>(1.0)), err > STRAY * lum);
    }
    err = min(err * keep, vec2<f32>(BRIGHTEST));
    textureStore(dst, at, vec4<f32>(own.light * keep.x, err.x));
    textureStore(haze_dst, at, vec4<f32>(own.haze * keep.y, err.y));
}

@compute @workgroup_size(8, 8, 1)
fn smooth_out(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let at = vec2<i32>(gid.xy);
    let hi = vec2<i32>(dims) - 1;
    let c = textureLoad(src, at, 0);
    let ch = textureLoad(haze_src, at, 0);
    let p = guide(at_index(at, dims));

    // The error itself is noisy, so it is read off a small patch.
    var err = vec2<f32>(0.0);
    var err_w = 0.0;
    for (var y = -1; y <= 1; y++) {
        for (var x = -1; x <= 1; x++) {
            let k = 1.0 / f32((1 + abs(x)) * (1 + abs(y)));
            let to = clamp(at + vec2<i32>(x, y), vec2<i32>(0), hi);
            let e = vec2<f32>(textureLoad(src, to, 0).a, textureLoad(haze_src, to, 0).a);
            err += k * e * e;
            err_w += k;
        }
    }
    let tolerance = vec2<f32>(SIGMA, SIGMA_HAZE) * sqrt(err / err_w) + 1e-6;

    let n = p.normal / max(length(p.normal), 1e-3);
    let pp = ray(at, dims) / max(p.near, 1e-6);
    let slack = 0.03 + 2.0 * knobs.tan_half_fov / (f32(dims.y) * max(p.near, 1e-6));
    let lum = vec2<f32>(luminance(c.rgb), luminance(ch.rgb));

    let middle = tap(0, 0);
    var sum = c.rgb * middle;
    var haze = ch.rgb * middle;
    var weight = vec2<f32>(middle);
    var spread = vec2<f32>(c.a * c.a, ch.a * ch.a) * middle * middle;
    for (var y = -2; y <= 2; y++) {
        for (var x = -2; x <= 2; x++) {
            if (x == 0 && y == 0) { continue; }
            let to = at + vec2<i32>(x, y) * i32(pc.step);
            if (any(to < vec2<i32>(0)) || any(to > hi)) { continue; }
            let q = textureLoad(src, to, 0);
            let qh = textureLoad(haze_src, to, 0);
            let g = guide(at_index(to, dims));
            var w = tap(x, y) * exp(-abs(vec2<f32>(luminance(q.rgb), luminance(qh.rgb)) - lum) / tolerance);
            // The sky has no surface to share light across.
            w.x *= select(0.0, same_surface(p, pp, n, slack, g, ray(to, dims) / max(g.near, 1e-6)), p.near > 0.0);
            // There is more haze the farther one looks through it.
            w.y *= exp(-HAZE_DEPTH * abs(g.near - p.near) / max(max(g.near, p.near), 1e-6));
            sum += q.rgb * w.x;
            haze += qh.rgb * w.y;
            weight += w;
            spread += vec2<f32>(q.a * q.a, qh.a * qh.a) * w * w;
        }
    }
    let left = sqrt(spread) / weight;
    textureStore(dst, at, vec4<f32>(sum / weight.x, left.x));
    textureStore(haze_dst, at, vec4<f32>(haze / weight.y, left.y));
}

/// Give the light its surface back, and put the haze in front.
@compute @workgroup_size(8, 8, 1)
fn finish(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let at = vec2<i32>(gid.xy);
    let i = at_index(at, dims);
    let g = guide(i);
    // The sky was not smoothed, and the sun in it is out of a half float's range.
    var light = max(accum[i].rgb - haze_accum[i].rgb, vec3<f32>(0.0)) / max(accum[i].a, 1.0);
    if (g.near > 0.0) { light = textureLoad(src, at, 0).rgb * g.albedo; }
    let raw = accum[i].rgb / max(accum[i].a, 1.0);
    let n2 = accum[i].a * accum[i].a;
    let done = n2 / (n2 + HANDOVER * HANDOVER);
    textureStore(dst, at, vec4<f32>(mix(light + textureLoad(haze_src, at, 0).rgb, raw, done), 1.0));
}

/// The image as it was accumulated.
@compute @workgroup_size(8, 8, 1)
fn restore(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }
    let a = accum[at_index(vec2<i32>(gid.xy), dims)];
    textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(a.rgb / max(a.a, 1.0), 1.0));
}
