// Thresholdless bloom: a 13-tap downsample chain and a 3x3 tent upsample back up
// it, in linear HDR before the tonemap.
//
// Thresholdless because a threshold is a lie about what a lens does -- every
// pixel scatters, bright ones just scatter more -- and because a threshold makes
// the effect pop on and off as exposure moves, which is unusable on a tool whose
// whole point is moving exposure.
//
// Two chains rather than one with in-place accumulation: reading and writing the
// same mip in one dispatch is a resource conflict, and ping-ponging costs a few
// MiB at half resolution.

#import mcrender::common::{Post, luminance}

@group(0) @binding(0) var src_lo: texture_2d<f32>;
@group(0) @binding(1) var dst: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> post: Post;
/// Same size as `dst`: the downsample result this level is being blended back
/// into. Unused by the downsample entry points.
@group(0) @binding(4) var src_hi: texture_2d<f32>;

fn tap(uv: vec2<f32>, texel: vec2<f32>, o: vec2<f32>) -> vec3<f32> {
    return textureSampleLevel(src_lo, samp, uv + o * texel, 0.0).rgb;
}

/// Karis average: weight each 2x2 group by 1/(1+luma) before summing.
///
/// A single very bright pixel -- the sun disc, a torch -- otherwise survives the
/// whole chain as a flickering box, because a plain box filter carries its energy
/// down intact. This is only worth doing on the first level, where the input
/// still has full-resolution fireflies in it.
fn karis(c: vec3<f32>) -> f32 {
    return 1.0 / (1.0 + luminance(c));
}

fn downsample(uv: vec2<f32>, texel: vec2<f32>, use_karis: bool) -> vec3<f32> {
    let a = tap(uv, texel, vec2<f32>(-2.0, -2.0));
    let b = tap(uv, texel, vec2<f32>(0.0, -2.0));
    let c = tap(uv, texel, vec2<f32>(2.0, -2.0));
    let d = tap(uv, texel, vec2<f32>(-2.0, 0.0));
    let e = tap(uv, texel, vec2<f32>(0.0, 0.0));
    let f = tap(uv, texel, vec2<f32>(2.0, 0.0));
    let g = tap(uv, texel, vec2<f32>(-2.0, 2.0));
    let h = tap(uv, texel, vec2<f32>(0.0, 2.0));
    let i = tap(uv, texel, vec2<f32>(2.0, 2.0));
    let j = tap(uv, texel, vec2<f32>(-1.0, -1.0));
    let k = tap(uv, texel, vec2<f32>(1.0, -1.0));
    let l = tap(uv, texel, vec2<f32>(-1.0, 1.0));
    let m = tap(uv, texel, vec2<f32>(1.0, 1.0));

    if (!use_karis) {
        return e * 0.125
            + (a + c + g + i) * 0.03125
            + (b + d + f + h) * 0.0625
            + (j + k + l + m) * 0.125;
    }

    let g0 = (j + k + l + m) * 0.25;
    let g1 = (a + b + d + e) * 0.25;
    let g2 = (b + c + e + f) * 0.25;
    let g3 = (d + e + g + h) * 0.25;
    let g4 = (e + f + h + i) * 0.25;
    let w0 = karis(g0) * 0.5;
    let w1 = karis(g1) * 0.125;
    let w2 = karis(g2) * 0.125;
    let w3 = karis(g3) * 0.125;
    let w4 = karis(g4) * 0.125;
    let sum = w0 + w1 + w2 + w3 + w4;
    return (g0 * w0 + g1 * w1 + g2 * w2 + g3 * w3 + g4 * w4) / max(sum, 1e-5);
}

fn tent(uv: vec2<f32>, texel: vec2<f32>, radius: f32) -> vec3<f32> {
    let r = texel * radius;
    let a = tap(uv, r, vec2<f32>(-1.0, 1.0));
    let b = tap(uv, r, vec2<f32>(0.0, 1.0));
    let c = tap(uv, r, vec2<f32>(1.0, 1.0));
    let d = tap(uv, r, vec2<f32>(-1.0, 0.0));
    let e = tap(uv, r, vec2<f32>(0.0, 0.0));
    let f = tap(uv, r, vec2<f32>(1.0, 0.0));
    let g = tap(uv, r, vec2<f32>(-1.0, -1.0));
    let h = tap(uv, r, vec2<f32>(0.0, -1.0));
    let i = tap(uv, r, vec2<f32>(1.0, -1.0));
    return (e * 4.0 + (b + d + f + h) * 2.0 + (a + c + g + i)) * 0.0625;
}

fn dst_uv(gid: vec2<u32>, dims: vec2<u32>) -> vec2<f32> {
    return (vec2<f32>(gid) + 0.5) / vec2<f32>(dims);
}

@compute @workgroup_size(8, 8, 1)
fn down_first(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let texel = 1.0 / vec2<f32>(textureDimensions(src_lo));
    let c = downsample(dst_uv(gid.xy, dims), texel, true);
    textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(c, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn down(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let texel = 1.0 / vec2<f32>(textureDimensions(src_lo));
    let c = downsample(dst_uv(gid.xy, dims), texel, false);
    textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(c, 1.0));
}

@compute @workgroup_size(8, 8, 1)
fn up(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(dst);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let texel = 1.0 / vec2<f32>(textureDimensions(src_lo));
    let blurred = tent(dst_uv(gid.xy, dims), texel, max(post.bloom_radius, 0.0));
    let same = textureLoad(src_hi, vec2<i32>(gid.xy), 0).rgb;
    textureStore(dst, vec2<i32>(gid.xy), vec4<f32>(blurred + same, 1.0));
}
