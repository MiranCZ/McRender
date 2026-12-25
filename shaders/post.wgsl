// Exposure, bloom composite, vignette and AgX, in one compute pass.
//
// A compute pass rather than the blit fragment shader because `shoot` has to
// produce exactly what the window shows. Reading back this pass's output leaves
// the CPU with nothing to do but the sRGB transfer function, so there is one
// implementation of the tonemap rather than two that drift apart.

#import mcrender::common::Post
#import mcrender::tonemap::tonemap_agx

@group(0) @binding(0) var<uniform> post: Post;
@group(0) @binding(1) var hdr: texture_2d<f32>;
@group(0) @binding(2) var bloom: texture_2d<f32>;
@group(0) @binding(3) var samp: sampler;
@group(0) @binding(4) var out_tex: texture_storage_2d<rgba16float, write>;

/// Must match `bloom::MIPS`. The upsample chain adds one filtered copy per
/// level, so without this the bloom knob would mean something different every
/// time the chain length changed.
const BLOOM_LEVELS: f32 = 6.0;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) {
        return;
    }
    let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(dims);
    var color = textureLoad(hdr, vec2<i32>(gid.xy), 0).rgb;

    // Debug views 1-7 are display-referred structure, not light: exposing and
    // tonemapping them would make them harder to read, not easier. Mode 8 is
    // light -- indirect radiance -- and untreated it would display near-black,
    // so it takes the full pipeline like the shaded image does.
    if (post.debug_mode == 0u || post.debug_mode == 8u) {
        let glow = textureSampleLevel(bloom, samp, uv, 0.0).rgb / BLOOM_LEVELS;
        color = mix(color, glow, clamp(post.bloom_intensity, 0.0, 1.0));
        color *= exp2(post.exposure);

        // Before the tonemap: a vignette is light the lens failed to deliver, so
        // it has to be able to pull a highlight back down off the shoulder.
        let d = length((uv - 0.5) * vec2<f32>(1.0, 1.0)) * 1.41421356;
        color *= mix(1.0, smoothstep(1.15, 0.30, d), clamp(post.vignette, 0.0, 1.0));

        color = tonemap_agx(color, post);
    }

    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(color, 1.0));
}
