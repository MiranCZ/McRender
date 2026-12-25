@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
}

// Fullscreen triangle: no vertex buffer, and no diagonal seam the way two
// triangles would give.
//
// The y negation is load-bearing. Clip space points up, texture v points down,
// so mapping v straight onto y presents the image upside down -- and it does so
// only in the window, because `shoot` reads the texture back directly and never
// goes through here. That asymmetry is why it survived three milestones: every
// image anyone looked at outside the viewer was correct.
@vertex
fn vs(@builtin(vertex_index) i: u32) -> VsOut {
    var out: VsOut;
    let uv = vec2<f32>(f32((i << 1u) & 2u), f32(i & 2u));
    out.uv = uv;
    out.pos = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
    return out;
}

// A passthrough. Exposure, bloom and the tonemap all happened in post.wgsl, and
// the surface is sRGB, so the hardware applies the transfer function.
@fragment
fn fs(in: VsOut) -> @location(0) vec4<f32> {
    return vec4<f32>(textureSampleLevel(src, samp, in.uv, 0.0).rgb, 1.0);
}
