// Reduce the per-pixel accumulation statistics to the numbers the convergence
// meter reads back.
//
// Two entry points rather than one because WGSL has no float atomic: `reduce`
// grid-strides the image into one partial per workgroup, `finish` collapses
// those partials into a single vec4. Both use the same shared-memory tree, so
// the pass costs one read of `accum` and `lum_m2` and nothing else.
//
// The error is measured *after* the tonemap, not on scene radiance. That is not
// a refinement, it is what makes the number mean anything: a Minecraft sun disc
// carries a radiance around 43000 against an image mean near 1, so a single
// pixel that stochastically catches one moves an unbounded average by more than
// the rest of the frame put together. Measured through AgX the same pixel is
// pinned to the top of the curve and contributes at most one code value, while
// a deep shadow pixel -- noisy in relative terms, invisible in practice -- is
// correctly counted as nearly converged.

#import mcrender::common::{Post, luminance}
#import mcrender::tonemap::tonemap_agx

/// Radiance sum in rgb, sample count in a. Written by trace.wgsl.
@group(0) @binding(0) var<storage, read> accum: array<vec4<f32>>;
/// Welford's M2 of each pixel's luminance, also written by trace.wgsl.
@group(0) @binding(1) var<storage, read> lum_m2: array<f32>;
/// One (sum of squared errors, noisy count, unused) per workgroup.
@group(0) @binding(2) var<storage, read_write> partials: array<vec4<f32>>;
/// The single reduced result: the sum, the noisy count, the pixel count, and
/// the sample count the whole thing was measured at.
@group(0) @binding(3) var<storage, read_write> stats: array<vec4<f32>>;
/// The same grade the post pass applies, so the error is measured in the units
/// the image is finally looked at in.
@group(0) @binding(4) var<uniform> post: Post;

/// Workgroups in the first stage, threads in both. Equal on purpose: `finish`
/// reduces one partial per thread, so a third stage is never needed.
const GROUPS: u32 = 256u;
const THREADS: u32 = 256u;

/// One step of an 8-bit code value. A pixel whose displayed value would still
/// move by less than this has nothing left to gain from another sample.
const CODE_STEP: f32 = 0.00392157;

var<workgroup> scratch: array<vec2<f32>, THREADS>;

fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let v = clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    return select(
        1.055 * pow(v, vec3<f32>(1.0 / 2.4)) - 0.055,
        12.92 * v,
        v <= vec3<f32>(0.0031308),
    );
}

/// What the pixel actually looks like on screen.
///
/// Bloom and the vignette are deliberately left out: one is a spatial filter
/// with no per-pixel form here, the other a smooth multiplier, and neither
/// changes what a sample is still worth. Debug views skip the grade for the
/// same reason post.wgsl does -- they are structure, not light.
fn display(c: vec3<f32>) -> vec3<f32> {
    if (post.debug_mode != 0u && post.debug_mode != 8u) {
        return clamp(c, vec3<f32>(0.0), vec3<f32>(1.0));
    }
    return linear_to_srgb(tonemap_agx(c * exp2(post.exposure), post));
}

/// Sum `scratch` into slot 0. Every barrier is reached by the whole workgroup:
/// `step` is the same in every thread, so the loop itself is uniform, and the
/// only divergent part is the add.
fn tree_reduce(li: u32) {
    var step = THREADS / 2u;
    loop {
        workgroupBarrier();
        if (li < step) {
            scratch[li] += scratch[li + step];
        }
        if (step == 1u) {
            break;
        }
        step = step >> 1u;
    }
    workgroupBarrier();
}

@compute @workgroup_size(THREADS)
fn reduce(
    @builtin(global_invocation_id) gid: vec3<u32>,
    @builtin(local_invocation_index) li: u32,
    @builtin(workgroup_id) wg: vec3<u32>,
) {
    let pixels = arrayLength(&lum_m2);
    let stride = GROUPS * THREADS;
    var acc = vec2<f32>(0.0);

    var i = gid.x;
    loop {
        if (i >= pixels) {
            break;
        }
        let a = accum[i];
        let n = a.a;
        // A lone sample has no spread to measure yet, and its error is not zero
        // -- it is unknown, which is what the sample floor in the meter is for.
        var err = 0.0;
        if (n > 1.5) {
            let mean = a.rgb / n;
            // M2/(n-1) is the spread of one sample; dividing again by n turns
            // that into the spread of their mean, which is the error that
            // actually remains in the image.
            let sem = sqrt(max(lum_m2[i], 0.0) / ((n - 1.0) * n));
            // Push the mean up by its own error along the luminance direction
            // and see how far the displayed pixel moves. Doing it through the
            // curve rather than multiplying by a derivative is what keeps a
            // firefly bounded: it saturates instead of exploding.
            let rel = sem / max(luminance(mean), 1e-9);
            err = luminance(abs(display(mean * (1.0 + rel)) - display(mean)));
        }
        acc.x += err * err;
        acc.y += select(0.0, 1.0, err > CODE_STEP);
        i += stride;
    }

    scratch[li] = acc;
    tree_reduce(li);
    if (li == 0u) {
        partials[wg.x] = vec4<f32>(scratch[0], 0.0, 0.0);
    }
}

@compute @workgroup_size(THREADS)
fn finish(@builtin(local_invocation_index) li: u32) {
    scratch[li] = partials[li].xy;
    tree_reduce(li);
    if (li == 0u) {
        // Pixel and sample counts travel with the sums rather than being read
        // off the CPU's own state: the readback lands one or two frames late,
        // and pairing a stale error with a fresh count would make the meter
        // call a render finished early.
        stats[0] = vec4<f32>(scratch[0], f32(arrayLength(&lum_m2)), accum[0].a);
    }
}
