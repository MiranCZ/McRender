#define_import_path mcrender::tonemap

#import mcrender::common::{Post, luminance}

// AgX, in the minimal three-part form (Sobotka's transform, Wrensch's fit).
//
// Chosen over ACES on the palette: Minecraft is dominated by saturated greens and
// blues, which is exactly where the ACES RRT/ODT skews hue -- foliage goes yellow
// and deep water goes cyan as they clip. AgX desaturates towards white instead,
// which is what film does and what makes a blown-out sky read as bright rather
// than as a coloured flat.

/// Linear sRGB into the AgX working space. Rows sum to 1, so white is preserved.
const AGX_IN: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(0.842479062253094, 0.0423282422610123, 0.0423756549057051),
    vec3<f32>(0.0784335999999992, 0.878468636469772, 0.0784336),
    vec3<f32>(0.0792237451477643, 0.0791661274605434, 0.879142973793104),
);

const AGX_OUT: mat3x3<f32> = mat3x3<f32>(
    vec3<f32>(1.19687900512017, -0.0528968517574562, -0.0529716355144438),
    vec3<f32>(-0.0980208811401368, 1.15190312990417, -0.0980434501171241),
    vec3<f32>(-0.0990297440797205, -0.0989611768448433, 1.15107367264116),
);

/// The log2 range AgX maps onto 0..1: about 16.5 stops, from deep shadow to a
/// long shoulder well above diffuse white.
const AGX_MIN_EV: f32 = -12.47393;
const AGX_MAX_EV: f32 = 4.026069;

/// Sixth-order fit of AgX's default contrast curve.
fn agx_contrast(x: vec3<f32>) -> vec3<f32> {
    let x2 = x * x;
    let x4 = x2 * x2;
    return 15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x
        + 0.4298 * x2 + 0.1191 * x - 0.00232;
}

/// Scene-linear -> AgX log encoding -> contrast curve. Output is display-encoded.
fn agx(color: vec3<f32>) -> vec3<f32> {
    let v = AGX_IN * max(color, vec3<f32>(0.0));
    let l = clamp(log2(max(v, vec3<f32>(1e-10))), vec3<f32>(AGX_MIN_EV), vec3<f32>(AGX_MAX_EV));
    return agx_contrast((l - AGX_MIN_EV) / (AGX_MAX_EV - AGX_MIN_EV));
}

/// ASC-CDL grade inside the AgX encoding, which is where a grade behaves: slope
/// and offset here move exposure and lift without dragging hue the way the same
/// operation on linear light does.
fn agx_look(v: vec3<f32>, p: Post) -> vec3<f32> {
    let graded = pow(max(v * p.agx_slope + p.agx_offset, vec3<f32>(0.0)), vec3<f32>(p.agx_power));
    // Luminance measured *after* slope/offset/power, which is what the ASC CDL
    // specifies. Measuring it first -- as several ports do -- leaves the
    // saturation term pulling against a brightness the image no longer has, so
    // any non-unit slope drags hue with it.
    let luma = luminance(graded);
    return luma + p.agx_saturation * (graded - luma);
}

/// Back out of the AgX space to linear light.
///
/// The `pow(2.2)` is load-bearing and is the step that is easy to get wrong: the
/// contrast curve's output is *display-encoded*, so writing it straight to an
/// sRGB target would encode it twice and wash the whole image out. Everything
/// downstream here -- the swapchain and the PNG writer alike -- applies its own
/// transfer function, so this has to hand back linear.
fn agx_eotf(v: vec3<f32>) -> vec3<f32> {
    return pow(max(AGX_OUT * v, vec3<f32>(0.0)), vec3<f32>(2.2));
}

fn tonemap_agx(color: vec3<f32>, p: Post) -> vec3<f32> {
    return agx_eotf(agx_look(agx(color), p));
}
