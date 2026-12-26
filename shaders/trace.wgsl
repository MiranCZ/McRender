#import mcrender::common::{DRY, Knobs, Frame, pcg, rand, r2, sobol2, PI, henyey_greenstein, luminance, value_noise}
#import mcrender::sky::{sky_dome, sun_disc, sun_disc_soft, sample_sun, onb, fog_optical_depth,
    fog_inscatter, fog_ambient, fog_sample_distance}

struct Volume {
    // World-space coordinate of voxel (0,0,0), then extents at each level.
    min: vec3<i32>,
    _pad0: i32,
    dims: vec3<u32>,
    _pad1: u32,
    brick_dims: vec3<u32>,
    _pad2: u32,
    biome_dims: vec2<u32>,
    /// Where the shape table starts in `pool`.
    shapes: u32,
}

/// Set on a stored voxel whose low bits index the shape table: two words an
/// entry, the material and its corner heights. Matches `mcbake::fluid::SHAPED`.
const SHAPED: u32 = 0x8000u;
/// Heights of a cell with fluid up to its top.
const FULL: u32 = 0xffffffffu;

/// Set on a brick entry with nothing in it; the low bits are then how many
/// bricks away the nearest one with something is. Matches `mcbake::brick::EMPTY`.
const EMPTY: u32 = 0x80000000u;

@group(0) @binding(0) var<uniform> knobs: Knobs;
@group(0) @binding(1) var out_tex: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> vol: Volume;
// Six packed words per material, then the models; see material.rs for the layout.
@group(0) @binding(3) var<storage, read> materials: array<u32>;
// Per brick: word offset into `pool`, or EMPTY and a distance.
@group(0) @binding(4) var<storage, read> brick_index: array<u32>;
// 16 words of shell mask, then shell materials as two u16 per word.
@group(0) @binding(5) var<storage, read> pool: array<u32>;
@group(0) @binding(6) var atlas: texture_2d_array<f32>;
// Four layers of per-cell biome colour: grass, foliage, dry foliage, water.
@group(0) @binding(7) var tint_map: texture_2d_array<f32>;
@group(0) @binding(8) var samp: sampler;
/// Radiance sum in rgb, sample count in a. A storage buffer rather than a
/// read-write storage texture: rgba32float read-write needs an adapter-specific
/// feature, and a sum over thousands of samples wants the f32 mantissa anyway.
@group(0) @binding(9) var<storage, read_write> accum: array<vec4<f32>>;
/// Quarter-resolution cloud slab: in-scattered radiance in rgb, transmittance
/// through the slab in a.
@group(0) @binding(10) var cloud_tex: texture_2d<f32>;
/// The horizon ring: a self-describing heightfield of the world outside the
/// voxel window. Header, then `height, colour` leaf pairs, then a maximum-height
/// mip chain. Self-describing rather than paired with a uniform because `Volume`
/// is hand-padded and a mismatched field there fails silently; a header read out
/// of the buffer itself cannot disagree with the buffer.
@group(0) @binding(11) var<storage, read> horizon: array<u32>;
/// Welford's M2 for each pixel's luminance, the second moment `accum` has no
/// room for. Maintained every frame in every mode: gating it on the render mode
/// would leave M2 covering fewer samples than `accum` does, and the meter would
/// then divide by the larger count and report an image as converged when it is
/// not. One f32 per pixel is cheap enough not to need the risk.
@group(0) @binding(12) var<storage, read_write> lum_m2: array<f32>;
/// The light list: every emissive shell voxel, baked to a world position and an
/// RGB power, with the clusters it falls into and a grid of what is near where.
/// A header first: the count, then where each of the other parts starts. See
/// `emitter_words` in renderer.rs.
@group(0) @binding(13) var<storage, read> emitters: array<u32>;
/// Which of them can be seen from each brick: a word per brick saying where its
/// list starts, 0 for none, then the lists. See lights.rs.
@group(0) @binding(14) var<storage, read> light_lists: array<u32>;

/// What the camera ray met, averaged over the first samples, for the denoiser to
/// tell one surface from the next by. See `pack_guide`.
@group(0) @binding(15) var<storage, read_write> guides: array<vec4<u32>>;
/// The part of `accum` that is haze in front of the surface, which the denoiser
/// treats apart, and in a what `lum_m2` is for the whole.
@group(0) @binding(16) var<storage, read_write> haze_accum: array<vec4<f32>>;

/// The only per-frame state. Kept out of `Knobs` so the reset test stays one
/// equality comparison against the previous frame's knobs.
var<immediate> frame: Frame;
/// Which sequences this pixel draws from, and how far along them it is.
var<private> smp_pixel: u32;
var<private> smp_index: u32;

/// What each sequence decides. One number per decision along the path, so that
/// each is spread evenly over the frames instead of merely at random.
const DIM_LENS: u32 = 1u;
const DIM_FOG_GLOW: u32 = 2u;
const DIM_FOG_SKY_T: u32 = 3u;
const DIM_FOG_LIGHT: u32 = 5u;
const DIM_FOG_SKY: u32 = 4u;
/// One per volumetric sample.
const DIM_FOG_SUN_T: u32 = 16u;
const DIM_FOG_SUN: u32 = 32u;
/// Four per vertex, `depth * 4` apart: the sun, the bounce, the water coin, the
/// block light.
const DIM_PATH: u32 = 64u;
/// One per translucent surface passed.
const DIM_PANE: u32 = 96u;
/// One per vertex: which way the unresolved ripples of a water surface tilt.
const DIM_RIPPLE: u32 = 112u;

/// This frame's point of sequence `dim`. Only for decisions made at most once a
/// frame; anything drawn in a loop takes `rand` instead.
fn draw2(dim: u32) -> vec2<f32> {
    return sobol2(smp_index, pcg(smp_pixel ^ (dim * 0x9e3779b9u)));
}

// Must match atlas.rs.
const CELL: f32 = 64.0;
const CELLS_PER_ROW: f32 = 64.0;
const CELLS_PER_PAGE: u32 = 4096u;
const MAX_LOD: f32 = 6.0;
/// Source art is 16 texels per block; the atlas cell is that at 4x, so the mip
/// matching the original resolution is level 2.
const TEXELS_PER_BLOCK: f32 = 16.0;
const SOURCE_MIP: f32 = 2.0;

/// The model table is one buffer holding four sections. Materials are fixed
/// stride at the front; elements, faces and rotations follow, because model
/// complexity is far too uneven for a fixed stride -- half the set is one box
/// and `chiseled_bookshelf` is twenty-two. Every reference in it is an absolute
/// word offset, so following one costs a load rather than two.
const MAT_WORDS: u32 = 6u;
const ELEM_WORDS: u32 = 5u;
const FACE_WORDS: u32 = 2u;

/// Word offset 0 is the first material record, so it can stand for "this
/// element is not turned" without costing a bit.
const NO_ROT: u32 = 0u;
/// An element that is not flat in any axis. Three axes, so 3 is free.
const SOLID: u32 = 3u;

/// Surfaces one ray may pass through inside a single block before it gives up.
///
/// A ray only takes another pass when the alpha test rejected the one before,
/// so this costs nothing on solid art. It has to be more than one because a
/// model is a list: an iron bar's post is in front of its arm, and a ray through
/// a clear texel of the post must still find the arm.
const MAX_MODEL_HITS: u32 = 8u;

const TINT_NONE: u32 = 0u;
const TINT_GRASS: u32 = 1u;
const TINT_FOLIAGE: u32 = 2u;
const TINT_WATER: u32 = 3u;
const TINT_DRY: u32 = 4u;
const TINT_CONST: u32 = 5u;

const ALPHA_TRANSLUCENT: u32 = 2u;

const FLAG_WATER: u32 = 1u;
const FLAG_EMISSIVE: u32 = 2u;
const FLAG_CUTOUT: u32 = 4u;
const FLAG_THIN: u32 = 8u;
const FLAG_FULL_CUBE: u32 = 16u;
/// Water fills what the model leaves of the cell; word 5 names its material.
const FLAG_WATERLOGGED: u32 = 64u;
/// Part of a model that reaches into other cells, each of which has its own part.
const FLAG_SPILLS: u32 = 128u;

/// Alpha at or above which a translucent texel shades as opaque matter. The
/// frame lines of the glass art are drawn at 1.0 while every genuinely
/// filtering texel in the vanilla set sits at or below ~0.8, so the two
/// populations separate cleanly.
const OPAQUE_ALPHA: f32 = 0.95;
/// Fresnel reflectance of glass at normal incidence (n ~ 1.5).
const F0_GLASS: f32 = 0.04;
/// Translucent surfaces one path may pass through before it is absorbed.
/// Past this many panes the transmittance product is invisible anyway.
const MAX_FILTER_EVENTS: u32 = 8u;
/// Shadow transmittance below which a filtered ray counts as blocked, so a ray
/// cannot cross a hundred panes doing work for light nobody can see.
const MIN_SHADOW_T: f32 = 0.02;

/// What kind of segment the path's current trace result ended.
const SEG_DIFFUSE: u32 = 0u;
/// A mirror segment: it holds its texture mip rather than blurring it, because
/// a reflected image is structure and not bounce blur.
const SEG_SPECULAR: u32 = 1u;
/// A segment inside the water body: its length is absorbed, its miss is deep
/// water, and the vertex it reaches shades as an underwater floor.
const SEG_WATER: u32 = 2u;

/// What chose the direction the ray is travelling in, which is what decides
/// whether a miss owes the solar disc.
///
/// This is a different question from `SEG_*`, which says what kind of surface
/// the ray last left, and the two come apart at exactly the case that was
/// wrong: a pane the ray passes straight through changes the surface behind it
/// without changing the direction it is going. A bounce ray crossing a window
/// therefore used to collect the disc a second time, on top of the sun the
/// shadow ray at its diffuse vertex had already carried through that same pane.
const LOBE_SAMPLED: u32 = 0u;
/// A deterministic mirror -- a flat pane, or the camera ray itself. Every
/// sample of the pixel reflects the same way, so the sun in it is a stable
/// image with no variance to spend, and it gets the real half-degree disc.
const LOBE_SHARP: u32 = 1u;
/// A delta lobe whose orientation is not stable across the samples of one
/// pixel: a wave normal, or any mirror reached after a cosine bounce. Delta in
/// form, stochastic in fact, and the one place a firefly can be born.
const LOBE_ROUGH: u32 = 2u;

const FAR: f32 = 1e30;

/// A hit must be strictly ahead of the ray origin by this much.
///
/// Shape intersection times are measured from the origin, not from the cell the
/// DDA is in, so a non-positive entry time means the ray started inside the very
/// surface it is testing. That is the signature of a shadow ray self-hit, and
/// rejecting it removes the whole class rather than tuning an offset against it.
const SURFACE_EPS: f32 = 1e-4;

/// How near the face of its cell a model's own face counts as flush with it.
const FLUSH_EPS: f32 = 1e-3;

// ---------------------------------------------------------------------------
// Material access
// ---------------------------------------------------------------------------

fn mat_word(id: u32, w: u32) -> u32 {
    return materials[id * MAT_WORDS + w];
}

fn mat_flags(id: u32) -> u32 {
    return mat_word(id, 0u) & 0xffu;
}

fn mat_alpha_mode(id: u32) -> u32 {
    return (mat_word(id, 0u) >> 8u) & 3u;
}

fn mat_tint_source(id: u32) -> u32 {
    return (mat_word(id, 0u) >> 10u) & 7u;
}

/// Non-zero where vanilla picks between rotations of the model per position.
fn mat_rand_turns(id: u32) -> u32 {
    return (mat_word(id, 0u) >> 13u) & 7u;
}

fn mat_elem_count(id: u32) -> u32 {
    return mat_word(id, 0u) >> 16u;
}

fn mat_elem_base(id: u32) -> u32 {
    return mat_word(id, 3u);
}

/// Word offset of the first element's block of six faces. Only the full-cube
/// path uses it, and using it there is what keeps a plain block of stone at the
/// same number of loads it cost before models had elements.
fn mat_face_base(id: u32) -> u32 {
    return mat_word(id, 4u);
}

/// Decoded here because it comes in a buffer. The biome colours it stands in for
/// come through an sRGB texture, and the two have to mean the same thing.
fn mat_const_tint(id: u32) -> vec3<f32> {
    let w = mat_word(id, 2u);
    let c = vec3<f32>(f32((w >> 16u) & 0xffu), f32((w >> 8u) & 0xffu), f32(w & 0xffu)) / 255.0;
    return select(pow((c + 0.055) / 1.055, vec3<f32>(2.4)), c / 12.92, c <= vec3<f32>(0.04045));
}

fn mat_pbr(id: u32) -> vec4<f32> {
    let w = mat_word(id, 1u);
    return vec4<f32>(
        f32(w & 0xffu),
        f32((w >> 8u) & 0xffu),
        f32((w >> 16u) & 0xffu),
        f32((w >> 24u) & 0xffu),
    ) / 255.0;
}

struct Face {
    /// Atlas slots. Zero means the sprite did not resolve, not that the face is
    /// absent -- absence is the element's mask, and is decided before this is
    /// ever read.
    base: u32,
    overlay: u32,
    /// The light the face gives off, where only part of the art glows. Zero for
    /// one that glows all over, if its material does at all.
    glow: u32,
    /// The sprite rect, `[u0, v0, u1, v1]` in 0..1. Runs backwards as often as
    /// forwards; a rail's `down` is authored `[0, 16, 16, 0]`.
    rect: vec4<f32>,
    uv_rot: u32,
    tinted: bool,
    overlay_tinted: bool,
}

fn face_at(off: u32) -> Face {
    let a = materials[off];
    let b = materials[off + 1u];
    var f: Face;
    f.base = a & 0xffffu;
    let glows = ((b >> 28u) & 1u) != 0u;
    f.overlay = select(a >> 16u, 0u, glows);
    f.glow = select(0u, a >> 16u, glows);
    f.rect = vec4<f32>(
        f32(b & 0x3fu),
        f32((b >> 6u) & 0x3fu),
        f32((b >> 12u) & 0x3fu),
        f32((b >> 18u) & 0x3fu),
    ) / 32.0;
    f.uv_rot = (b >> 24u) & 3u;
    f.tinted = ((b >> 26u) & 1u) != 0u;
    f.overlay_tinted = ((b >> 27u) & 1u) != 0u;
    return f;
}

struct Elem {
    lo: vec3<f32>,
    hi: vec3<f32>,
    face_base: u32,
    /// Which directions the model declares. A clear bit is a direction nothing
    /// is drawn on and a ray passes straight through.
    mask: u32,
    /// The axis the element has no thickness in, or [`SOLID`].
    flat: u32,
    rot: u32,
}

/// Coordinates are 1/256 of a model unit biased by -64, so one multiply-add
/// takes them to the block-local 0..1 the traversal works in.
fn elem_pos(w: u32, hi: bool) -> f32 {
    return f32(select(w & 0xffffu, w >> 16u, hi)) * (1.0 / 4096.0) - 4.0;
}

fn elem_at(off: u32) -> Elem {
    let w0 = materials[off];
    let w1 = materials[off + 1u];
    let w2 = materials[off + 2u];
    let w4 = materials[off + 4u];
    var e: Elem;
    e.lo = vec3<f32>(elem_pos(w0, false), elem_pos(w0, true), elem_pos(w1, false));
    e.hi = vec3<f32>(elem_pos(w1, true), elem_pos(w2, false), elem_pos(w2, true));
    e.face_base = materials[off + 3u];
    e.mask = w4 & 0x3fu;
    e.flat = (w4 >> 6u) & 3u;
    e.rot = w4 >> 8u;
    return e;
}

/// The world-to-element map of a turned element. Rows as stored, so `m * v`
/// takes a point in and `v * m` -- the transpose -- carries a normal back out.
/// That the same matrix does both is a property of the rescale being diagonal.
fn rot_matrix(off: u32) -> mat3x3<f32> {
    return mat3x3<f32>(
        vec3<f32>(
            bitcast<f32>(materials[off]),
            bitcast<f32>(materials[off + 3u]),
            bitcast<f32>(materials[off + 6u]),
        ),
        vec3<f32>(
            bitcast<f32>(materials[off + 1u]),
            bitcast<f32>(materials[off + 4u]),
            bitcast<f32>(materials[off + 7u]),
        ),
        vec3<f32>(
            bitcast<f32>(materials[off + 2u]),
            bitcast<f32>(materials[off + 5u]),
            bitcast<f32>(materials[off + 8u]),
        ),
    );
}

fn rot_origin(off: u32) -> vec3<f32> {
    return vec3<f32>(
        bitcast<f32>(materials[off + 9u]),
        bitcast<f32>(materials[off + 10u]),
        bitcast<f32>(materials[off + 11u]),
    );
}

// ---------------------------------------------------------------------------
// Texturing
// ---------------------------------------------------------------------------

/// Sample one atlas cell.
///
/// `uv` is clamped half a texel inside the cell *at the mip actually sampled*,
/// which is what stops a bilinear tap from reaching into a neighbouring sprite.
/// The uniform power-of-two cell grid keeps the mip chain itself bleed-free, so
/// this only has to guard the filter taps.
fn sample_slot(slot: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    let layer = i32(slot / CELLS_PER_PAGE);
    let local = slot % CELLS_PER_PAGE;
    let cell = vec2<f32>(f32(local % 64u), f32(local / 64u));

    let texels = max(1.0, CELL / exp2(ceil(max(lod, 0.0))));
    let pad = 0.5 / texels;
    let f = clamp(fract(uv), vec2<f32>(pad), vec2<f32>(1.0 - pad));
    // The atlas holds nothing above one, so this changes nothing it can return.
    // But on NVIDIA (620.85, RTX 4060), once in some hundred million reads and
    // only in a frame that follows a bloom pass, what comes back is thousands: a
    // path that carries it leaves a glowing dot no number of samples averages
    // out. Every coordinate was in range when it did.
    return min(textureSampleLevel(atlas, samp, (cell + f) / CELLS_PER_ROW, layer, lod), vec4<f32>(1.0));
}

fn rotate_uv(uv: vec2<f32>, quarters: u32) -> vec2<f32> {
    switch quarters {
        case 1u: { return vec2<f32>(uv.y, 1.0 - uv.x); }
        case 2u: { return vec2<f32>(1.0 - uv.x, 1.0 - uv.y); }
        case 3u: { return vec2<f32>(1.0 - uv.y, uv.x); }
        default: { return uv; }
    }
}

/// Where on its own face the hit landed, 0..1, oriented the way `default_uv`
/// in model.rs runs its corners so that the two compose into vanilla's mapping.
///
/// `f` is the fraction across the *box* that was hit, not the cell: the rect a
/// face samples belongs to the element the face came from, and a lantern's body
/// occupies a sixth of its cell.
fn face_st(f: vec3<f32>, dir: u32) -> vec2<f32> {
    switch dir {
        case 0u: { return vec2<f32>(f.x, 1.0 - f.z); }
        case 1u: { return vec2<f32>(f.x, f.z); }
        case 2u: { return vec2<f32>(1.0 - f.x, 1.0 - f.y); }
        case 3u: { return vec2<f32>(f.x, 1.0 - f.y); }
        case 4u: { return vec2<f32>(f.z, 1.0 - f.y); }
        default: { return vec2<f32>(1.0 - f.z, 1.0 - f.y); }
    }
}

/// Texture coordinates for a hit, through the model's own rect for that face.
///
/// Deriving them from the hit position alone is only right while a face samples
/// its whole sprite. Half the set says otherwise -- a door, a button, a sign, a
/// lantern and a candle each pack several parts into one sheet -- and a box that
/// samples by position lands on whichever part happens to sit at those texels.
///
/// The turn is applied to `st`, before the rect rather than after it: the model
/// rotates which corner of the face reads which corner of the rect, so rotating
/// the finished coordinate would spin it about the whole cell and walk out of a
/// sub-rect entirely.
fn face_uv(f: Face, st: vec2<f32>, extra_rot: u32) -> vec2<f32> {
    return mix(f.rect.xy, f.rect.zw, rotate_uv(st, (f.uv_rot + extra_rot) & 3u));
}

/// Fraction across a box, for a point already in block-local coordinates.
fn box_frac(p: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> vec3<f32> {
    return clamp((p - lo) / max(hi - lo, vec3<f32>(1e-4)), vec3<f32>(0.0), vec3<f32>(1.0));
}

/// Direction index from a face normal, matching model.rs.
fn dir_of(n: vec3<f32>) -> u32 {
    if (n.y < -0.5) { return 0u; }
    if (n.y > 0.5) { return 1u; }
    if (n.z < -0.5) { return 2u; }
    if (n.z > 0.5) { return 3u; }
    if (n.x < -0.5) { return 4u; }
    return 5u;
}

/// [`DIRS`] index of an axis-aligned face, given the axis and which way its
/// outward normal points.
fn axis_dir(axis: u32, positive: bool) -> u32 {
    switch axis {
        case 0u: { return select(4u, 5u, positive); }
        case 1u: { return select(0u, 1u, positive); }
        default: { return select(2u, 3u, positive); }
    }
}

fn dir_normal(dir: u32) -> vec3<f32> {
    switch dir {
        case 0u: { return vec3<f32>(0.0, -1.0, 0.0); }
        case 1u: { return vec3<f32>(0.0, 1.0, 0.0); }
        case 2u: { return vec3<f32>(0.0, 0.0, -1.0); }
        case 3u: { return vec3<f32>(0.0, 0.0, 1.0); }
        case 4u: { return vec3<f32>(-1.0, 0.0, 0.0); }
        default: { return vec3<f32>(1.0, 0.0, 0.0); }
    }
}

/// The quarter turn a randomly-rotated block gives one of its faces.
///
/// Vanilla picks a rotation per position for stone, dirt, sand and their like,
/// which is what stops a floor of them reading as one tile repeated. Every such
/// list turns about Y only and every one of those blocks wears the same sprite
/// on all four sides, so the choice is visible on the top and bottom faces and
/// nowhere else -- and `down`'s `t` runs against `up`'s, so it turns the other
/// way.
fn rand_turn(id: u32, cell: vec3<i32>, dir: u32) -> u32 {
    if (mat_rand_turns(id) == 0u || dir > 1u) { return 0u; }
    var h = u32(cell.x) * 0x27d4eb2du ^ u32(cell.y) * 0x165667b1u ^ u32(cell.z) * 0x9e3779b1u;
    h ^= h >> 15u;
    h *= 0x2c1b3c6du;
    h ^= h >> 12u;
    let k = h & 3u;
    return select((3u * k) & 3u, k, dir == 1u);
}

fn biome_tint(source: u32, id: u32, world: vec3<f32>) -> vec3<f32> {
    if (source == TINT_NONE) { return vec3<f32>(1.0); }
    if (source == TINT_CONST) { return mat_const_tint(id); }
    var layer = 0;
    if (source == TINT_FOLIAGE) { layer = 1; }
    else if (source == TINT_DRY) { layer = 2; }
    else if (source == TINT_WATER) { layer = 3; }

    let span = vec2<f32>(vol.biome_dims) * 4.0;
    let uv = (world.xz - vec2<f32>(vol.min.xz)) / span;
    let c = textureSampleLevel(tint_map, samp, uv, layer, 0.0).rgb;
    let grey = vec3<f32>(dot(c, vec3<f32>(0.2126, 0.7152, 0.0722)));
    return mix(vec3<f32>(1.0), mix(grey, c, knobs.tint_saturation), knobs.tint_strength);
}

// ---------------------------------------------------------------------------
// Shape intersection
// ---------------------------------------------------------------------------

struct Slab {
    hit: bool,
    /// Clamped to zero, for marching from inside the box.
    t: f32,
    /// Raw entry time. Negative means the ray started inside, which is how a
    /// self-intersection is told apart from a real hit.
    t_enter: f32,
    t_exit: f32,
    normal: vec3<f32>,
}

/// Ray against an axis-aligned box, returning the entry face normal.
fn slab(ro: vec3<f32>, rinv: vec3<f32>, lo: vec3<f32>, hi: vec3<f32>) -> Slab {
    let t1 = (lo - ro) * rinv;
    let t2 = (hi - ro) * rinv;
    let lo_t = min(t1, t2);
    let hi_t = max(t1, t2);
    let tmin = max(max(lo_t.x, lo_t.y), lo_t.z);
    let tmax = min(min(hi_t.x, hi_t.y), hi_t.z);

    var out: Slab;
    out.hit = tmax >= max(tmin, 0.0);
    out.t = max(tmin, 0.0);
    out.t_enter = tmin;
    out.t_exit = tmax;
    // The axis whose entry time is latest is the face actually crossed.
    var n = vec3<f32>(0.0);
    if (lo_t.x >= lo_t.y && lo_t.x >= lo_t.z) {
        n.x = select(1.0, -1.0, rinv.x > 0.0);
    } else if (lo_t.y >= lo_t.z) {
        n.y = select(1.0, -1.0, rinv.y > 0.0);
    } else {
        n.z = select(1.0, -1.0, rinv.z > 0.0);
    }
    out.normal = n;
    return out;
}

struct Probe {
    hit: bool,
    t: f32,
    normal: vec3<f32>,
    uv: vec2<f32>,
    dir: u32,
    /// Index into the face table -- what the sprite lookup and the tint flags
    /// are read from, in place of six per-material words.
    face: u32,
}

/// One element of a model against the ray, in block-local coordinates.
///
/// Two rules do most of the work here, and between them they are why a cactus
/// has a waist and a rail is invisible edge-on:
///
/// - the face crossed on entry is the only candidate, so a back face is never
///   drawn, exactly as vanilla's culling has it;
/// - a direction the model does not declare is not a surface at all, and the
///   ray carries on through the element to whatever is behind.
fn elem_hit(e: Elem, ro: vec3<f32>, rd: vec3<f32>, t_min: f32, out_t: ptr<function, f32>,
            out_dir: ptr<function, u32>, out_st: ptr<function, vec2<f32>>,
            out_n: ptr<function, vec3<f32>>) -> bool {
    var o = ro;
    var d = rd;
    var m = mat3x3<f32>();
    let turned = e.rot != NO_ROT;
    if (turned) {
        m = rot_matrix(e.rot);
        let org = rot_origin(e.rot);
        o = org + m * (ro - org);
        d = m * rd;
    }

    var lo = e.lo;
    var hi = e.hi;
    var t = 0.0;
    var axis = 0u;
    if (e.flat == SOLID) {
        // A parallel axis constrains nothing, so its bounds must come out
        // infinite rather than as sign(0)/x.
        let inv = 1.0 / select(d, vec3<f32>(1e-9), abs(d) < vec3<f32>(1e-12));
        let t1 = (lo - o) * inv;
        let t2 = (hi - o) * inv;
        let lo_t = min(t1, t2);
        let hi_t = max(t1, t2);
        t = max(max(lo_t.x, lo_t.y), lo_t.z);
        let t_exit = min(min(hi_t.x, hi_t.y), hi_t.z);
        if (t_exit < max(t, 0.0)) { return false; }
        // The axis whose entry time is latest is the face actually crossed.
        if (lo_t.x >= lo_t.y && lo_t.x >= lo_t.z) {
            axis = 0u;
        } else if (lo_t.y >= lo_t.z) {
            axis = 1u;
        } else {
            axis = 2u;
        }
    } else {
        axis = e.flat;
        let dd = d[axis];
        if (abs(dd) < 1e-9) { return false; }
        t = (lo[axis] - o[axis]) / dd;
        let p = o + d * t;
        // The flat axis compares against itself, which the tolerance absorbs.
        if (any(p < lo - vec3<f32>(1e-4)) || any(p > hi + vec3<f32>(1e-4))) { return false; }
    }

    if (t <= max(t_min, SURFACE_EPS) || t >= *out_t) { return false; }
    // Entering means travelling against the face's own outward normal.
    let dir = axis_dir(axis, d[axis] < 0.0);
    if ((e.mask & (1u << dir)) == 0u) { return false; }

    let n = dir_normal(dir);
    *out_t = t;
    *out_dir = dir;
    *out_st = face_st(box_frac(o + d * t, lo, hi), dir);
    // The inverse transpose of the world-to-element map is that map transposed,
    // which `v * m` is. Branched rather than selected: the untuned matrix is
    // zero, and normalising a zero vector is a NaN normal on every plain box.
    if (turned) {
        *out_n = normalize(n * m);
    } else {
        *out_n = n;
    }
    return true;
}

/// Intersect one occupied voxel's model, nearest surface beyond `t_min` first.
///
/// This is the traversal-contract change the element list forces: a set
/// occupancy bit no longer means "the ray stops", it means "test this block".
/// A miss keeps the DDA marching, and a rejected hit comes straight back here
/// for the next surface inside the same block.
fn probe_voxel(
    id: u32,
    cell: vec3<i32>,
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_enter: f32,
    n_enter: vec3<f32>,
    t_min: f32,
) -> Probe {
    var out: Probe;
    out.hit = false;
    out.t = t_enter;
    out.normal = n_enter;
    out.dir = dir_of(n_enter);
    out.uv = vec2<f32>(0.0);
    out.face = 0u;

    let base = vec3<f32>(cell);
    let count = mat_elem_count(id);
    if (count == 0u) {
        return out;
    }

    var st = vec2<f32>(0.0);
    if ((mat_flags(id) & FLAG_FULL_CUBE) != 0u) {
        // A cube shows a ray exactly one surface, and the march already crossed
        // it: the cell it entered is the face it entered by.
        if (t_enter <= max(t_min, SURFACE_EPS)) { return out; }
        out.hit = true;
        out.face = mat_face_base(id) + out.dir * FACE_WORDS;
        st = face_st(clamp(ro + rd * t_enter - base, vec3<f32>(0.0), vec3<f32>(1.0)), out.dir);
    } else {
        let o = ro - base;
        var best = FAR;
        var dir = 0u;
        var n = n_enter;
        var face_base = 0u;
        for (var i = 0u; i < count; i++) {
            let e = elem_at(mat_elem_base(id) + i * ELEM_WORDS);
            if (elem_hit(e, o, rd, t_min, &best, &dir, &st, &n)) {
                face_base = e.face_base;
            }
        }
        if (best == FAR) { return out; }
        // Past this cell the next one answers, or whatever is in the way there
        // does. The nearest hit being out means all of them are.
        if ((mat_flags(id) & FLAG_SPILLS) != 0u
            && any(abs(o + rd * best - 0.5) > vec3<f32>(0.5 + SURFACE_EPS))) { return out; }
        out.hit = true;
        out.t = best;
        out.normal = n;
        out.dir = dir;
        out.face = face_base + dir * FACE_WORDS;
    }

    out.uv = face_uv(face_at(out.face), st, rand_turn(id, cell, out.dir));
    return out;
}

// ---------------------------------------------------------------------------
// Fluids
// ---------------------------------------------------------------------------

/// One half of a fluid's top as a plane: the slopes along x and z, then the
/// height at the cell's own corner. Split along the diagonal the game splits it.
fn fluid_plane(h: vec4<f32>, near_x: bool) -> vec3<f32> {
    return select(vec3<f32>(h.z - h.y, h.y - h.x, h.x), vec3<f32>(h.w - h.x, h.z - h.w, h.x), near_x);
}

/// How far to the fluid in a cell, or FAR, for a ray that enters the cell at
/// `t_enter`, or starts inside it if that is zero. `o` is relative to the cell.
///
/// Only the distance, because this runs inside the march, where every value a
/// lane has to hold on to is paid for by all of them.
fn fluid_t(shape: u32, o: vec3<f32>, rd: vec3<f32>, t_enter: f32) -> f32 {
    if (shape == (shape & 0xffu) * 0x01010101u) {
        let y = o.y + rd.y * t_enter;
        let level = f32(shape & 0xffu) / 255.0;
        if (y < level + FLUSH_EPS) { return select(FAR, t_enter, t_enter > SURFACE_EPS); }
        if (rd.y >= 0.0) { return FAR; }
        let t = (level - o.y) / rd.y;
        let q = o.xz + rd.xz * t;
        return select(FAR, t, all(abs(q - 0.5) <= vec2<f32>(0.5001)));
    }
    // One half at a time: the one it is over, then the one across the diagonal.
    let h = unpack4x8unorm(shape);
    let p = o + rd * t_enter;
    var near_x = p.x > p.z;
    for (var i = 0u; i < 2u; i++) {
        let s = fluid_plane(h, near_x);
        let above = o.y - s.z - dot(s.xy, o.xz);
        let fall = dot(s.xy, rd.xz) - rd.y;
        if (i == 0u && above - fall * t_enter < FLUSH_EPS) { return select(FAR, t_enter, t_enter > SURFACE_EPS); }
        let t = above / fall;
        let q = o.xz + rd.xz * t;
        if (fall > 1e-9 && t > t_enter && (q.x > q.y) == near_x && all(abs(q - 0.5) <= vec2<f32>(0.5001))) { return t; }
        near_x = !near_x;
    }
    return FAR;
}

/// The hit that `fluid_t` found, at `q` in the cell, having come in through the
/// face `n_enter`. By the very edge of the top, where the block the ray came
/// over ends and this one's surface goes on, that is still the top.
fn fluid_probe(id: u32, shape: u32, q: vec3<f32>, t: f32, n_enter: vec3<f32>) -> Probe {
    let s = fluid_plane(unpack4x8unorm(shape), q.x > q.z);
    let depth = dot(s.xy, q.xz) + s.z - q.y;
    let top = n_enter.y >= 0.0 && depth < FLUSH_EPS || n_enter.y > 0.5;
    var out: Probe;
    out.hit = true;
    out.t = t;
    out.normal = select(n_enter, normalize(vec3<f32>(-s.x, 1.0, -s.y)), top);
    out.dir = select(dir_of(n_enter), 1u, top);
    out.face = mat_face_base(id) + out.dir * FACE_WORDS;
    out.uv = face_uv(face_at(out.face), face_st(q, out.dir), 0u);
    return out;
}

// ---------------------------------------------------------------------------
// Traversal
// ---------------------------------------------------------------------------

/// The axis whose crossing comes first, as a mask with one bit set.
fn next_axis(t: vec3<f32>) -> vec3<bool> {
    let x = t.x < t.y && t.x < t.z;
    let y = !x && t.y < t.z;
    return vec3<bool>(x, y, !x && !y);
}

// Must match voxel_bit() in brick.rs: z-major within the brick.
fn local_bit(l: vec3<u32>) -> u32 {
    return (l.z * 8u + l.y) * 8u + l.x;
}

fn shell_set(off: u32, l: vec3<u32>) -> bool {
    let b = local_bit(l);
    return (pool[off + (b >> 5u)] & (1u << (b & 31u))) != 0u;
}

/// Material of a shell voxel: rank it by popcount over the preceding mask bits,
/// which is what lets the brick store only occupied entries.
fn shell_material(off: u32, l: vec3<u32>) -> u32 {
    let b = local_bit(l);
    let w = b >> 5u;
    var rank = 0u;
    for (var i = 0u; i < w; i++) {
        rank += countOneBits(pool[off + i]);
    }
    rank += countOneBits(pool[off + w] & ((1u << (b & 31u)) - 1u));

    let packed = pool[off + 16u + (rank >> 1u)];
    return select(packed & 0xffffu, packed >> 16u, (rank & 1u) == 1u);
}

struct Hit {
    material: u32,
    normal: vec3<f32>,
    t: f32,
    uv: vec2<f32>,
    dir: u32,
    /// The face record the surface came from: its sprites and its tint flags.
    face: u32,
    steps: u32,
    /// The march ran out of steps rather than escaping. `material == 0` alone
    /// cannot tell the two apart, and the difference is one of light: an
    /// exhausted path ray credited with sky radiance makes dense canopy glow
    /// from inside, and an exhausted shadow ray credited as clear makes the
    /// same canopy leak sun.
    exhausted: bool,
    /// Shadow mode only: the fraction of light surviving the translucent and
    /// thin voxels the ray filtered through. vec3(1) in every other mode.
    tint: vec3<f32>,
}

/// What a shadow ray lets through: the filtered tint on a clean escape, and
/// nothing on a hit or an exhausted march.
fn shadow_vis(sh: Hit) -> vec3<f32> {
    return select(vec3<f32>(0.0), sh.tint, sh.material == 0u && !sh.exhausted);
}

/// LOD from the ray footprint. There are no implicit derivatives in a compute
/// shader, so the cone angle per pixel is supplied as a uniform and the
/// footprint grows linearly with distance.
///
/// `SOURCE_MIP` is the offset that makes a footprint of exactly one source texel
/// land on the mip that *is* the source art. Below that the sampler magnifies
/// into the 4x point-upsampled level 0, which keeps near blocks crisp rather
/// than interpolating 16 px art smooth.
fn lod_for(t: f32) -> f32 {
    let footprint = max(t * knobs.pixel_cone * TEXELS_PER_BLOCK, 1e-6);
    return clamp(log2(footprint) + SOURCE_MIP + knobs.lod_bias, 0.0, MAX_LOD);
}

/// The face sprite about to be accepted: alpha for the cut-out test, colour
/// and alpha together for the filters that tint a ray passing through.
fn face_rgba(face: u32, uv: vec2<f32>, lod: f32) -> vec4<f32> {
    let slot = face_at(face).base;
    if (slot == 0u) { return vec4<f32>(1.0); }
    return sample_slot(slot, uv, lod);
}

/// Two-level DDA: an outer march over 8^3 bricks, descending into a voxel march
/// only where a brick holds shell voxels.
///
/// Both levels keep exact integer cell state and derive crossing times from the
/// ray origin. An earlier version computed a box exit time, nudged `t` past it
/// and re-floored the position; when the exit axis had a small direction
/// component the nudge did not cross the boundary, the cell never changed, and
/// the ray stalled for its whole step budget. Integer state cannot stall.
///
/// The two levels share one loop rather than nesting, and the surface test waits
/// outside it. Lanes of a warp run in lockstep, so with a loop inside a loop the
/// rays still in open air sat idle while their neighbours picked through a brick;
/// here every lane takes a step of its own kind each time round. The image is
/// the same and a lava cave takes a quarter less time.
///
/// The shell mask alone is a sufficient occupancy structure: a DDA enters every
/// cell along the ray, so a ray arriving from outside always meets a voxel a ray
/// could reach on the face it crossed -- a shell voxel by definition. That holds
/// only because the bake calls a voxel buried when its neighbours *stop a ray*
/// rather than when they merely exist; the analytic shapes and the cut-out test
/// below both let a ray past a block that is unquestionably there.
/// `skip_water` makes water voxels pass-through: the refracted ray and any ray
/// cast from under the surface march to whatever is beyond. The bake's burial
/// rule keeps the floor in the shell for exactly this caller.
/// A waterlogged cell is two things, and which one a ray meets depends on where
/// it comes from. Out of the air it meets the water filling the cell, reported
/// under the water's own material so that shading never knows the difference --
/// except where the block reaches the very face the ray came through, as the top
/// of an upper slab does, and stands dry. With `skip_water` it meets the block.
/// `shadow` puts the march in filter mode: translucent and thin voxels no
/// longer stop it, they multiply into `Hit.tint` and the march carries on --
/// which is how a stained-glass window throws a coloured shadow.
fn trace(ro_w: vec3<f32>, rd: vec3<f32>, max_t: f32, max_steps: u32, cutout: bool, skip_water: bool, shadow: bool) -> Hit {
    var out: Hit;
    out.material = 0u;
    out.normal = vec3<f32>(0.0);
    out.t = max_t;
    out.uv = vec2<f32>(0.0);
    out.dir = 1u;
    out.face = 0u;
    out.steps = 0u;
    out.exhausted = false;
    out.tint = vec3<f32>(1.0);

    let ro = ro_w - vec3<f32>(vol.min);
    // An axis the ray is parallel to is never crossed, so its crossing time must
    // be infinite; deriving it as sign(0)/x = 0 would make it always the nearest.
    let flat = abs(rd) < vec3<f32>(1e-12);
    let safe = max(abs(rd), vec3<f32>(1e-12));
    let inv = sign(rd) / safe;
    // A true reciprocal for the slab tests. On a parallel axis the huge
    // magnitude gives +-inf bounds, which is the correct "no constraint" answer.
    let rinv = 1.0 / select(rd, vec3<f32>(1e-9), flat);
    let sd = vec3<i32>(sign(rd));
    let ahead = max(sd, vec3<i32>(0));

    // Clip to the volume before marching. A camera outside the baked bubble --
    // which is exactly where the contact sheet puts it -- otherwise starts on an
    // out-of-range brick, and the "cannot re-enter" test at the bottom of the
    // loop fires on the first step, so every ray returns sky.
    let enter = slab(ro, rinv, vec3<f32>(0.0), vec3<f32>(vol.dims));
    if (!enter.hit) { return out; }
    let t_exit = min(enter.t_exit, max_t);

    let bdims = (vol.dims + 7u) / 8u;
    var t = enter.t;
    // Clamped because a ray entering exactly on a face can land one cell out.
    var bcell = clamp(
        vec3<i32>(floor((ro + rd * t) / 8.0)),
        vec3<i32>(0),
        vec3<i32>(bdims) - vec3<i32>(1),
    );
    var b_tmax = select((vec3<f32>((bcell + ahead) * 8) - ro) * inv, vec3<f32>(FAR), flat);
    let b_delta = select(8.0 / safe, vec3<f32>(FAR), flat);
    let v_delta = select(1.0 / safe, vec3<f32>(FAR), flat);

    var normal = select(enter.normal, vec3<f32>(0.0), enter.t <= 0.0);
    var steps = 0u;
    var off = EMPTY | 1u;
    var base = vec3<i32>(0);
    var cell = vec3<i32>(0);
    var v_tmax = vec3<f32>(0.0);
    var vt = t;
    var vn = normal;
    var in_vox = false;
    var leaving = false;
    // The normal of a face crossed along each axis.
    let facing = -vec3<f32>(sd);

    loop {
        // March to the next voxel with something in it.
        var found = false;
        loop {
            if (in_vox) {
                steps += 1u;
                if (shell_set(off, vec3<u32>(cell - base))) {
                    found = true;
                    break;
                }
            } else {
                if (leaving) {
                    // Every brick nearer than the stored distance is empty, so
                    // cross them in one jump: up to the last of them here, and
                    // out of it by the ordinary step below. Each axis advances
                    // by as many faces as it would have crossed on the way,
                    // which leaves the DDA in exactly the state walking there
                    // would have.
                    if ((off & EMPTY) != 0u && (off & ~EMPTY) > 1u) {
                        let reach = f32((off & ~EMPTY) - 1u);
                        let leave = b_tmax + b_delta * reach;
                        let t_out = min(leave.x, min(leave.y, leave.z));
                        let n = clamp(ceil((t_out - b_tmax) / b_delta), vec3<f32>(0.0), vec3<f32>(reach));
                        bcell += sd * vec3<i32>(n);
                        b_tmax += b_delta * n;
                    }
                    steps += 1u;
                    let axis = next_axis(b_tmax);
                    t = min(b_tmax.x, min(b_tmax.y, b_tmax.z));
                    b_tmax = select(b_tmax, b_tmax + b_delta, axis);
                    bcell = select(bcell, bcell + sd, axis);
                    normal = select(vec3<f32>(0.0), facing, axis);
                    // Once the march leaves the volume it cannot re-enter. A
                    // negative cell wraps to a huge one, so this covers both ends.
                    if (any(vec3<u32>(bcell) >= bdims)) { break; }
                }
                // Past the exit the ray has genuinely left; only running out of
                // steps with the volume still ahead is an exhaustion.
                if (t > t_exit) { break; }
                if (steps >= max_steps) {
                    out.exhausted = true;
                    break;
                }
                let bc = vec3<u32>(bcell);
                off = brick_index[(bc.z * vol.brick_dims.y + bc.y) * vol.brick_dims.x + bc.x];
                leaving = true;
                if ((off & EMPTY) == 0u) {
                    base = bcell * 8;
                    // Clamped into the brick so float error at the face cannot
                    // place the entry cell outside it.
                    cell = clamp(vec3<i32>(floor(ro + rd * t)), base, base + vec3<i32>(7));
                    v_tmax = select((vec3<f32>(cell + ahead) - ro) * inv, vec3<f32>(FAR), flat);
                    vt = t;
                    vn = normal;
                    in_vox = true;
                }
                continue;
            }
            let axis = next_axis(v_tmax);
            vt = min(v_tmax.x, min(v_tmax.y, v_tmax.z));
            v_tmax = select(v_tmax, v_tmax + v_delta, axis);
            cell = select(cell, cell + sd, axis);
            vn = select(vec3<f32>(0.0), facing, axis);
            in_vox = all((cell >> vec3<u32>(3u)) == bcell);
        }
        out.steps = steps;
        if (!found) { return out; }

        let local = vec3<u32>(cell - base);
        var id = shell_material(off, local);
        var shape = FULL;
        let shaped = (id & SHAPED) != 0u;
        if (shaped) {
            let at = vol.shapes + (id & ~SHAPED) * 2u;
            id = pool[at];
            shape = pool[at + 1u];
        }
        // A model is a list of surfaces, so a rejected one is not
        // the end of the block. Only a failed alpha test comes back
        // round, and an element shows a ray at most one face, so a
        // plain cube never goes round twice however clear its art.
        var t_min = 0.0;
        let head = mat_word(id, 0u);
        let tries = min(MAX_MODEL_HITS, head >> 16u);
        // The cube that a fluid's own material describes is not what it looks
        // like: its shape is, and so is the shape of what a block stands in.
        let pure = shaped && (head & FLAG_WATERLOGGED) == 0u;
        var wet_t = FAR;
        if (shaped && !(skip_water && (head & (FLAG_WATERLOGGED | FLAG_WATER)) != 0u)) {
            wet_t = fluid_t(shape, ro - vec3<f32>(cell), rd, vt);
        }
        for (var hits = 0u; hits < tries; hits++) {
            var p: Probe;
            p.hit = false;
            if (!pure) { p = probe_voxel(id, cell, ro, rd, vt, vn, t_min); }
            if (wet_t < FAR && (!p.hit || p.t >= wet_t - FLUSH_EPS)) {
                let flush = p.hit && p.t <= wet_t + FLUSH_EPS && max(p.normal.y, dot(p.normal, vn)) > 0.99;
                if (!flush || mat_alpha_mode(id) == ALPHA_TRANSLUCENT) {
                    if (!pure) { id = mat_word(id, 5u); }
                    p = fluid_probe(id, shape, clamp(ro + rd * wet_t - vec3<f32>(cell), vec3<f32>(0.0), vec3<f32>(1.0)), wet_t, vn);
                }
            }
            if (!p.hit || p.t > max_t) { break; }
            // Flags are fetched only for hits, so rays through
            // waterless terrain pay nothing for the skip test.
            let mf = mat_flags(id);
            // A skipped water voxel is not a hit; the axis step
            // below carries the ray on to whatever is beyond.
            var opaque = !(skip_water && (mf & FLAG_WATER) != 0u);
            // A shadow ray filters through translucent art instead
            // of stopping at it. Frame-line texels at full alpha
            // stay solid matter and block.
            if (opaque && shadow && (mf & FLAG_WATER) == 0u
                && mat_alpha_mode(id) == ALPHA_TRANSLUCENT) {
                let c = face_rgba(p.face, p.uv, lod_for(p.t));
                if (c.a < OPAQUE_ALPHA) {
                    out.tint *= mix(vec3<f32>(1.0), c.rgb, c.a);
                    opaque = luminance(out.tint) < MIN_SHADOW_T;
                }
            }
            // A cut-out sprite only occupies part of its face; where
            // it is transparent the ray must carry on, which is what
            // makes a canopy read as leaves rather than as boxes.
            if (opaque && cutout && (mf & FLAG_CUTOUT) != 0u) {
                let c = face_rgba(p.face, p.uv, lod_for(p.t));
                opaque = c.a >= knobs.alpha_cutoff;
                // An opaque-enough leaf texel filters a shadow ray
                // instead of ending it: canopy interiors stay lit
                // and forest-floor shadow reads green, not black.
                // ~0.1 transmittance per leaf, so the floor ends
                // the march after two.
                if (opaque && shadow && (mf & FLAG_THIN) != 0u
                    && knobs.leaf_transmission > 0.0) {
                    let leaf = c.rgb
                        * biome_tint(mat_tint_source(id), id, ro_w + rd * p.t);
                    out.tint *= knobs.leaf_transmission * leaf;
                    opaque = luminance(out.tint) < MIN_SHADOW_T;
                }
            }
            if (opaque) {
                out.material = id;
                out.normal = p.normal;
                out.t = p.t;
                out.uv = p.uv;
                out.dir = p.dir;
                out.face = p.face;
                out.steps = steps;
                return out;
            }
            t_min = p.t;
        }
        let axis = next_axis(v_tmax);
        vt = min(v_tmax.x, min(v_tmax.y, v_tmax.z));
        v_tmax = select(v_tmax, v_tmax + v_delta, axis);
        cell = select(cell, cell + sd, axis);
        vn = select(vec3<f32>(0.0), facing, axis);
        in_vox = all((cell >> vec3<u32>(3u)) == bcell);
    }
    return out;
}

/// Albedo of a hit: the face sprite, its tinted overlay, and the biome colour.
fn shade_albedo(h: Hit, world: vec3<f32>, lod: f32) -> vec3<f32> {
    let f = face_at(h.face);
    let tint = biome_tint(mat_tint_source(h.material), h.material, world);

    var rgb = sample_slot(f.base, h.uv, lod).rgb;
    if (f.tinted) {
        rgb *= tint;
    }

    // A second face on the same surface, e.g. the green fringe over a grass
    // block's dirt side. Blended, not replaced: the base is what shows where it
    // is clear.
    if (f.overlay != 0u) {
        let o = sample_slot(f.overlay, h.uv, lod);
        var orgb = o.rgb;
        if (f.overlay_tinted) {
            orgb *= tint;
        }
        rgb = mix(rgb, orgb, o.a);
    }
    return rgb;
}

/// The light an emissive hit gives off, before the material's strength: the
/// berries of a glowing vine and not its leaves. `alb` is what the hit reflects.
fn shade_glow(h: Hit, world: vec3<f32>, lod: f32, alb: vec3<f32>) -> vec3<f32> {
    let f = face_at(h.face);
    if (f.glow == 0u) { return alb; }
    let rgb = sample_slot(f.glow, h.uv, lod).rgb;
    if (!f.tinted) { return rgb; }
    return rgb * biome_tint(mat_tint_source(h.material), h.material, world);
}

/// Sky along `rd`, with the cloud slab composited over it.
///
/// Clouds are only correct for rays that escape to the sky. The slab sits far
/// above every block in the world, so a ray that stops on terrain never reaches
/// it -- except from a camera flown above the deck, which this deliberately does
/// not handle.
fn sky_with_clouds(rd: vec3<f32>, uv: vec2<f32>) -> vec3<f32> {
    let c = textureSampleLevel(cloud_tex, samp, uv, 0.0);
    let behind = sky_dome(knobs, rd) + sun_disc(knobs, rd);
    return c.rgb + behind * c.a;
}

/// Two fixed sky taps blended by the normal: sky irradiance with no occlusion.
/// This is the `gi_bounces == 0` preview ambient, and what the water
/// placeholder's diffuse half still uses until the water milestone. The path
/// tracer replaces it with the real integral -- sky rays that terrain can block.
fn analytic_ambient(n: vec3<f32>) -> vec3<f32> {
    let up = sky_dome(knobs, vec3<f32>(0.0, 1.0, 0.0));
    let side = sky_dome(knobs, vec3<f32>(0.0, 0.08, 1.0));
    return mix(side * 0.30, up * 0.55, n.y * 0.5 + 0.5);
}

/// The cheap water shade: a Fresnel-weighted sky-dome tap over the diffuse
/// term. This is the `gi_bounces == 0` preview and the fallback for water met
/// after the bounce budget is spent; the path tracer's water traces real rays
/// instead. The sun disc stays out of the un-traced tap -- without per-sample
/// wave normals it would appear as one hard blob over a whole lake rather than
/// as a glitter path.
fn water_mix(diffuse: vec3<f32>, rd: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let f = pow(1.0 - max(dot(-rd, n), 0.0), 5.0);
    let refl = sky_dome(knobs, reflect(rd, n));
    return mix(diffuse, refl, clamp(0.06 + 0.94 * f, 0.0, 1.0));
}

/// Fresnel reflectance of water at normal incidence (n = 1.33).
const F0_WATER: f32 = 0.02;
const N_WATER: f32 = 1.33;

/// Fetch at which water is as open as it gets; matches `water::OPEN_MAX`.
const OPEN_MAX: f32 = 256.0;
/// Fetch by which the waves have grown to `wave_scale`, in blocks.
const OPEN_FULL: f32 = 160.0;
/// How many waves are summed, and the length of the shortest, in blocks.
const WAVES: u32 = 24u;
const RIPPLE: f32 = 0.16;
/// Root mean square slope of open water at `wave_amplitude` 1.
const OPEN_SLOPE: f32 = 0.5;
/// The way the wind blows, as an angle in the horizontal plane.
const WIND: f32 = 0.23;

struct Water {
    /// Normal of the waves a pixel can tell apart.
    n: vec3<f32>,
    /// Mean square slope of the ones it cannot.
    rough: f32,
}

/// The waves on a surface that is not level: a stream has its ripples on top of
/// its slope.
fn on_slope(w: Water, n: vec3<f32>) -> Water {
    var out = w;
    if (n.y > 0.9999 || n.y < 0.01) { return out; }
    out.n = normalize(vec3<f32>(w.n.x / w.n.y + n.x / n.y, 1.0, w.n.z / w.n.y + n.z / n.y));
    return out;
}

/// How far the wind has blown over water to get here, in blocks: a few on a
/// pond, `OPEN_MAX` at sea. Baked per four-block cell next to the water colour.
fn water_fetch(xz: vec2<f32>) -> f32 {
    let uv = (xz - vec2<f32>(vol.min.xz)) / (vec2<f32>(vol.biome_dims) * 4.0);
    return unpack_fetch(textureSampleLevel(tint_map, samp, uv, 3, 0.0).a);
}

fn unpack_fetch(v: f32) -> f32 {
    return exp2(v * log2(1.0 + OPEN_MAX)) - 1.0;
}

/// What all the waves at one point have in common.
struct Sea {
    p: vec2<f32>,
    longest: f32,
    steep: f32,
    open: f32,
    gusty: f32,
}

fn sea_at(xz: vec2<f32>, fetch: f32) -> Sea {
    // Positions relative to a fixed coarse grid: the shortest waves need more
    // phase than an f32 has left at the world border, and an origin taken from
    // the window itself would move the waves whenever the window moves.
    let p = xz - floor(vec2<f32>(vol.min.xz) / 4096.0) * 4096.0;
    let open = clamp(fetch / OPEN_FULL, 0.004, 1.0);
    let longest = knobs.wave_scale * pow(open, 2.0 / 3.0);
    let steep = knobs.wave_amplitude * OPEN_SLOPE * pow(open, 0.45);

    // Gusts are longer than they are wide, and need room to show.
    let wind = vec2<f32>(cos(WIND), sin(WIND));
    let along = vec2<f32>(dot(p, wind), dot(p, vec2<f32>(-wind.y, wind.x)));
    let gust = value_noise(along * vec2<f32>(0.006, 0.013) + 11.7) * 0.6
        + value_noise(along * vec2<f32>(0.019, 0.047) + 53.1) * 0.4;
    let gusty = mix(1.0, mix(0.25, 1.6, smoothstep(0.3, 0.7, gust)), smoothstep(0.05, 0.6, open));
    return Sea(p, longest, steep, open, gusty);
}

struct Wave {
    d: vec2<f32>,
    k: f32,
    /// Its part of the spectrum, and how much of that this water raises.
    share: f32,
    power: f32,
    s: f32,
    u: f32,
}

fn wave(sea: Sea, i: u32) -> Wave {
    let u = (f32(i) + 0.5) / f32(WAVES);
    let len = knobs.wave_scale * exp(log(RIPPLE / knobs.wave_scale) * u);
    // Golden-ratio steps spread the directions evenly however many of the
    // waves a stretch of water has. Long waves keep to the wind, ripples
    // run every way.
    let s = fract(f32(i) * 0.61803399 + 0.31);
    let angle = WIND + (s * 2.0 - 1.0) * mix(1.0, 2.8, u);
    let share = pow(len / knobs.wave_scale, 0.7);
    let cut = len / (sea.longest * 1.3);
    let c2 = cut * cut;
    // Gusts are too brief to raise anything but the short waves.
    let power = share / (1.0 + c2 * c2 * c2) * mix(1.0, sea.gusty * sea.gusty, smoothstep(0.1, 0.6, u));
    return Wave(vec2<f32>(cos(angle), sin(angle)), 2.0 * PI / len, share, power, s, u);
}

fn wave_phase(w: Wave, p: vec2<f32>) -> f32 {
    let drift = value_noise(p * w.k / (2.0 * PI * 3.7) + vec2<f32>(w.s * 97.0, w.u * 61.0));
    // The phase moves each wave the distance time would.
    return dot(w.d, p) * w.k + drift * 4.0 * PI + w.s * 40.0 + knobs.wave_phase * sqrt(w.k) * 1.4;
}

/// Makes the mean square of a wave's slope one.
const PEAKED: f32 = 3.05;

/// The surface of the water at `xz`, seen along `dir` from `t` away.
///
/// A sum of waves from `wave_scale` down to ripples, spread around the wind.
/// The geometry stays flat between its corners; only the shading normal tilts.
///
/// How high the spectrum reaches is set by the fetch, the way it is on real
/// water: waves grow longer, as its 2/3 power, and steeper the further the wind
/// has pushed them. So a pond gets only the shortest of these waves and those
/// faint, a lake gets chop, and only open sea gets all of them.
///
/// Nothing in it repeats. Each wave drifts in and out of step with itself under
/// its own noise, so crests are a few waves long and no two groups line up, and
/// slow gusts roughen some stretches of open water and leave others slick.
///
/// Waves too small for the pixel are not dropped. What they would have added to
/// the slope comes back as `rough`, for `ripple_normal` to draw from: far water
/// is a blurred mirror, not a flat one.
fn water_surface(xz: vec2<f32>, dir: vec3<f32>, t: f32, fetch: f32) -> Water {
    let sea = sea_at(xz, fetch);

    // A pixel is far longer on the water along the view than across it.
    let flat_dir = dir.xz / max(length(dir.xz), 1e-4);
    let width = t * knobs.pixel_cone;
    let footprint = vec2<f32>(width / max(abs(dir.y), 0.01), width);

    var g = vec2<f32>(0.0);
    var lost = 0.0;
    var total = 0.0;
    for (var i = 0u; i < WAVES; i++) {
        let w = wave(sea, i);
        total += w.share;
        let across = w.k * length(footprint
            * vec2<f32>(dot(w.d, flat_dir), w.d.x * flat_dir.y - w.d.y * flat_dir.x));
        let keep = exp(-across * across * 0.125);
        lost += w.power * (1.0 - keep * keep);
        if (keep > 0.01 && w.power > 1e-4) {
            let ph = wave_phase(w, sea.p);
            // Peaked crests and flat troughs.
            g += w.d * (cos(ph) * exp(sin(ph) - 1.0) * PEAKED * sqrt(w.power) * keep);
        }
    }
    let norm = sea.steep / sqrt(total);
    g *= norm;
    var out: Water;
    out.n = normalize(vec3<f32>(-g.x, 1.0, -g.y));
    out.rough = lost * norm * norm;
    return out;
}

/// How far a slope of one throws the sun, per block of water below it.
const BEND: f32 = 0.25;
/// The brightest a caustic gets. Past its focus the light has folded over
/// itself, and one fold is all `caustic` looks at.
const CAUSTIC_MAX: f32 = 5.0;

/// How much the waves over a point `path` blocks down the refracted sun gather
/// its light there, or thin it out: 1 on average, and exactly 1 under a mirror.
/// `xz` is where that sun ray crossed the surface, `width` what a pixel covers.
///
/// Each crest is a lens. The ground a patch of surface lights is that patch
/// moved by `BEND * path` times its slope, so its light is spread by the
/// determinant of that map. A wave that would focus well short of the bed has
/// long blurred into even light by the time it gets there, so it is left out:
/// shallow water shows the net of its ripples and deep water only its swell.
fn caustic(xz: vec2<f32>, path: f32, fetch: f32, width: f32) -> f32 {
    let bend = BEND * path;
    var sea = sea_at(xz, fetch);
    if (sea.steep < 1e-4 || bend < 1e-3) { return 1.0; }
    // The first round finds which point of the surface lights this one.
    var g = vec2<f32>(0.0);
    var xx = 0.0;
    var yy = 0.0;
    var xy = 0.0;
    for (var round = 0u; round < 2u; round++) {
        let p = sea.p - g * bend;
        g = vec2<f32>(0.0);
        var total = 0.0;
        for (var i = 0u; i < WAVES; i++) {
            let w = wave(sea, i);
            total += w.share;
            if (w.power < 1e-4) { continue; }
            // All the shares add up to about a third of the waves there are.
            let slope = PEAKED * sqrt(w.power / f32(WAVES) * 3.0) * sea.steep;
            let focus = bend * w.k * slope * 1.5;
            let blur = w.k * width;
            let keep = exp(-blur * blur * 0.125) / (1.0 + focus * focus);
            if (keep < 0.02) { continue; }
            let ph = wave_phase(w, p);
            let sn = sin(ph);
            let cs = cos(ph);
            let e = exp(sn - 1.0) * PEAKED * sqrt(w.power) * keep;
            g += w.d * (cs * e);
            let c = (cs * cs - sn) * e * w.k;
            xx += f32(round) * c * w.d.x * w.d.x;
            yy += f32(round) * c * w.d.y * w.d.y;
            xy += f32(round) * c * w.d.x * w.d.y;
        }
        let norm = sea.steep / sqrt(total);
        g *= norm;
        xx *= norm;
        yy *= norm;
        xy *= norm;
    }
    let spread = (1.0 + bend * xx) * (1.0 + bend * yy) - bend * bend * xy * xy;
    return 1.0 / max(abs(spread), 1.0 / CAUSTIC_MAX);
}

/// The way to the sun from below the surface.
fn sun_below(l: vec3<f32>) -> vec3<f32> {
    let flat = l.xz / N_WATER;
    return vec3<f32>(flat.x, sqrt(1.0 - dot(flat, flat)), flat.y);
}

/// Fresnel from inside: past the critical angle all of it stays in.
fn water_fresnel_below(cos_in: f32) -> f32 {
    let sin2 = N_WATER * N_WATER * (1.0 - cos_in * cos_in);
    if (sin2 >= 1.0) { return 1.0; }
    return F0_WATER + (1.0 - F0_WATER) * pow(1.0 - sqrt(1.0 - sin2), 5.0);
}

/// What a body of water looks like by itself, under the open sky and `lit` of
/// the sun.
fn water_glow(tint: vec3<f32>, l: vec3<f32>, lit: vec3<f32>) -> vec3<f32> {
    return tint * (analytic_ambient(vec3<f32>(0.0, 1.0, 0.0))
        + max(l.y, 0.0) * lit * knobs.sun_intensity * knobs.sun_color);
}

/// How far a ray in the water can go before it is out of it, with a little over
/// so that a march to there gets there.
fn wet_reach(o: vec3<f32>, dir: vec3<f32>, top: f32) -> f32 {
    if (dir.y < 1e-4) { return 512.0; }
    return clamp((top - o.y) / dir.y + 0.01, 0.0, 512.0);
}

/// What water looks like where its floor is not known: outside the window. `body`
/// is the colour it would be if it had none, which is a much brighter blue than
/// the water inside the window shows. So it gets a pale floor as deep as water
/// this open tends to be, seen through `slant` times that depth.
fn unseen_floor(body: vec3<f32>, water_c: vec3<f32>, fetch: f32, slant: f32) -> vec3<f32> {
    let depth = mix(3.0, 18.0, clamp(fetch / OPEN_FULL, 0.0, 1.0)) / knobs.water_clarity;
    let up = pow(water_c, vec3<f32>(depth * slant));
    let down = pow(water_c, vec3<f32>(depth));
    return body * (vec3<f32>(1.0) - up) + body / water_c * (0.3 * up * down);
}

/// One of the tilts a pixel's worth of small waves has, out of those that face
/// the viewer: the GGX visible normal distribution, sampled as a spherical cap
/// (Dupuy and Benyoub 2023). At a low angle most of what shows is the near side
/// of some ripple, which is what darkens distant water and stretches what it
/// reflects. Picking tilts regardless of the view gets neither.
fn ripple_normal(w: Water, dir: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    // A crest leaning away from the viewer is hidden behind the one before it.
    let facing = dot(w.n, -dir);
    let n = select(normalize(w.n - dir * (0.02 - facing)), w.n, facing >= 0.02);
    if (w.rough < 1e-7) { return n; }
    let a = sqrt(w.rough);
    let m = onb(n);
    let v = -dir * m;
    let s = normalize(vec3<f32>(v.xy * a, v.z));
    let z = (1.0 - u.y) * (1.0 + s.z) - s.z;
    let r = sqrt(clamp(1.0 - z * z, 0.0, 1.0));
    let phi = 2.0 * PI * u.x;
    let h = vec3<f32>(r * cos(phi), r * sin(phi), z) + s;
    return m * normalize(vec3<f32>(h.xy * a, max(h.z, 1e-6)));
}

/// How likely `ripple_normal` is to send a ray from `dir` towards `l`, per
/// steradian and before the odds of reflecting at all. In y, the light a unit of
/// irradiance from there sends back, before Fresnel.
fn ripple_lobe(w: Water, dir: vec3<f32>, l: vec3<f32>, h: vec3<f32>) -> vec2<f32> {
    let nl = max(dot(w.n, l), 0.0);
    let nv = max(dot(w.n, -dir), 0.02);
    let nh = max(dot(w.n, h), 0.0);
    let a2 = max(w.rough, 1e-7);
    let q = nh * nh * (a2 - 1.0) + 1.0;
    let d = a2 / (PI * q * q);
    let sv = sqrt(nv * nv * (1.0 - a2) + a2);
    let sl = sqrt(nl * nl * (1.0 - a2) + a2);
    return vec2<f32>(0.5 * d / (nv + sv), 0.5 * d * nl / max(nl * sv + nv * sl, 1e-6));
}

/// The share of the sun that is left to whichever of two ways of finding it had
/// the odds `a`, when the other had `b`. Water finds its sun both by reflecting
/// a ray and by aiming one. Smooth water reflects better than it aims and rough
/// water the reverse; weighing them like this takes from each what it is good
/// at, and the rare lucky ray that would leave a white dot counts for little.
fn sun_share(a: f32, b: f32) -> f32 {
    return a * a / max(a * a + b * b, 1e-12);
}

/// The sun aimed at: what `l`, picked evenly out of the widened disc, sends back
/// off the waves a pixel cannot tell apart. Not shadowed.
fn ripple_sun(w: Water, dir: vec3<f32>, l: vec3<f32>) -> vec3<f32> {
    if (w.rough < 1e-6 || dot(w.n, l) <= 0.0 || l.y <= 0.0) { return vec3<f32>(0.0); }
    let h = normalize(l - dir);
    let f = water_fresnel(dir, h);
    let lobe = ripple_lobe(w, dir, l, h);
    let share = sun_share(1.0 / knobs.spec_sun_solid_angle, f * lobe.x);
    return knobs.sun_color * (knobs.sun_intensity * PI * lobe.y * f * share);
}

/// The sun's share for a ray that was reflected off `n` instead.
fn mirror_share(w: Water, dir: vec3<f32>, l: vec3<f32>, n: vec3<f32>) -> f32 {
    if (w.rough < 1e-6) { return 1.0; }
    return sun_share(water_fresnel(dir, n) * ripple_lobe(w, dir, l, n).x, 1.0 / knobs.spec_sun_solid_angle);
}

/// A direction in the disc a rough mirror sees; see `sun_disc_soft`.
fn sample_sun_soft(u: vec2<f32>) -> vec3<f32> {
    let c = mix(knobs.spec_sun_cos_radius, 1.0, u.x);
    let s = sqrt(max(1.0 - c * c, 0.0));
    let phi = 2.0 * PI * u.y;
    return normalize(onb(knobs.sun_dir) * vec3<f32>(s * cos(phi), s * sin(phi), c));
}

/// Mirror `dir` off a wave. A steep one can send a low reflection under the flat
/// surface; that is folded back up, and kept off the coplanar tops around it.
fn wave_reflect(dir: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    var r = reflect(dir, n);
    r.y = max(abs(r.y), 0.02);
    return normalize(r);
}

fn water_fresnel(dir: vec3<f32>, n: vec3<f32>) -> f32 {
    return F0_WATER + (1.0 - F0_WATER) * pow(1.0 - max(dot(-dir, n), 0.0), 5.0);
}

// ---------------------------------------------------------------------------
// The horizon ring
// ---------------------------------------------------------------------------
//
// Beyond the voxel window the world continues as a heightfield: one surface per
// cell, no interior. It carries the silhouette, which is the whole job -- terrain
// that stops mid-air is what makes a render read as a diorama, and at these
// distances a block is a fraction of a pixel, so nothing a height cannot express
// was visible anyway.

/// Matches `horizon::NO_DATA`. Far below any terrain, so an unresolved cell fails
/// every `ray.y <= height` test without needing its own branch.
const HZ_NO_DATA: f32 = -1.0e30;
/// Word index of the first leaf pair; matches `horizon::HEADER_WORDS`.
const HZ_HEADER: u32 = 32u;
/// Word index of the hole rectangle; matches `8 + horizon::MAX_LEVELS`.
const HZ_HOLE: u32 = 24u;
/// A ray skimming a canopy for kilometres is the case that costs, and it is
/// exactly the framing this feature exists for. Running out falls back to sky,
/// which the fog then closes -- degradation, not a hole in the image.
const HZ_MAX_STEPS: u32 = 512u;
/// How far a ring surface looks for its own shadow. Ridges shadowing each other
/// is most of what reads as relief at a low sun; beyond a kilometre the occluder
/// would be behind the haze anyway.
const HZ_SHADOW_DIST: f32 = 1024.0;
/// Fog distance for a ray that hits nothing at all. There is no far plane out
/// there -- the ray crosses open atmosphere -- and `fog_optical_depth` both
/// clamps its exponents and caps the result, so this saturates rather than
/// overflowing. It is what dissolves the flat band under the horizon.
const HZ_OPEN_SKY: f32 = 1.0e6;

struct HzHit {
    hit: bool,
    t: f32,
    albedo: vec3<f32>,
    normal: vec3<f32>,
    water: bool,
    /// Of the water, if that is what it is. See `water_fetch`.
    fetch: f32,
    /// 0 in the ring's interior, 1 at its outer edge: how far to mix the shade
    /// into haze so the ring ends in a dissolve rather than in a second cut.
    fade: f32,
    steps: u32,
}

fn hz_present() -> bool {
    return horizon[2] != 0u;
}

fn hz_height(cx: i32, cz: i32) -> f32 {
    let n = i32(horizon[2]);
    if (cx < 0 || cz < 0 || cx >= n || cz >= n) {
        return HZ_NO_DATA;
    }
    return bitcast<f32>(horizon[HZ_HEADER + u32(cz * n + cx) * 2u]);
}

/// Height at a neighbour, falling back to `fallback` where there is no data --
/// differencing against NO_DATA would produce a 1e30 gradient.
fn hz_height_or(cx: i32, cz: i32, fallback: f32) -> f32 {
    let v = hz_height(cx, cz);
    return select(fallback, v, v > -1.0e29);
}

/// Tallest surface anywhere under this cell at `level`. Level 0 is the leaf
/// itself; the chain above it is what lets a near-horizon ray skip kilometres of
/// empty air in single steps instead of testing every cell it crosses.
fn hz_level_max(level: u32, cx: i32, cz: i32) -> f32 {
    if (level == 0u) {
        return hz_height(cx, cz);
    }
    let n = i32(horizon[2] >> level);
    if (cx < 0 || cz < 0 || cx >= n || cz >= n) {
        return HZ_NO_DATA;
    }
    return bitcast<f32>(horizon[horizon[8u + level] + u32(cz * n + cx)]);
}

fn march_horizon(ro: vec3<f32>, rd: vec3<f32>, t_min: f32, t_max: f32) -> HzHit {
    var out: HzHit;
    out.hit = false;
    out.t = t_max;
    out.albedo = vec3<f32>(0.0);
    out.normal = vec3<f32>(0.0, 1.0, 0.0);
    out.water = false;
    out.fade = 0.0;
    out.steps = 0u;

    if (!hz_present()) {
        return out;
    }

    let n = horizon[2];
    let origin = vec2<f32>(f32(bitcast<i32>(horizon[0])), f32(bitcast<i32>(horizon[1])));
    let cell = f32(horizon[3]);
    let levels = horizon[4];
    let max_y = bitcast<f32>(horizon[5]);
    let fade_from = bitcast<f32>(horizon[6]);
    let half_span = bitcast<f32>(horizon[7]);
    let span = f32(n) * cell;

    // Clip the interval to the ring's footprint before marching, so the loop
    // never has to ask whether it is still inside.
    var t0 = t_min;
    var t1 = t_max;
    if (abs(rd.x) < 1e-9) {
        if (ro.x < origin.x || ro.x > origin.x + span) { return out; }
    } else {
        let a = (origin.x - ro.x) / rd.x;
        let b = (origin.x + span - ro.x) / rd.x;
        t0 = max(t0, min(a, b));
        t1 = min(t1, max(a, b));
    }
    if (abs(rd.z) < 1e-9) {
        if (ro.z < origin.y || ro.z > origin.y + span) { return out; }
    } else {
        let a = (origin.y - ro.z) / rd.z;
        let b = (origin.y + span - ro.z) / rd.z;
        t0 = max(t0, min(a, b));
        t1 = min(t1, max(a, b));
    }
    if (t0 >= t1) {
        return out;
    }

    // Climbing and already over the tallest thing in the field.
    if (rd.y >= 0.0 && ro.y + rd.y * t0 > max_y) {
        return out;
    }

    // A heightfield march is only defined from above the surface, so a ray that
    // begins underground is refused. This has to be tested where the ray really
    // starts, not after the window skip below: at the window's edge a ray
    // threading a gap is legitimately below the terrain it is about to hit from
    // the side, and testing there would reject exactly the rays the ring exists
    // to answer.
    let p0 = ro + rd * t0;
    let g0 = (p0.xz - origin) / cell;
    if (p0.y <= hz_height(i32(floor(g0.x)), i32(floor(g0.y)))) {
        return out;
    }

    // Skip the voxel window outright. Those cells were blanked, so marching them
    // finds nothing -- but at the default framing that is two thousand blocks of
    // stepping, and the budget is needed for the terrain past it. Only a ray that
    // *starts* inside is jumped: one crossing the window from outside would have
    // to resume on the far side, which is a second interval this does not model.
    let hlo = vec2<f32>(bitcast<f32>(horizon[HZ_HOLE]), bitcast<f32>(horizon[HZ_HOLE + 1u]));
    let hhi = vec2<f32>(bitcast<f32>(horizon[HZ_HOLE + 2u]), bitcast<f32>(horizon[HZ_HOLE + 3u]));
    if (hhi.x > hlo.x && all(ro.xz >= hlo) && all(ro.xz <= hhi)) {
        var th = t1;
        if (abs(rd.x) > 1e-9) {
            th = min(th, max((hlo.x - ro.x) / rd.x, (hhi.x - ro.x) / rd.x));
        }
        if (abs(rd.z) > 1e-9) {
            th = min(th, max((hlo.y - ro.z) / rd.z, (hhi.y - ro.z) / rd.z));
        }
        t0 = max(t0, th);
        if (t0 >= t1) {
            return out;
        }
    }

    var t = t0;
    var level = levels - 1u;
    var steps = 0u;

    loop {
        if (steps >= HZ_MAX_STEPS || t >= t1) {
            break;
        }
        steps += 1u;

        let size = cell * f32(1u << level);
        let p = ro + rd * t;
        let g = (p.xz - origin) / size;
        let cx = i32(floor(g.x));
        let cz = i32(floor(g.y));

        // Where this cell ends. Tracked per axis so a side hit knows which face
        // it came through.
        var dt = t1 - t;
        var axis = 0u;
        if (abs(rd.x) > 1e-9) {
            let bx = origin.x + (f32(cx) + select(0.0, 1.0, rd.x > 0.0)) * size;
            let d = (bx - p.x) / rd.x;
            if (d < dt) { dt = d; axis = 0u; }
        }
        if (abs(rd.z) > 1e-9) {
            let bz = origin.y + (f32(cz) + select(0.0, 1.0, rd.z > 0.0)) * size;
            let d = (bz - p.z) / rd.z;
            if (d < dt) { dt = d; axis = 1u; }
        }
        // Nudged strictly past the face. Landing exactly on it puts `floor` back
        // in the cell just left whenever the ray runs negative on that axis, and
        // the march then stalls on the boundary until it runs out of steps.
        // 0.01 blocks clears f32's resolution at ring distances and is far
        // inside the finest cell.
        let t_exit = t + dt + 0.01;

        let h = hz_level_max(level, cx, cz);
        let y_enter = p.y;
        let y_exit = ro.y + rd.y * t_exit;

        // The test is against the ray's *lowest* point in the cell, not its
        // entry height: a descending ray can enter above a ridge and leave below
        // it, and testing the entry alone would sail straight through.
        if (min(y_enter, y_exit) > h) {
            t = t_exit;
            level = min(level + 1u, levels - 1u);
            continue;
        }
        if (level > 0u) {
            level -= 1u;
            continue;
        }

        out.hit = true;
        out.steps = steps;
        if (y_enter <= h) {
            // Came in through the side of the column: a cliff face.
            out.t = t;
            let bx0 = origin.x + f32(cx) * cell;
            let bz0 = origin.y + f32(cz) * cell;
            let ex = abs(p.x - (bx0 + select(cell, 0.0, rd.x > 0.0)));
            let ez = abs(p.z - (bz0 + select(cell, 0.0, rd.z > 0.0)));
            if (ex < ez) {
                out.normal = vec3<f32>(-sign(rd.x), 0.0, 0.0);
            } else {
                out.normal = vec3<f32>(0.0, 0.0, -sign(rd.z));
            }
        } else {
            // Descends onto the top face inside this cell.
            out.t = t + (y_enter - h) / max(-rd.y, 1e-6);
            let dx = hz_height_or(cx + 1, cz, h) - hz_height_or(cx - 1, cz, h);
            let dz = hz_height_or(cx, cz + 1, h) - hz_height_or(cx, cz - 1, h);
            out.normal = normalize(vec3<f32>(-dx, 2.0 * cell, -dz));
        }

        let c = horizon[HZ_HEADER + u32(cz * i32(n) + cx) * 2u + 1u];
        let g8 = vec3<f32>(
            f32(c & 0xffu),
            f32((c >> 8u) & 0xffu),
            f32((c >> 16u) & 0xffu),
        ) / 255.0;
        // The bake stores the square root; squaring is its exact inverse, which
        // an sRGB round trip through eight bits would not be.
        out.albedo = g8 * g8;
        out.water = (c & 0x01000000u) != 0u;
        out.fetch = unpack_fetch(f32(c >> 25u) / 127.0);

        let hp = ro + rd * out.t;
        let centre = origin + vec2<f32>(span * 0.5);
        let edge = max(abs(hp.x - centre.x), abs(hp.z - centre.y));
        out.fade = clamp((edge - fade_from) / max(half_span - fade_from, 1e-3), 0.0, 1.0);
        break;
    }

    if (!out.hit) {
        out.steps = steps;
    }
    return out;
}

/// Word index of what `horizon::FarSun` left in the header.
const HZ_FAR_SUN: u32 = 28u;

/// How much of the sun distant terrain leaves to a point in the window. A shadow
/// ray does not look past the window, and does not need to: see `FarSun`.
fn far_sun(p: vec3<f32>) -> f32 {
    let at = horizon[HZ_FAR_SUN];
    if (at == 0u || knobs.horizon_enabled == 0u) { return 1.0; }
    let size = vec2<i32>(vec2<u32>(horizon[HZ_FAR_SUN + 1u] & 0xffffu, horizon[HZ_FAR_SUN + 1u] >> 16u));
    let g = (p.xz - vec2<f32>(vol.min.xz)) / bitcast<f32>(horizon[HZ_FAR_SUN + 2u]);
    if (any(g < vec2<f32>(0.0)) || any(g > vec2<f32>(size))) { return 1.0; }
    let c = vec2<i32>(floor(g - 0.5));
    let f = g - 0.5 - vec2<f32>(c);
    var v = vec2<f32>(0.0);
    for (var i = 0; i < 4; i++) {
        let o = vec2<i32>(i & 1, i >> 1u);
        let q = clamp(c + o, vec2<i32>(0), size - 1);
        let k = at + u32(q.y * size.x + q.x) * 2u;
        let w = select(1.0 - f, f, o == vec2<i32>(1));
        v += w.x * w.y * vec2<f32>(bitcast<f32>(horizon[k]), bitcast<f32>(horizon[k + 1u]));
    }
    return smoothstep(v.x - v.y, v.x + v.y, p.y);
}

/// Direct sun plus the analytic sky, and the ring's own shadow.
///
/// This is the `gi_bounces == 0` shade rather than a path-traced one: the ring
/// carries silhouette and mass, and a bounce integral over terrain that is
/// kilometres away and already behind haze would cost far more than it shows.
/// The shadow ray is the exception, because at a low sun one ridge darkening the
/// next is most of what reads as relief.
fn shade_horizon(h: HzHit, ro: vec3<f32>, rd: vec3<f32>, ldir: vec3<f32>, u: vec2<f32>) -> vec3<f32> {
    let p = ro + rd * h.t;
    var lit = 1.0;
    if (dot(h.normal, ldir) > 0.0) {
        let sh = march_horizon(p + h.normal * 0.5, ldir, 0.0, HZ_SHADOW_DIST);
        lit = select(1.0, 0.0, sh.hit);
    }
    var c = h.albedo * (max(dot(h.normal, ldir), 0.0) * lit * knobs.sun_intensity * knobs.sun_color
        + analytic_ambient(h.normal));
    if (h.water) {
        c = unseen_floor(c, max(h.albedo, vec3<f32>(0.02)), h.fetch, 1.2);
        // Grazing water is nearly all reflection, so a distant sea has to
        // mirror the sky off the same waves the voxel water has, or the two
        // part where they meet. The sun it may only see where it is lit.
        let w = water_surface(p.xz, rd, h.t, h.fetch);
        let n = ripple_normal(w, rd, u);
        let r = wave_reflect(rd, n);
        c = mix(c, sky_dome(knobs, r), water_fresnel(rd, n));
        c += lit * (ripple_sun(w, rd, sample_sun_soft(u.yx))
            + water_fresnel(rd, n) * mirror_share(w, rd, r, n) * sun_disc_soft(knobs, r));
    }
    return mix(c, fog_inscatter(knobs, rd), h.fade);
}

// ---------------------------------------------------------------------------
// Block lights
// ---------------------------------------------------------------------------

/// Where the records start, past the header.
const EM_HEAD: u32 = 4u;
const EM_STRIDE: u32 = 8u;
/// Marks a list entry that stands for a cluster of lights. Must match lights.rs.
const EM_CLUSTER: u32 = 0x800000u;
/// Blocks per step of how far a cluster spreads, likewise, with a fifth to spare:
/// seen from a brick away, that much more is how far the angle can really swing.
const EM_SPREAD: f32 = 4.3 * 1.2;
/// Candidates drawn on top of the brick's own list, for what that list missed:
/// from every light in the window, then from the ones near the point being lit.
const EM_FAR: u32 = 1u;
const EM_NEAR: u32 = 1u;
const EM_CANDIDATES: u32 = EM_FAR + EM_NEAR;

/// Distance-squared floor, in blocks^2. This is the whole no-firefly story for
/// block lights: it caps every RIS weight at luma/floor and the geometry term
/// with it, so no denominator anywhere can approach zero.
const EM_D2_FLOOR: f32 = 0.75;

/// Least visibility a light is credited with when it is weighed. See
/// `emitter_open`.
const EM_OPEN_MIN: f32 = 0.05;
/// Longest list that is weighed whole, and how many entries are drawn from one
/// that is longer. Weighing all of a cave's couple of hundred took two thirds
/// more time per frame and saved a sixth of the noise.
const EM_WHOLE: u32 = 8u;
const EM_DRAWS: u32 = 6u;
/// Least share of the light missing from a brick's list that is taken to reach it.
/// High enough that a ray is spent on it now and then even where the bake found
/// nothing, because where the bake was wrong that light is all of the noise.
const EM_REST_MIN: f32 = 0.2;
/// Expected contribution, in scene radiance, below which a block light's shadow
/// ray is only sometimes cast, for a pixel nothing is known about yet. For scale:
/// a sunlit white surface sits near 3, the sky between 0.1 and 1, and the grade
/// maps 0.3 to mid grey.
///
/// This is the cost gate that matters. Every lane in a warp picks a different
/// light, so these rays are incoherent where the sun's are parallel: over a
/// landscape with 40k cave-lava emitters they were nearly half the frame, spent
/// confirming that a cave cannot be seen from a treetop.
///
/// It is only a starting point because a fixed threshold is wrong underground:
/// 0.02 is invisible on a sunlit hill and most of the picture in a cave, where
/// skipping those rays cost six times the samples. See `dim_light`.
const EM_ROULETTE: f32 = 0.02;
/// That share.
const EM_DIM_SHARE: f32 = 0.1;

fn emitter_count() -> u32 {
    return emitters[0];
}

/// The lights near a point: where its short list starts, how many are on it,
/// and the grid cell it was read for. See `light_grid` in renderer.rs.
struct Near {
    first: u32,
    count: u32,
    cell: vec3<i32>,
}

fn light_cell(p: vec3<f32>) -> vec3<i32> {
    let size = f32(emitters[emitters[3]]);
    return vec3<i32>(floor((p - vec3<f32>(vol.min)) / size));
}

fn lights_near(p: vec3<f32>) -> Near {
    let head = emitters[3];
    let dims = vec3<u32>(emitters[head + 1u], emitters[head + 2u], emitters[head + 3u]);
    var out: Near;
    out.first = 0u;
    out.count = 0u;
    out.cell = light_cell(p);
    // A negative coordinate wraps to a huge one, so one test covers both ends.
    let c = vec3<u32>(out.cell);
    if (any(c >= dims)) { return out; }
    let i = head + 4u + (c.z * dims.y + c.y) * dims.x + c.x;
    let list = head + 5u + dims.x * dims.y * dims.z;
    out.first = list + emitters[i];
    out.count = emitters[i + 1u] - emitters[i];
    return out;
}

/// Candidate `i`: the first few from the whole list, the rest from the short one.
fn draw_light(near: Near, i: u32, u: f32) -> u32 {
    if (i < EM_FAR || near.count == 0u) {
        let count = emitter_count();
        return min(u32(u * f32(count)), count - 1u);
    }
    return emitters[near.first + min(u32(u * f32(near.count)), near.count - 1u)];
}

/// How many times this light is expected among a point's candidates, which is
/// what its weight is divided by. A near light can come off either list, and
/// counting both ways is what keeps the split from biasing anything.
fn draw_rate(near: Near, light: vec3<f32>) -> f32 {
    let everywhere = 1.0 / f32(emitter_count());
    if (near.count == 0u) { return f32(EM_CANDIDATES) * everywhere; }
    let is_near = all(abs(light_cell(light) - near.cell) <= vec3<i32>(1));
    return f32(EM_FAR) * everywhere + select(0.0, f32(EM_NEAR) / f32(near.count), is_near);
}

fn emitter_pos(i: u32) -> vec3<f32> {
    let b = EM_HEAD + i * EM_STRIDE;
    return vec3<f32>(
        bitcast<f32>(emitters[b]),
        bitcast<f32>(emitters[b + 1u]),
        bitcast<f32>(emitters[b + 2u]),
    );
}

/// Precomputed on the CPU and floored there, so no weight below divides by zero.
fn emitter_luma(i: u32) -> f32 {
    return bitcast<f32>(emitters[EM_HEAD + i * EM_STRIDE + 3u]);
}

fn emitter_power(i: u32) -> vec3<f32> {
    let b = EM_HEAD + i * EM_STRIDE + 4u;
    return vec3<f32>(
        bitcast<f32>(emitters[b]),
        bitcast<f32>(emitters[b + 1u]),
        bitcast<f32>(emitters[b + 2u]),
    );
}

/// The odds that a light is visible from `sqrt(d2)` blocks away, from the rays
/// the bake sent out of it. Floored, so a light the bake thought sealed is still
/// drawn now and then and the estimate stays unbiased.
fn emitter_open(i: u32, d2: f32) -> f32 {
    let k = i32(floor(0.5 * log2(max(d2, 1.0)))) - 2;
    if (k < 0) { return 1.0; }
    let word = emitters[EM_HEAD + i * EM_STRIDE + 7u];
    let share = f32((word >> (4u * u32(min(k, 7)))) & 15u) / 15.0;
    return max(share, EM_OPEN_MIN);
}

/// Russian roulette on a block light's shadow ray: the odds of casting it, given
/// the brightness it is expected to add to the pixel. The caller divides by it,
/// so skipping costs noise and never energy. `expected` carries the visibility
/// odds, which are floored, so the most a surviving ray can add is a constant
/// times what was expected: what the no-firefly contract asks.
///
/// The threshold for this pixel: a share of how bright it has turned out so far,
/// up to EM_ROULETTE. Reading the past is safe because it only moves the odds,
/// and every ray is weighted by the odds it was cast at.
var<private> dim_light: f32;

fn emitter_odds(expected: f32) -> f32 {
    return clamp(expected / dim_light, 1e-6, 1.0);
}

/// How much of a block light reaches `p`, starting a hair along the ray so the
/// surface `p` sits on cannot block it.
///
/// Stops short of the emitting voxel: the glowstone is not an occluder of its
/// own light. 0.6 clears a cube face met square-on; a paper-thin occluder
/// pressed right against the emitter can leak, which is the stated price.
///
/// Marching from the light instead looks like the same answer sooner, since most
/// emitters are walled in by cave. It is not the same answer: at a grazing angle
/// a lava lake's surface shadows itself from one end and not from the other, and
/// it lit cavern walls 0.8% of full scale too bright. Nor was it much sooner --
/// the cost is the cold fetch, not the distance.
fn emitter_vis(light: vec3<f32>, p: vec3<f32>, wet: bool) -> vec3<f32> {
    let to = light - p;
    let dist = length(to);
    let ldir = to / max(dist, 1e-4);
    return shadow_vis(trace(p + ldir * 1e-3, ldir, max(dist - 0.6, 0.0), 512u, true, wet, true));
}

/// One brick's list: the lights that reach it, found by the bake.
struct Listed {
    first: u32,
    count: u32,
    /// The world position its entries' positions count from.
    corner: vec3<f32>,
    /// What share of the light not on the list is thought to reach it.
    rest: f32,
}

fn listed_at(p: vec3<f32>) -> Listed {
    var out: Listed;
    out.first = 0u;
    out.count = 0u;
    out.rest = 1.0;
    let b = vec3<u32>(vec3<i32>(floor((p - vec3<f32>(vol.min)) / 8.0)));
    if (any(b >= vol.brick_dims)) { return out; }
    let start = light_lists[(b.z * vol.brick_dims.y + b.y) * vol.brick_dims.x + b.x];
    if (start == 0u) { return out; }
    let head = light_lists[start];
    out.first = start + 1u;
    out.count = head & 0xffffffu;
    out.corner = vec3<f32>(vol.min + vec3<i32>(b * 8u)) - 256.0;
    out.rest = max(f32(head >> 24u) / 255.0, EM_REST_MIN);
    return out;
}

/// Whether a light is on a list. Next to the brick lights are listed by
/// themselves and farther off as clusters, never both, so one search settles it.
fn is_listed(l: Listed, light: u32) -> bool {
    if (l.count == 0u) { return false; }
    let away = vec3<i32>(floor((emitter_pos(light) - l.corner) / 8.0)) - 32;
    var id = light;
    if (any(abs(away) > vec3<i32>(1))) { id = emitters[emitters[1] + light * 2u] | EM_CLUSTER; }
    var lo = 0u;
    var hi = l.count;
    while (lo < hi) {
        let m = (lo + hi) >> 1u;
        let v = light_lists[l.first + m * 5u] & 0xffffffu;
        if (v == id) { return true; }
        if (v < id) { lo = m + 1u; } else { hi = m; }
    }
    return false;
}

/// Where light is wanted: a surface, facing `axis`, or a point in the haze that
/// a camera ray crosses along `axis`.
struct Site {
    p: vec3<f32>,
    /// A point in the brick whose list applies.
    brick: vec3<f32>,
    axis: vec3<f32>,
    haze: bool,
}

/// How much of a light `d` away a site makes use of: distance, and the surface's
/// cosine or the haze's phase function. `slack` widens the angle, for a cluster
/// whose lights are not all where its middle is. It has to cover the farthest of
/// them: a light worth more than its cluster was weighed at is a firefly.
///
/// The phase belongs in here because it swings by a factor of 500 across the
/// sphere at g = 0.8. Left out, a light is picked for being close and then
/// multiplied by whichever phase it happens to sit at.
fn light_gain(s: Site, d: vec3<f32>, slack: f32) -> f32 {
    let d2 = dot(d, d) + EM_D2_FLOOR;
    let c = dot(s.axis, d * inverseSqrt(d2));
    if (s.haze) { return henyey_greenstein(knobs.fog_g, min(c + slack, 1.0)) / d2; }
    return clamp(c + slack, 0.0, 1.0) / d2;
}

/// What the list entry at `e` is expected to give a site.
fn entry_worth(l: Listed, e: u32, s: Site) -> f32 {
    let at = light_lists[e + 1u];
    let d = vec3<f32>(vec3<u32>(at, at >> 10u, at >> 20u) & vec3<u32>(1023u)) * 0.5
        + l.corner - s.p;
    let slack = f32(at >> 30u) * EM_SPREAD * inverseSqrt(max(dot(d, d), 1.0));
    return bitcast<f32>(light_lists[e + 2u]) * light_gain(s, d, slack);
}

/// The `i`th entry to weigh.
fn tried(l: Listed, i: u32, few: bool, u: f32) -> u32 {
    if (!few) { return i; }
    let x = (f32(i) + u) / f32(EM_DRAWS) * f32(l.count);
    let slot = min(u32(x), l.count - 1u);
    let a = light_lists[l.first + slot * 5u + 4u];
    return select(a & 255u, slot, fract(x) * 16777215.0 < f32(a >> 8u));
}

fn tried_worth(l: Listed, i: u32, few: bool, u: f32, s: Site) -> f32 {
    let e = l.first + tried(l, i, few, u) * 5u;
    let w = entry_worth(l, e, s);
    if (!few) { return w; }
    return w / (bitcast<f32>(light_lists[e + 3u]) * f32(EM_DRAWS));
}

/// The light a shadow ray goes to.
struct Pick {
    light: u32,
    /// The odds it was given of being visible.
    vis: f32,
    /// What it stands for: luma * gain * vis over the odds of having picked it.
    /// 0 is no pick at all.
    sum: f32,
}

/// Pick one light for a site, in proportion to what it is expected to give.
///
/// Every light is accounted for exactly once: on the brick's list, or by a few
/// draws from all the others, each weighed by how rarely it comes up. The list's
/// own draws are made at the odds the bake gave them, which are close to what
/// they turn out to be worth, so they put little noise in the sum.
///
/// The weights are the unshadowed contribution with the colour collapsed to a
/// scalar, so f/w is bounded and nothing geometric is left in the ratio. A
/// cluster is listed only where it is at least a brick away, which bounds how far
/// one of its lights can be from what its middle was taken for. Nothing divides
/// by a small pdf, which is what keeps block lights inside the same no-firefly
/// contract the sun sampling has.
fn pick_light(s: Site, u: vec2<f32>, seed: ptr<function, u32>) -> Pick {
    var out: Pick;
    out.light = 0u;
    out.vis = 1.0;
    out.sum = 0.0;

    let l = listed_at(s.brick);
    // A short list is weighed whole. From a long one a few entries are drawn, by
    // what the bake found them worth to the brick, and those are weighed.
    let few = l.count > EM_WHOLE;
    let tries = select(l.count, EM_DRAWS, few);
    for (var i = 0u; i < tries; i++) {
        out.sum += tried_worth(l, i, few, u.x, s);
    }
    let listed = out.sum;

    // The draws go first, so that what is left of the choice falls on the list the
    // same way every frame and an even spread of it is an even spread of lights.
    var stray = 0u;
    var stray_vis = 1.0;
    let near = lights_near(s.p);
    var strays = 0.0;
    for (var i = 0u; i < EM_CANDIDATES; i++) {
        let j = draw_light(near, i, rand(seed));
        let d = emitter_pos(j) - s.p;
        let vis = emitter_open(j, dot(d, d) + EM_D2_FLOOR) * l.rest;
        let w = emitter_luma(j) * vis * light_gain(s, d, 0.0) / draw_rate(near, d + s.p);
        if (w <= 0.0 || is_listed(l, j)) { continue; }
        strays += w;
        if (rand(seed) * strays <= w) {
            stray = j;
            stray_vis = vis;
        }
    }
    out.sum += strays;
    if (out.sum <= 0.0) { return out; }

    var left = u.y * out.sum;
    if (strays > 0.0 && left >= listed) {
        out.light = stray;
        out.vis = stray_vis;
        return out;
    }

    // A second walk to find it. The last entry with any worth catches what
    // rounding lets through.
    var e = l.first;
    // How far through the entry the choice fell, which is a draw of its own.
    var within = 0.0;
    for (var i = 0u; i < tries; i++) {
        let w = tried_worth(l, i, few, u.x, s);
        if (w <= 0.0) { continue; }
        e = l.first + tried(l, i, few, u.x) * 5u;
        within = min(left / w, 0.99999);
        if (left < w) { break; }
        left -= w;
    }
    out.light = light_lists[e] & 0xffffffu;
    out.vis = f32(light_lists[e] >> 24u) / 255.0;

    if ((out.light & EM_CLUSTER) != 0u) {
        // One light of the cluster in proportion to its brightness, then the
        // difference between where it is and where the cluster was taken to be.
        let c = emitters[2] + (out.light ^ EM_CLUSTER) * 6u;
        var lo = emitters[c + 4u];
        var hi = lo + emitters[c + 5u] - 1u;
        while (lo < hi) {
            let m = (lo + hi) >> 1u;
            if (bitcast<f32>(emitters[emitters[1] + m * 2u + 1u]) >= within) { hi = m; } else { lo = m + 1u; }
        }
        out.light = lo;
        out.sum *= bitcast<f32>(emitters[c + 3u]) * out.vis
            * light_gain(s, emitter_pos(lo) - s.p, 0.0) / entry_worth(l, e, s);
    }
    return out;
}

/// The light one pick brings to `p`, with `k` everything the caller multiplies
/// in and `scale` the brightness of what is still to come after that. The pick
/// is worth a shadow ray only sometimes where the answer is likely too dim to
/// see; see `emitter_odds`.
fn light_from(pick: Pick, p: vec3<f32>, k: vec3<f32>, scale: f32, coin: f32, wet: bool) -> vec3<f32> {
    if (pick.sum <= 0.0) { return vec3<f32>(0.0); }
    let expected = k * emitter_power(pick.light) / emitter_luma(pick.light)
        * pick.sum * knobs.emissive_intensity;
    let odds = emitter_odds(luminance(expected) * scale);
    if (coin >= odds) { return vec3<f32>(0.0); }
    return expected * emitter_vis(emitter_pos(pick.light), p, wet) / (odds * pick.vis);
}

/// The water a path is in, if it is in any.
struct Body {
    wet: bool,
    /// Whether it was entered through its top, so that `top` is where it ends.
    /// Through the side of a fall there is no telling.
    level: bool,
    top: f32,
    tint: vec3<f32>,
    /// What it looks like when there is nothing else to see in it.
    glow: vec3<f32>,
}

/// Block light at a diffuse vertex, one shadow ray.
///
/// The voxel stands in as an isotropic emitter of unit projected area at its
/// centre: power is "emitted radiance x one face", so the shaded term is
/// albedo * cos * P / (pi * (d2 + floor)) in the same folded-pi currency the
/// sun uses, and a glowstone face seen directly and the light it throws are
/// the same radiance seen two ways.
fn sample_emitters(
    p: vec3<f32>,
    n: vec3<f32>,
    alb: vec3<f32>,
    org_bias: vec3<f32>,
    scale: f32,
    u: vec2<f32>,
    seed: ptr<function, u32>,
    body: Body,
) -> vec3<f32> {
    // A hair inside the surface, so the list is the one of the brick the surface
    // is in and not of the air in front of it.
    let pick = pick_light(Site(p, p - n * 0.01, n, false), u, seed);
    var k = alb / PI;
    if (body.wet && pick.sum > 0.0) {
        // Only the part of the way that is under water, for a light that is not.
        let to = emitter_pos(pick.light) - p;
        let under = clamp((body.top - p.y) / max(to.y, 1e-3), 0.0, 1.0);
        k *= pow(body.tint, vec3<f32>(length(to) * select(1.0, under, to.y > 0.0) / knobs.water_clarity));
    }
    return light_from(pick, org_bias, k, scale, rand(seed), body.wet);
}

// ---------------------------------------------------------------------------
// Volumetric lighting
// ---------------------------------------------------------------------------

/// How far a volumetric sample looks for its own occluder. Deliberately the same
/// 512 blocks the surface shadow rays use: a beam still lit past the distance at
/// which the ground under it goes dark is the one artifact that would read as a
/// bug rather than as an approximation.
const VOL_SHADOW_DIST: f32 = 512.0;

/// How far a sky-visibility ray looks for its own occluder. Shorter than the
/// sun's 512 on purpose: the cosine weighting sends most of these steeply
/// upward, where a cap this far already clears every local ridge, and the cost
/// curve is flat past it -- 512 buys 2 ms a frame at 1080p to darken haze under
/// a mountain two hundred blocks off. Erring long means erring bright, which is
/// the direction the analytic term already errs in.
const VOL_SKY_DIST: f32 = 192.0;

/// Frames between two traces of the haze at one pixel, once past the first few.
const HAZE_EVERY: u32 = 4u;

/// Everything that lights the fog along the camera ray, each half shadowed by
/// the terrain that stands between the haze and its source.
///
/// The integral is
///
///     L = integral of e^-tau(t) * sigma(t) * (sky(t) + sun(t) + blocks(t)) dt
///
/// Sampling t from the transmittance-weighted density -- which
/// `fog_sample_distance` can do exactly, because the optical depth is closed
/// form -- collapses the whole estimator to (1 - e^-tau_max) times the average
/// of the lighting at the sampled points. Nothing divides by a pdf and no term
/// is unbounded.
///
/// The sun half is E_sun * phase * V, with E_sun = pi * intensity * color, the
/// folded-pi irradiance `sun_radiance` already assumes, and V the sun's
/// visibility from the point.
///
/// The sky half is the dome radiance the haze sits under times the fraction of
/// sky the point can actually see. That factorisation is deliberate. The honest
/// integral weights the dome by the phase function, but at g = 0.8 nearly all
/// the phase mass sits in a narrow forward cone, so a phase-sampled estimator
/// would black out the haze standing in front of any mountain -- the opposite
/// of what aerial perspective does. Real aerosol phase functions carry a broad
/// diffuse component and multiple scattering fills the rest; splitting "how
/// bright is the sky here" from "how much of it reaches this point" keeps open
/// terrain at exactly the analytic value and is the same shape as the term the
/// sun half already has. Ground bounce is not modelled: a point that can only
/// see rock sees no skylight at all, which is single scattering being honest.
///
/// The block-light half is `fog_glow`, and underground it is the only term
/// with anything in it: a cave has no sky and no sun, and lava lighting the air
/// above it is the whole look.
///
/// The two halves are separate functions because they need rays at different
/// rates: `fog_glow` is the block lights, `fog_haze` the sky and the sun.
///
/// Every ray here is averaged by the accumulation buffer, the same mechanism
/// that turns one sun sample into a penumbra and one lens sample into a circle
/// of confusion. Only the sun gets `volumetric_samples` of them: a shaft edge is
/// the one hard edge in the medium, and it is a penumbra, so it converges the
/// way a penumbra does. The sky and the block lights get one ray per pixel per
/// frame however many samples are asked for, because both are smooth fields --
/// spending the sun's budget on them measured 10% more frame time for 5% less
/// noise at four samples, which is the wrong side of that trade.
fn fog_glow(ro: vec3<f32>, rd: vec3<f32>, span: f32, tau: f32, seed: ptr<function, u32>) -> vec3<f32> {
    if (knobs.emissive_intensity <= 0.0 || emitter_count() == 0u) {
        return vec3<f32>(0.0);
    }
    // One block-light sample per pixel per frame whatever the sample count, at
    // its own draw from the same distribution. Its ray is the expensive one in
    // here -- an emitter sits in the terrain, so the ray runs *along* geometry
    // where a sun or sky ray leaves it, and underground it measured eight times
    // what the other two cost together. Spending it once is the bargain the sun
    // disc and the lens already take: one sample per frame, and the
    // accumulation buffer does the rest. It is drawn outside the loop rather
    // than on one of its iterations because a lane-varying choice inside the
    // loop makes every warp pay for every iteration anyway -- measured, and it
    // saved a twentieth of what moving it out did.
    let fac = 1.0 - exp(-tau);
    let p = ro + rd * fog_sample_distance(knobs, ro, rd, span, tau, draw2(DIM_FOG_GLOW).x);
    let pick = pick_light(Site(p, p, rd, true), draw2(DIM_FOG_LIGHT), seed);
    return light_from(pick, p, knobs.fog_tint * fac, 1.0, rand(seed), false);
}

fn fog_haze(ro: vec3<f32>, rd: vec3<f32>, span: f32, tau: f32) -> vec3<f32> {
    let n = knobs.volumetric_samples;
    // The disc centre, not the sampled direction: half a degree cannot move a
    // phase function, and using the sample would only add variance.
    let phase = henyey_greenstein(knobs.fog_g, dot(rd, knobs.sun_dir));
    // A sun below the horizon has no beam to scatter, which is the one place
    // shafts differ from the analytic lobe by more than shadowing.
    let sun_up = knobs.sun_dir.y > 0.0;

    // Cosine-weighted about straight up, which is how a horizontal receiver
    // weighs the dome and what keeps an open field at one.
    let ps = ro + rd * fog_sample_distance(knobs, ro, rd, span, tau, draw2(DIM_FOG_SKY_T).x);
    let s = draw2(DIM_FOG_SKY);
    let r = sqrt(s.x);
    let phi = 2.0 * PI * s.y;
    let up = vec3<f32>(r * cos(phi), sqrt(max(1.0 - s.x, 0.0)), r * sin(phi));
    // Filter mode, so light through a stained window carries its colour.
    let open = shadow_vis(trace(ps, up, VOL_SKY_DIST, 512u, true, false, true));

    var lit = vec3<f32>(0.0);
    if (sun_up) {
        for (var i = 0u; i < n; i++) {
            // Stratified over the cdf: sample i owns [i/n, (i+1)/n), so two
            // samples cannot land on top of each other the way two uniform draws
            // can.
            let u = (f32(i) + draw2(DIM_FOG_SUN_T + i).x) / f32(n);
            let p = ro + rd * fog_sample_distance(knobs, ro, rd, span, tau, u);
            let ldir = sample_sun(knobs, draw2(DIM_FOG_SUN + i));
            lit += shadow_vis(trace(p, ldir, VOL_SHADOW_DIST, 512u, true, false, true)) * far_sun(p);
        }
        lit /= f32(n);
    }

    let e_sun = PI * knobs.sun_intensity * knobs.sun_color;
    return (knobs.fog_tint * e_sun * (phase * knobs.volumetric_intensity) * lit
        + fog_ambient(knobs, rd) * open) * (1.0 - exp(-tau));
}

/// Frames between two looks at how light bounces under water at one pixel.
const WET_EVERY: u32 = 3u;

/// Samples the guides are averaged over. They settle long before the light does,
/// and half floats would stop taking notice of more.
const GUIDE_SAMPLES: u32 = 64u;

/// Fold one sample into a pixel's guides: the colour the light is multiplied by,
/// one over the distance, and the normal, all half floats.
fn pack_guide(pixel: u32, albedo: vec3<f32>, near: f32, n: vec3<f32>) {
    let k = select(frame.index, 0u, frame.reset != 0u);
    if (k >= GUIDE_SAMPLES) { return; }
    var a = vec4<f32>(albedo, near);
    var b = vec4<f32>(n, 0.0);
    if (k > 0u) {
        let g = guides[pixel];
        let share = 1.0 / f32(k + 1u);
        a = mix(vec4<f32>(unpack2x16float(g.x), unpack2x16float(g.y)), a, share);
        b = mix(vec4<f32>(unpack2x16float(g.z), unpack2x16float(g.w)), b, share);
    }
    guides[pixel] = vec4<u32>(
        pack2x16float(a.xy), pack2x16float(a.zw), pack2x16float(b.xy), pack2x16float(b.zw));
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dims = textureDimensions(out_tex);
    if (gid.x >= dims.x || gid.y >= dims.y) { return; }

    let pixel = gid.y * dims.x + gid.x;

    // Cranley-Patterson rotation: one low-discrepancy sequence shared by every
    // pixel, offset by a per-pixel constant. Every pixel therefore walks a
    // well-spread set of subpixel positions, and neighbours walk different ones,
    // so the image neither clumps nor shows the sequence as a fixed pattern.
    let rot = vec2<f32>(
        f32(pcg(pixel * 2654435761u)) * 2.3283064e-10,
        f32(pcg(pixel * 2246822519u + 1u)) * 2.3283064e-10,
    );
    let jitter = fract(r2(frame.index) + rot);
    // The sun sample has a sequence of its own rather than this one: reusing it
    // would lock the shadow ray's direction to the subpixel offset, and a
    // penumbra would inherit the subpixel pattern as banding.
    var seed = pcg(pixel * 747796405u ^ pcg(frame.index * 2891336453u + 7u));
    smp_pixel = pcg(pixel);
    smp_index = frame.index;
    let sun_u = draw2(DIM_PATH);
    dim_light = EM_ROULETTE;
    if (frame.reset == 0u) {
        let so_far = luminance(accum[pixel].rgb) / max(accum[pixel].a, 1.0);
        dim_light = clamp(so_far * EM_DIM_SHARE, 1e-4, EM_ROULETTE);
    }

    let uv = (vec2<f32>(gid.xy) + jitter) / vec2<f32>(dims);
    let aspect = f32(dims.x) / f32(dims.y);
    let ndc = vec2<f32>((uv.x * 2.0 - 1.0) * aspect, 1.0 - uv.y * 2.0) * knobs.tan_half_fov;

    var ro = knobs.cam_pos;
    var rd = normalize(knobs.cam_fwd + knobs.cam_right * ndc.x + knobs.cam_up * ndc.y);
    if (knobs.dof_aperture > 0.0) {
        // Thin lens: offset the origin across the aperture disc and re-aim at
        // this ray's point on the focal *plane* -- the divide by dot(rd, fwd)
        // is what makes it a plane rather than a sphere, so a wall square to
        // the camera sharpens all at once. One lens sample per frame, averaged
        // by the accumulator into the circle of confusion: the same mechanism
        // that turns one sun sample into a penumbra. The guard keeps the
        // divide sane for grazing rays at absurd fovs.
        let fp = ro + rd * (knobs.dof_focus / max(dot(rd, knobs.cam_fwd), 0.05));
        let lens = draw2(DIM_LENS);
        let r = knobs.dof_aperture * sqrt(lens.x);
        let phi = 2.0 * PI * lens.y;
        ro += knobs.cam_right * (r * cos(phi)) + knobs.cam_up * (r * sin(phi));
        rd = normalize(fp - ro);
    }

    let wet = knobs.cam_water > DRY;
    var reach = knobs.max_dist;
    if (wet) { reach = min(reach, wet_reach(ro, rd, knobs.cam_water)); }
    var h = trace(ro, rd, reach, 2048u, true, wet, false);
    let lod = lod_for(h.t);

    var color = vec3<f32>(0.0);
    var shadow_term = 1.0;
    var albedo = vec3<f32>(0.0);
    // The surface the denoiser is told about: what a window shows, not the window.
    var seen_n = h.normal;
    var seen_t = h.t;
    var seen_c = vec3<f32>(1.0);
    var haze = vec3<f32>(0.0);

    // The ring answers only what the voxels could not: a primary ray that left
    // the window without hitting anything. An exhausted ray is excluded -- it
    // ran out of steps inside dense geometry, so the world did not end there and
    // crediting it with distant terrain would put a mountain inside a canopy.
    var hz: HzHit;
    hz.hit = false;
    hz.steps = 0u;
    // The way out of the window of a path that found nothing in it, what it would
    // see of the sky, and what is left of it. The ring is asked once, below, for
    // camera rays and mirrored ones alike.
    var away = false;
    var away_org = ro;
    var away_dir = rd;
    var away_sky = vec3<f32>(0.0);
    var away_thru = vec3<f32>(1.0);
    var away_depth = 0u;

    if (knobs.gi_bounces == 0u && knobs.debug_mode != 8u) {
        // Direct light plus the unoccluded analytic ambient: the fast preview,
        // and the A/B reference for what the path below adds.
        if (h.material == 0u) {
            away = true;
            away_sky = sky_with_clouds(rd, uv);
        } else {
            let hit_p = ro + rd * h.t;
            albedo = shade_albedo(h, hit_p, lod);
            let flags = mat_flags(h.material);
            if ((flags & FLAG_WATER) == 0u) { seen_c = albedo; }

            let ldir = sample_sun(knobs, sun_u);
            let thin = (flags & FLAG_THIN) != 0u && knobs.leaf_transmission > 0.0;
            let ndl = dot(h.normal, ldir);
            // The transmission lobe starts its ray on the sun's side of the
            // leaf; everything else keeps the front bias it always had.
            let side = select(1.0, -1.0, thin && ndl < 0.0);
            let sh = trace(hit_p + h.normal * (side / 128.0) + ldir * 1e-3, ldir, 512.0, 512u, true, false, true);
            let lit = shadow_vis(sh) * far_sun(hit_p);
            shadow_term = luminance(lit);

            let sun_cos = max(ndl, 0.0)
                + select(0.0, knobs.leaf_transmission * max(-ndl, 0.0), thin);
            let direct = albedo * sun_cos * lit * knobs.sun_intensity * knobs.sun_color;
            color = direct + albedo * analytic_ambient(h.normal);

            if ((flags & FLAG_WATER) != 0u) {
                var nw = h.normal;
                if (h.dir == 1u) { nw = ripple_normal(on_slope(water_surface(hit_p.xz, rd, h.t, water_fetch(hit_p.xz)), h.normal), rd, draw2(DIM_RIPPLE)); }
                color = water_mix(color, rd, nw);
            } else if (mat_alpha_mode(h.material) == ALPHA_TRANSLUCENT) {
                // The fast preview cannot afford a second trace to see through
                // glass; the water gloss at least reads as a pane, not a wall.
                color = water_mix(color, rd, h.normal);
            }
            if ((flags & FLAG_EMISSIVE) != 0u) {
                color += shade_glow(h, hit_p, lod, albedo) * mat_pbr(h.material).w * 3.0;
            }
        }
        if (wet) {
            let tint = max(biome_tint(TINT_WATER, 0u, ro), vec3<f32>(0.02));
            let tr = pow(tint, vec3<f32>(h.t / knobs.water_clarity));
            away_thru = tr;
            color = color * tr + (vec3<f32>(1.0) - tr) * water_glow(tint, knobs.sun_dir, vec3<f32>(1.0))
                * pow(tint, vec3<f32>((knobs.cam_water - ro.y) / knobs.water_clarity));
        }
    } else {
        // The path tracer. One vertex per bounce; at each vertex the sun is
        // sampled directly (one direction from its disc -- averaged over the
        // accumulation this converges to the fraction of the disc the occluder
        // covers, which is what a penumbra physically is), and the path then
        // continues in a cosine-weighted direction. A ray that escapes ends on
        // the sky dome, which is what replaces the analytic ambient: the same
        // sky, but only where terrain actually lets it through.
        //
        // Energy bookkeeping: the implicit brdf is albedo/pi with the pi folded
        // into `sun_intensity`, uniformly at every depth. Cosine sampling's pdf
        // cos/pi cancels the brdf and the cosine exactly, so the throughput
        // update is the albedo alone. Nothing here divides by a small pdf,
        // every term is bounded, and that is why the image converges without a
        // firefly clamp.
        var radiance = vec3<f32>(0.0);
        var thru = vec3<f32>(1.0);
        var org = ro;
        var dir = rd;
        var path_t = 0.0;
        var cur = h;
        let nb = min(knobs.gi_bounces, 4u);
        // What kind of segment the current trace result ended. Water is a
        // specular interface: at its vertex the path either mirrors off the
        // surface or refracts into the body, picked with probability equal to
        // its weight so the throughput never changes at the split.
        var seg = SEG_DIFFUSE;
        // The camera ray was aimed, not sampled, so it is a sharp lobe: seen
        // through a window, the sun is still the sun.
        var lobe = LOBE_SHARP;
        // What is left of the disc for such a ray, where it was also aimed at.
        var disc_share = 1.0;
        var body: Body;
        // Leaving the water gathers the whole sky into a cone, which this owes
        // back to a path that goes in again.
        var gathered = false;
        if (wet) {
            seg = SEG_WATER;
            body.wet = true;
            body.level = true;
            body.top = knobs.cam_water;
            body.tint = max(biome_tint(TINT_WATER, 0u, ro), vec3<f32>(0.02));
            let l = sample_sun(knobs, sun_u);
            var lit = vec3<f32>(0.0);
            if (l.y > 0.0) {
                let up = vec3<f32>(ro.x, body.top + 1.0 / 128.0, ro.z);
                lit = shadow_vis(trace(up, l, 512.0, 512u, true, true, true)) * far_sun(up);
            }
            body.glow = water_glow(body.tint, l, lit)
                * pow(body.tint, vec3<f32>((body.top - ro.y) / knobs.water_clarity));
        }
        // Translucent pass-throughs this path has made. Bounded separately from
        // `depth`: a window must not spend a bounce, but eight panes deep the
        // transmittance product is invisible and the path ends as absorption.
        var filters = 0u;
        // Whether the previous vertex sampled the light list. Its cosine bounce
        // then already carries the emitters' light, so an emissive surface that
        // bounce lands on must not add its own glow a second time. Delta
        // segments -- mirrors, water, glass filters -- clear it: nothing
        // sampled lights for them.
        var nee_prev = false;

        // The next segment. Every branch below only says where it goes and this
        // one place marches it: the march is inlined wherever it is called, and
        // rays that took different branches march side by side here.
        var ahead = 0.0;
        var under = false;
        var depth = 0u;
        loop {
            if (ahead > 0.0) { cur = trace(org, dir, ahead, 512u, true, under, false); }
            // Debug mode 8: only light that has bounced at least once.
            let gate = f32(depth > 0u || knobs.debug_mode != 8u);

            if (seg == SEG_WATER && body.level && dir.y > 1e-4) {
                let out_t = max((body.top - org.y) / dir.y, 0.0);
                if (out_t < cur.t && !cur.exhausted) {
                    // Up against the surface from below. Crossing it costs no
                    // bounce, any more than a window does.
                    filters += 1u;
                    if (filters > MAX_FILTER_EVENTS) { break; }
                    let tr = pow(body.tint, vec3<f32>(out_t / knobs.water_clarity));
                    radiance += gate * thru * (vec3<f32>(1.0) - tr) * body.glow;
                    thru *= tr;
                    path_t += out_t;
                    var p = org + dir * out_t;
                    var nw = vec3<f32>(0.0, -1.0, 0.0);
                    var u = vec2<f32>(rand(&seed), rand(&seed));
                    let sampled = lobe == LOBE_SAMPLED;
                    if (!sampled) {
                        // Off a bounce the exact wave does not matter.
                        nw = ripple_normal(water_surface(p.xz, dir, path_t, water_fetch(p.xz)),
                            vec3<f32>(dir.x, -dir.y, dir.z), draw2(DIM_RIPPLE + depth));
                        nw = vec3<f32>(nw.x, -nw.y, nw.z);
                        if (dot(dir, nw) > -0.02) { nw = vec3<f32>(0.0, -1.0, 0.0); }
                        u.x = draw2(DIM_PATH + depth * 4u + 2u).x;
                        lobe = LOBE_ROUGH;
                        disc_share = 1.0;
                        if (depth == 0u) {
                            seen_n = vec3<f32>(0.0, -1.0, 0.0);
                            seen_t = out_t;
                        }
                        depth = min(depth + 1u, nb);
                    }
                    if (u.x < water_fresnel_below(-dot(dir, nw))) {
                        dir = reflect(dir, nw);
                        dir.y = min(dir.y, -0.02);
                        dir = normalize(dir);
                        p.y = body.top - 1.0 / 128.0;
                        nee_prev = false;
                        org = p;
                        ahead = 512.0;
                        under = true;
                        continue;
                    }
                    dir = refract(dir, nw, N_WATER);
                    dir.y = max(dir.y, 0.02);
                    dir = normalize(dir);
                    p.y = body.top + 1.0 / 128.0;
                    if (sampled) {
                        // Of the directions a bounce picks only those in the
                        // cone get out, and each stands for that much more sky.
                        thru *= N_WATER * N_WATER;
                        gathered = true;
                    }
                    seg = SEG_SPECULAR;
                    org = p;
                    ahead = knobs.max_dist;
                    under = false;
                    continue;
                }
            }

            if (cur.material == 0u) {
                if (seg == SEG_WATER) {
                    // Deep water: the t -> infinity limit of the absorption
                    // integral, or the likely floor of what goes on past the
                    // window. Exhaustion lands here too, deliberately -- the
                    // body colour, not black, not sky.
                    radiance += gate * thru * unseen_floor(
                        body.glow, body.tint, water_fetch(org.xz), 1.0 / max(-dir.y, 0.1));
                } else if (!cur.exhausted) {
                    // Running out of steps is absorption, not sky.
                    if (lobe != LOBE_SAMPLED) {
                        // Left for the ring to answer first.
                        away = true;
                        away_org = org;
                        away_dir = dir;
                        away_thru = gate * thru;
                        away_depth = depth;
                        if (depth == 0u) {
                            away_sky = sky_with_clouds(dir, uv);
                        } else if (lobe == LOBE_SHARP) {
                            // A mirror is the one place the disc must come from
                            // the ray itself: a delta lobe gives sun sampling
                            // nothing to hit, so nothing was counted yet. This
                            // is the glitter path, and a flat pane resolves it
                            // exactly.
                            away_sky = sky_dome(knobs, dir) + sun_disc(knobs, dir);
                        } else {
                            // The same term off a lobe that moves between the
                            // samples of one pixel. Widened so the estimator can
                            // find it; the irradiance is identical.
                            away_sky = sky_dome(knobs, dir) + disc_share * sun_disc_soft(knobs, dir);
                        }
                    } else {
                        // The dome excludes the disc: the sun was already added
                        // by the sampling at each vertex, and the disc here
                        // would count it twice. Clouds are a screen-space slab
                        // a bounce ray cannot sample, so GI under an overcast
                        // deck runs a little bright.
                        radiance += gate * thru * sky_dome(knobs, dir);
                    }
                }
                break;
            }

            let p = org + dir * cur.t;
            path_t += cur.t;

            if (seg == SEG_WATER) {
                // Beer-Lambert over the segment behind, plus the body's own
                // in-scatter: T * (what the floor returns) + (1-T) * body.
                let tr = pow(body.tint, vec3<f32>(cur.t / knobs.water_clarity));
                radiance += gate * thru * (vec3<f32>(1.0) - tr) * body.glow;
                thru *= tr;
            }

            // Indirect light is low-frequency, so bounce fetches go one mip
            // coarser per depth -- but a mirror image or a refracted floor is
            // structure, not bounce blur, so those segments hold the mip.
            let blurred = seg == SEG_DIFFUSE || (seg == SEG_WATER && lobe == LOBE_SAMPLED);
            let mip_bias = max(f32(depth) - select(1.0, 0.0, blurred), 0.0);
            let mip = min(lod_for(path_t) + mip_bias, MAX_LOD);
            let alb = shade_albedo(cur, p, mip);
            let flags = mat_flags(cur.material);
            // Cross quads arrive with the normal already flipped toward the
            // ray, which is exactly what a double-sided quad needs here.
            let n = cur.normal;

            // An eighth of the finest model feature: detaches the secondary ray
            // from its own surface without detaching it from anything real.
            let org_bias = p + n * (1.0 / 128.0);
            if (depth == 0u) {
                albedo = alb;
                seen_n = n;
                seen_t = path_t;
                // Water shows what it mirrors and what is under it, neither of
                // which is a multiple of its own colour.
                seen_c = select(alb, vec3<f32>(1.0), (flags & FLAG_WATER) != 0u);
            }

            var su = sun_u;
            if (depth > 0u) {
                su = draw2(DIM_PATH + depth * 4u);
            }
            let ldir = sample_sun(knobs, su);

            // Whether this vertex sits below a water surface. A skip_water ray
            // cannot hit water, so `underwater` and the water branch below are
            // mutually exclusive; the segment tag is consumed here.
            let underwater = seg == SEG_WATER;
            seg = SEG_DIFFUSE;

            if ((flags & FLAG_WATER) != 0u) {
                var nw = n;
                var mirrored = 1.0;
                if (cur.dir == 1u) {
                    // Off a cosine bounce the exact wave does not matter, only
                    // how rough they all are.
                    let blur = select(1.0, 1e4, lobe == LOBE_SAMPLED);
                    let u = draw2(DIM_RIPPLE + depth);
                    let w = on_slope(water_surface(p.xz, dir, path_t * blur, water_fetch(p.xz)), n);
                    nw = ripple_normal(w, dir, u);
                    if (depth < nb) {
                        mirrored = mirror_share(w, dir, reflect(dir, nw), nw);
                        let l = sample_sun_soft(u.yx);
                        let glint = gate * thru * ripple_sun(w, dir, l);
                        // Most water is nowhere near the glitter path, and a
                        // shadow ray there would find out nothing.
                        if (luminance(glint) > 1e-3) {
                            let sh = trace(org_bias + l * 1e-3, l, 512.0, 512u, true, false, true);
                            radiance += glint * shadow_vis(sh) * far_sun(p);
                        }
                    }
                }

                if (depth >= nb) {
                    // Out of bounce budget -- water met deep in a path, or
                    // nb == 0 under debug 8. The cheap shade, its Fresnel fed
                    // the wave normal.
                    var lit = vec3<f32>(0.0);
                    let ndl = dot(n, ldir);
                    if (ndl > 0.0) {
                        let sh = trace(org_bias + ldir * 1e-3, ldir, 512.0, 512u, true, false, true);
                        lit = shadow_vis(sh) * far_sun(p);
                    }
                    if (depth == 0u) { shadow_term = luminance(lit); }
                    let direct = alb * max(ndl, 0.0) * lit * knobs.sun_intensity * knobs.sun_color;
                    radiance += gate * thru * water_mix(direct + alb * analytic_ambient(n), dir, nw);
                    break;
                }

                let f = water_fresnel(dir, nw);
                if (draw2(DIM_PATH + depth * 4u + 2u).x < f) {
                    // Reflect, chosen with probability f and weighted 1/f:
                    // the throughput is exactly unchanged.
                    var rdir = reflect(dir, nw);
                    if (cur.dir == 1u) { rdir = wave_reflect(dir, nw); }
                    if (depth == 0u) { shadow_term = 1.0; }
                    seg = SEG_SPECULAR;
                    // A wave normal is a different mirror on every sample of
                    // the pixel, so its disc is the widened one whatever the
                    // path did before it.
                    lobe = LOBE_ROUGH;
                    disc_share = mirrored;
                    nee_prev = false;
                    dir = rdir;
                    org = org_bias + dir * 1e-3;
                    // max_dist, not 512: a mirror truncated short turns
                    // reflected mountains into sky across a large lake.
                    ahead = knobs.max_dist;
                    under = false;
                    depth += 1u;
                    continue;
                }

                // Refract, same one-sample weighting. eta < 1 going in, so
                // total internal reflection cannot occur; the only degenerate
                // case is a wave normal on the wrong side of a grazing ray,
                // and the geometric face always gives a valid direction.
                var rdir = refract(dir, nw, 1.0 / N_WATER);
                if (dot(dir, nw) >= 0.0 || dot(rdir, n) >= -0.02) {
                    rdir = refract(dir, n, 1.0 / N_WATER);
                }
                var lit_s = vec3<f32>(0.0);
                if (ldir.y > 0.0) {
                    // One ray serves the body's sun term and the debug capture.
                    let sh = trace(org_bias + ldir * 1e-3, ldir, 512.0, 512u, true, true, true);
                    lit_s = shadow_vis(sh) * far_sun(p);
                }
                if (depth == 0u) { shadow_term = luminance(lit_s); }
                // Clamped away from zero so the transmittance pow is finite;
                // the biome layer is the same colour the old placeholder used
                // as albedo, reinterpreted as the medium.
                body.wet = true;
                body.level = cur.dir == 1u;
                body.top = p.y;
                body.tint = max(biome_tint(TINT_WATER, cur.material, p), vec3<f32>(0.02));
                body.glow = water_glow(body.tint, ldir, lit_s);
                if (gathered) {
                    thru /= N_WATER * N_WATER;
                    gathered = false;
                }
                seg = SEG_WATER;
                // Refraction bends through the same wave normal the reflection
                // mirrors off, so a ray that crosses the body and leaves it is
                // aimed no more precisely than one that bounced off the top.
                lobe = LOBE_ROUGH;
                disc_share = 1.0;
                nee_prev = false;
                dir = rdir;
                org = p - n * (1.0 / 128.0) + dir * 1e-3;
                ahead = 512.0;
                under = true;
                depth += 1u;
                continue;
            }

            if ((flags & FLAG_WATER) == 0u && mat_alpha_mode(cur.material) == ALPHA_TRANSLUCENT) {
                let c = face_rgba(cur.face, cur.uv, lod_for(path_t));
                if (c.a < OPAQUE_ALPHA) {
                    // A translucent emitter -- the nether portal -- is seen at
                    // the filter event, scaled by how much of the texel is
                    // actually there.
                    if ((flags & FLAG_EMISSIVE) != 0u && !nee_prev) {
                        radiance += gate * thru * shade_glow(cur, p, lod_for(path_t), c.rgb)
                            * (c.a * mat_pbr(cur.material).w * 3.0);
                    }
                    filters += 1u;
                    if (filters > MAX_FILTER_EVENTS) { break; }
                    let fr = F0_GLASS + (1.0 - F0_GLASS) * pow(1.0 - abs(dot(dir, n)), 5.0);
                    if (draw2(DIM_PANE + filters).x < fr) {
                        // Mirror, chosen with probability fr and weighted 1/fr:
                        // the throughput is exactly unchanged. Glass gets the
                        // same glitter path water has.
                        if (depth == 0u) { shadow_term = 1.0; }
                        dir = reflect(dir, n);
                        org = org_bias + dir * 1e-3;
                        // A pane is flat, so it reflects as precisely as
                        // whatever it was handed: a camera ray keeps its sharp
                        // sun, a cosine bounce cannot be made sharp by being
                        // mirrored.
                        lobe = select(LOBE_ROUGH, LOBE_SHARP, lobe == LOBE_SHARP);
                        nee_prev = false;
                    } else {
                        // Straight through, thin-pane: no refraction bend, just
                        // the colour. An alpha-0 texel passes untouched; a
                        // stained one passes its share of the glass colour.
                        //
                        // `lobe` and `nee_prev` carry over untouched, because a
                        // pane the ray passes through is not a lobe at all --
                        // the direction is the one the vertex behind it already
                        // sampled the sun and the light list for.
                        thru *= mix(vec3<f32>(1.0), c.rgb, c.a);
                        org = p - n * (1.0 / 128.0) + dir * 1e-3;
                    }
                    // Both halves hold their mip: a pane blurs neither what it
                    // reflects nor what is behind it. One standing in water has
                    // water on both sides.
                    let immersed = underwater && (flags & FLAG_WATERLOGGED) != 0u;
                    seg = select(SEG_SPECULAR, SEG_WATER, immersed);
                    ahead = knobs.max_dist;
                    under = immersed;
                    // Deliberately no depth increment: a window does not spend
                    // a bounce.
                    continue;
                }
                // A frame-line texel at full alpha is solid matter: fall
                // through and shade it as an ordinary opaque hit.
            }

            let thin = (flags & FLAG_THIN) != 0u && knobs.leaf_transmission > 0.0;
            // Below a level surface the sun comes from where that bends it to.
            let deep = underwater && body.level;
            let below = select(0.0, max(body.top - p.y, 0.0), underwater);
            var sdir = ldir;
            if (deep && ldir.y > 0.0) { sdir = sun_below(ldir); }
            let ndl = dot(n, sdir);
            var lit = vec3<f32>(0.0);
            if ((ndl > 0.0 || (thin && ndl < 0.0)) && !(deep && ldir.y <= 0.0)) {
                // A vertex facing away needs no shadow ray: its cosine is zero.
                // A thin leaf is the exception: the sun behind it lights its
                // front through the transmission lobe, and the ray starts on
                // whichever side of the leaf faces the sun. One ray serves both
                // lobes -- reflection owns the front hemisphere, transmission
                // the back, so exactly one cosine is nonzero and nothing counts
                // the sun twice.
                let side = select(-1.0, 1.0, ndl > 0.0);
                // The shadow ray does not bend at the surface: a second one from
                // there on costs half as much again as the whole of the rest,
                // to move shadows under water by less than their depth.
                lit = shadow_vis(trace(
                    p + n * (side / 128.0) + ldir * 1e-3, ldir, 512.0, 512u, true, underwater, true)) * far_sun(p);
                if (deep) {
                    // The beam is as much wider in the water as it is steeper,
                    // and what it hits level gets what it would have without.
                    let path = below / sdir.y;
                    lit *= pow(body.tint, vec3<f32>(path / knobs.water_clarity)) * (ldir.y / sdir.y);
                    if (lobe != LOBE_SAMPLED && luminance(lit) > 0.0) {
                        let s = p.xz + sdir.xz * path;
                        lit *= caustic(s, path, water_fetch(s), path_t * knobs.pixel_cone);
                    }
                } else if (underwater) {
                    // In the side of a fall there is no telling where it bent.
                    lit *= pow(body.tint, vec3<f32>((below / max(ldir.y, 0.05)) / knobs.water_clarity));
                }
            }
            if (depth == 0u) { shadow_term = luminance(lit); }
            let sun_cos = max(ndl, 0.0)
                + select(0.0, knobs.leaf_transmission * max(-ndl, 0.0), thin);
            radiance += gate * thru * alb * sun_cos * lit
                * knobs.sun_intensity * knobs.sun_color;
            if ((flags & FLAG_EMISSIVE) != 0u && !nee_prev) {
                radiance += gate * thru * shade_glow(cur, p, mip, alb) * mat_pbr(cur.material).w * 3.0;
            }

            // Block lights, sampled the way the sun is: one shadow ray per
            // vertex, at an emitter RIS picks from the list.
            var nee_ran = false;
            if (knobs.emissive_intensity > 0.0 && emitter_count() > 0u) {
                var around = body;
                around.wet = underwater;
                radiance += gate * thru * sample_emitters(
                    p, n, alb, org_bias, luminance(thru), draw2(DIM_PATH + depth * 4u + 3u), &seed, around);
                nee_ran = true;
            }

            if (underwater && (!body.level || (depth >= nb && lobe != LOBE_SAMPLED))) {
                // Nothing will go and look for the sky from here, so the
                // unshadowed one stands in for it.
                let sky_att = pow(body.tint, vec3<f32>(below / knobs.water_clarity));
                radiance += gate * thru * alb * analytic_ambient(n) * sky_att;
                break;
            }

            if (depth >= nb) { break; }

            thru *= alb;

            if (deep && depth < 2u && frame.index >= WET_EVERY) {
                // Light between the bed and the water is soft and dim, and costs
                // as much again as everything else. Like the haze, whole tiles
                // take turns at it, for as much more each time.
                let tile = pcg((gid.x >> 3u) + (gid.y >> 3u) * 4099u + 77u);
                if ((frame.index + tile) % WET_EVERY != 0u) { break; }
                thru *= f32(WET_EVERY);
            }

            if (depth >= 2u) {
                // Russian roulette from the third bounce ray on. The upper
                // bound is 1.0, not 0.95: survival division must never be able
                // to push the throughput above one. Water vertices never reach
                // this point: their continuation weight is exactly one.
                let q = clamp(max(thru.r, max(thru.g, thru.b)), 0.05, 1.0);
                if (rand(&seed) >= q) { break; }
                thru /= q;
            }

            let u = draw2(DIM_PATH + depth * 4u + 1u);
            let r = sqrt(u.x);
            let phi = 2.0 * PI * u.y;
            let m = onb(n);
            dir = normalize(
                m[0] * (r * cos(phi)) + m[1] * (r * sin(phi)) + m[2] * sqrt(max(1.0 - u.x, 0.0)),
            );
            org = org_bias + dir * 1e-3;
            // The sun in this direction was already taken by the shadow ray
            // above, so nothing downstream may add the disc for it again.
            lobe = LOBE_SAMPLED;
            disc_share = 1.0;
            nee_prev = nee_ran;
            if (underwater) {
                seg = SEG_WATER;
                // What the water here glows with came down through the rest.
                if (depth < 2u) { body.glow *= pow(body.tint, vec3<f32>(below / knobs.water_clarity)); }
                ahead = max(wet_reach(org, dir, body.top), 1e-3);
            } else {
                ahead = 512.0;
            }
            under = underwater;
            depth += 1u;
        }
        color = radiance;
    }

    if (away) {
        // The ring answers only what the voxels could not: a ray that left the
        // window without hitting anything. An exhausted ray is excluded -- it
        // ran out of steps inside dense geometry, so the world did not end there
        // and crediting it with distant terrain would put a mountain inside a
        // canopy.
        var far: HzHit;
        far.hit = false;
        if (!h.exhausted && knobs.horizon_enabled != 0u && knobs.debug_mode != 8u) {
            far = march_horizon(away_org, away_dir, 0.0, HZ_OPEN_SKY);
        }
        var seen = away_sky;
        if (far.hit) {
            let hzl = sample_sun(knobs, sun_u);
            seen = shade_horizon(far, away_org, away_dir, hzl, draw2(DIM_RIPPLE + away_depth));
            if (away_depth > 0u) {
                // The haze in front of the camera is put over everything below;
                // that in front of a reflection belongs in it.
                let clear = exp(-fog_optical_depth(knobs, away_org, away_dir, far.t));
                seen = mix(fog_inscatter(knobs, away_dir), seen, clear);
            }
        }
        color += away_thru * seen;
        if (h.material == 0u && away_depth == 0u && !wet) {
            hz = far;
            h.steps += far.steps;
            if (far.hit) {
                albedo = far.albedo;
                seen_n = far.normal;
                seen_t = far.t;
                seen_c = far.albedo;
                shadow_term = select(0.0, 1.0, dot(far.normal, sample_sun(knobs, sun_u)) > 0.0);
            }
        }
    }

    // Aerial perspective over the primary segment only. Bounce segments are
    // short and stay unfogged; making them participate is the volumetric
    // milestone, not this one. Mode 8 shows raw indirect radiance, so it stays
    // unfogged too.
    //
    // The distance is not `h.t`: a ray that hit nothing has no far plane, and
    // stopping the integral at `max_dist` is what left a flat, half-transparent
    // band under the horizon and a ruler-straight edge where it met the sky.
    // Integrating into open atmosphere instead saturates a descending ray to
    // pure haze and leaves a climbing one alone, because its integral converges.
    // `h.t` itself is left untouched -- the mip and biome debug views read it.
    var fog_t = h.t;
    if (h.material == 0u && !h.exhausted) {
        fog_t = select(HZ_OPEN_SKY, hz.t, hz.hit);
    }
    if (knobs.debug_mode != 8u && !wet) {
        let tau = fog_optical_depth(knobs, ro, rd, fog_t);
        let tr = exp(-tau);
        color = color * tr;
        let behind = color;
        // With the traced estimator off, both halves stay analytic and
        // unshadowed: exact, free, noiseless, and wrong in exactly one way --
        // haze that terrain cannot darken. That is the cheap preview path. Below
        // a thousandth of an optical depth the whole in-scatter is invisible and
        // the rays would be pure cost, so the analytic form covers that too.
        if (knobs.volumetric_samples == 0u || tau <= 1e-4) {
            color += fog_inscatter(knobs, rd) * (1.0 - tr);
        } else {
            // A sample landing exactly on the surface the ray ended at would
            // start its shadow ray inside that surface; a centimetre short keeps
            // it in open air.
            let span = max(fog_t - 0.01, 0.0);
            color += fog_glow(ro, rd, span, tau, &seed);
            // Haze is smooth and dim, and tracing it every frame was a third of
            // a forest's cost for next to none of its noise. So after the first
            // few frames, which are all a moving camera ever shows, each tile
            // traces it one frame in four at four times the weight. Whole tiles,
            // because a warp is as slow as its busiest lane.
            var weight = 1.0;
            if (frame.index >= HAZE_EVERY) {
                let tile = pcg((gid.x >> 3u) + (gid.y >> 3u) * 4099u);
                let turn = (frame.index + tile) % HAZE_EVERY == 0u;
                weight = select(0.0, f32(HAZE_EVERY), turn);
                // Consecutive points for the frames that do trace, or the
                // sequence loses its even spread.
                smp_index = HAZE_EVERY - 1u + frame.index / HAZE_EVERY;
            }
            if (weight > 0.0) {
                color += fog_haze(ro, rd, span, tau) * weight;
            }
        }
        haze = color - behind;
    }

    let sky = h.material == 0u && !hz.hit && !wet;
    pack_guide(pixel, seen_c, select(1.0 / max(seen_t, 1e-2), 0.0, sky), seen_n);

    switch knobs.debug_mode {
        case 1u: { color = h.normal * 0.5 + 0.5; }
        case 2u: { color = albedo; }
        case 3u: { color = vec3<f32>(f32(h.steps) / 512.0); }
        // Sun visibility: white = lit, red = occluded, blue = sky.
        case 4u: {
            if (h.material == 0u) {
                color = vec3<f32>(0.2, 0.3, 0.7);
            } else {
                color = mix(vec3<f32>(0.8, 0.1, 0.1), vec3<f32>(1.0), shadow_term);
            }
        }
        // Model complexity: grey one box, green two, blue three or four,
        // yellow anything past that.
        case 5u: {
            let n = mat_elem_count(h.material);
            if (n == 0u) { color = vec3<f32>(0.0); }
            else if (n == 1u) { color = vec3<f32>(0.5); }
            else if (n == 2u) { color = vec3<f32>(0.1, 0.8, 0.2); }
            else if (n <= 4u) { color = vec3<f32>(0.2, 0.4, 1.0); }
            else { color = vec3<f32>(1.0, 0.9, 0.1); }
        }
        case 6u: {
            color = biome_tint(TINT_GRASS, h.material, ro + rd * h.t);
        }
        // Mip level, dark to bright over the whole chain.
        case 7u: { color = vec3<f32>(lod / MAX_LOD); }
        default: {}
    }

    // Exposure and tonemapping live in post.wgsl, so what lands here is scene
    // radiance: re-grading a converged image costs a post pass, not 400 samples.
    var sum = vec4<f32>(color, 1.0);
    var prev = vec4<f32>(0.0);
    if (frame.reset == 0u) {
        prev = accum[pixel];
        sum += prev;
    }
    accum[pixel] = sum;

    // Welford's M2 for this pixel's luminance, which is what the convergence
    // meter turns into a standard error. Welford wants a running mean as well,
    // but both means it needs are already in `accum` -- luminance is linear, so
    // the mean of the luminances is the luminance of the mean -- and that is
    // what keeps the whole meter down to one f32 per pixel.
    var m2 = 0.0;
    if (frame.reset == 0u) {
        let x = luminance(color);
        let mean_old = luminance(prev.rgb) / prev.a;
        let mean_new = luminance(sum.rgb) / sum.a;
        m2 = lum_m2[pixel] + (x - mean_old) * (x - mean_new);
    }
    lum_m2[pixel] = m2;
    var hz_sum = vec4<f32>(haze, 0.0);
    if (frame.reset == 0u) {
        let old = haze_accum[pixel];
        let x = luminance(haze);
        hz_sum = vec4<f32>(old.rgb + haze, 0.0);
        hz_sum.a = old.a + (x - luminance(old.rgb) / prev.a) * (x - luminance(hz_sum.rgb) / sum.a);
    }
    haze_accum[pixel] = hz_sum;

    textureStore(out_tex, vec2<i32>(gid.xy), vec4<f32>(sum.rgb / max(sum.a, 1.0), 1.0));
}
