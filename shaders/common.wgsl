#define_import_path mcrender::common

// Layout must match GpuKnobs in knobs.rs. encase derives the Rust side from WGSL
// rules, so the two agree by construction rather than by hand-counting padding.
//
// Everything here feeds the trace pass, so a change to any field invalidates
// accumulated samples. Anything that can be re-graded after the fact belongs in
// `Post` instead.
const DRY: f32 = -1.0e30;

struct Knobs {
    cam_pos: vec3<f32>,
    cam_fwd: vec3<f32>,
    cam_right: vec3<f32>,
    cam_up: vec3<f32>,
    sun_dir: vec3<f32>,
    /// Blackbody colour of the sun at the chosen temperature, luminance-normalised.
    sun_color: vec3<f32>,
    ground_albedo: vec3<f32>,
    fog_tint: vec3<f32>,
    /// Offset of the cloud noise domain. A stills tool wants to *place* the
    /// clouds, not animate them: an animated field would never converge.
    cloud_wind: vec2<f32>,
    tan_half_fov: f32,
    sun_intensity: f32,
    /// cos of the sun's angular radius, for the disc test and for sampling.
    sun_cos_radius: f32,
    /// Solid angle of the disc. Radiance is intensity/solid_angle, so widening
    /// the sun softens shadows without changing how much light arrives.
    sun_solid_angle: f32,
    /// The same pair for the disc a stochastic mirror is allowed to see, which
    /// is wider so that catching it is not a once-in-10^5 event. Never narrower
    /// than the real disc; see `sun_disc_soft`.
    spec_sun_cos_radius: f32,
    spec_sun_solid_angle: f32,
    sky_intensity: f32,
    turbidity: f32,
    max_dist: f32,
    pixel_cone: f32,
    lod_bias: f32,
    tint_strength: f32,
    tint_saturation: f32,
    alpha_cutoff: f32,
    fog_density: f32,
    /// Reciprocal of the fog scale height.
    fog_falloff: f32,
    fog_base: f32,
    fog_g: f32,
    cloud_coverage: f32,
    cloud_density: f32,
    cloud_base: f32,
    cloud_thickness: f32,
    cloud_scale: f32,
    /// Steepness of the waves on open water, 0 = mirror-flat. Smaller water is
    /// calmer by itself; see `water_surface`.
    wave_amplitude: f32,
    /// Wavelength of the longest wave on open water, in blocks.
    wave_scale: f32,
    /// Placement of the wave field, like `cloud_wind`: place, don't animate.
    wave_phase: f32,
    /// Metres of water after which the biome tint has applied once.
    water_clarity: f32,
    /// Radius of the thin-lens aperture, in blocks. 0 is a pinhole and skips
    /// the lens entirely; the UI toggle lands here as exactly that zero.
    dof_aperture: f32,
    /// Distance to the plane in perfect focus, in blocks along the view axis.
    dof_focus: f32,
    /// Artistic multiplier on the shadowed solar in-scatter. 1 is physical.
    volumetric_intensity: f32,
    /// Multiplier on the light the emitter list casts; 0 is the off switch.
    emissive_intensity: f32,
    /// Fraction of sunlight a leaf passes through; 0 restores opaque foliage.
    leaf_transmission: f32,
    debug_mode: u32,
    /// Indirect bounces per path. 0 falls back to the analytic ambient.
    gi_bounces: u32,
    /// Whether camera rays that escape the voxel window consult the horizon
    /// ring. Off leaves them on the sky dome, as before the ring existed.
    horizon_enabled: u32,
    /// Height of the water surface over the camera, or DRY out of water.
    cam_water: f32,
    /// Shadowed fog samples per camera ray per frame. 0 is the off switch: the
    /// unshadowed analytic lobe runs instead, exactly as before shafts existed.
    volumetric_samples: u32,
}

/// Layout must match GpuPost in knobs.rs.
///
/// These are applied after accumulation, so moving any of them re-grades the
/// image already converged rather than throwing it away.
struct Post {
    exposure: f32,
    bloom_intensity: f32,
    bloom_radius: f32,
    vignette: f32,
    agx_offset: f32,
    agx_slope: f32,
    agx_power: f32,
    agx_saturation: f32,
    debug_mode: u32,
    denoise: u32,
}

/// The only per-frame volatiles, kept out of `Knobs` so accumulation can reset on
/// one equality test against last frame's knobs.
struct Frame {
    index: u32,
    /// Non-zero discards whatever is in the accumulation buffer.
    reset: u32,
}

const PI: f32 = 3.14159265359;
const INV_4PI: f32 = 0.079577471;

fn luminance(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

// ---------------------------------------------------------------------------
// Sampling
// ---------------------------------------------------------------------------

/// PCG hash. A multiply-xorshift, not a float-fract trick: the fract hashes below
/// are fine for noise fields but correlate visibly when used as a sample source,
/// and correlated samples show up as structured blotches that never average out.
fn pcg(v: u32) -> u32 {
    let s = v * 747796405u + 2891336453u;
    let w = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (w >> 22u) ^ w;
}

fn rand(state: ptr<function, u32>) -> f32 {
    *state = pcg(*state);
    return f32(*state) * 2.3283064e-10;
}

/// Owen scrambling as a hash (Laine-Karras, Vegdahl's constants), on a value
/// whose bits are already reversed.
fn owen_rev(v: u32, seed: u32) -> u32 {
    var x = v ^ (v * 0x3d20adeau);
    x += seed;
    x *= (seed >> 16u) | 1u;
    x ^= x * 0x05526c56u;
    x ^= x * 0x53a22864u;
    return x;
}

/// Point `index` of a 2D Sobol sequence, shuffled and scrambled by `seed` (Burley
/// 2020). White noise clumps and leaves gaps, so its error falls as 1/sqrt(N);
/// any run of 2^k of these fills the square evenly, and smooth light converges
/// faster than that. Each seed is an independent sequence, so every use of one
/// needs its own or the two are correlated.
fn sobol2(index: u32, seed: u32) -> vec2<f32> {
    let k = reverseBits(owen_rev(reverseBits(index), seed));
    // The second dimension's matrix is Pascal's triangle mod 2, which factors
    // into these five shifts. The first dimension's is the identity.
    var v = k;
    v ^= v >> 16u;
    v ^= (v >> 8u) & 0x00ff00ffu;
    v ^= (v >> 4u) & 0x0f0f0f0fu;
    v ^= (v >> 2u) & 0x33333333u;
    v ^= (v >> 1u) & 0x55555555u;
    let x = reverseBits(owen_rev(k, pcg(seed ^ 0xa511e9b3u)));
    let y = reverseBits(owen_rev(v, pcg(seed ^ 0x63d83595u)));
    // Top 24 bits: a u32 near the top rounds to exactly 1.0 as a float.
    return vec2<f32>(f32(x >> 8u), f32(y >> 8u)) * 5.9604645e-8;
}

/// The R2 low-discrepancy sequence (Roberts 2018).
///
/// Used for the subpixel offset because white noise converges as 1/sqrt(N) and
/// leaves visible clumping for the first few hundred samples, which is the whole
/// range an interactive preview ever reaches.
fn r2(n: u32) -> vec2<f32> {
    return fract(vec2<f32>(0.5) + vec2<f32>(0.7548776662, 0.5698402910) * f32(n));
}

// ---------------------------------------------------------------------------
// Noise
// ---------------------------------------------------------------------------

fn hash21(p: vec2<f32>) -> f32 {
    var q = fract(vec2<f32>(p) * vec2<f32>(0.1031, 0.1030));
    q += dot(q, q.yx + 33.33);
    return fract((q.x + q.y) * q.x);
}

fn hash31(p: vec3<f32>) -> f32 {
    var q = fract(p * vec3<f32>(0.1031, 0.1030, 0.0973));
    q += dot(q, q.zyx + 31.32);
    return fract((q.x + q.y) * q.z);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    // Quintic fade: C2 continuous, so FBM terrain has no visible grid creases.
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn value_noise3(p: vec3<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let c000 = hash31(i + vec3<f32>(0.0, 0.0, 0.0));
    let c100 = hash31(i + vec3<f32>(1.0, 0.0, 0.0));
    let c010 = hash31(i + vec3<f32>(0.0, 1.0, 0.0));
    let c110 = hash31(i + vec3<f32>(1.0, 1.0, 0.0));
    let c001 = hash31(i + vec3<f32>(0.0, 0.0, 1.0));
    let c101 = hash31(i + vec3<f32>(1.0, 0.0, 1.0));
    let c011 = hash31(i + vec3<f32>(0.0, 1.0, 1.0));
    let c111 = hash31(i + vec3<f32>(1.0, 1.0, 1.0));
    let x00 = mix(c000, c100, u.x);
    let x10 = mix(c010, c110, u.x);
    let x01 = mix(c001, c101, u.x);
    let x11 = mix(c011, c111, u.x);
    return mix(mix(x00, x10, u.y), mix(x01, x11, u.y), u.z);
}

fn fbm(p: vec2<f32>, octaves: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var freq = p;
    for (var i = 0; i < octaves; i++) {
        sum += amp * value_noise(freq);
        freq *= 2.02;
        amp *= 0.5;
    }
    return sum;
}

/// Normalised to roughly 0..1: the raw sum tops out at 1 - 2^-octaves, and the
/// cloud coverage knob is a threshold against it, so the range has to be stable
/// as octave count changes.
fn fbm3(p: vec3<f32>, octaves: i32) -> f32 {
    var sum = 0.0;
    var amp = 0.5;
    var norm = 0.0;
    var freq = p;
    for (var i = 0; i < octaves; i++) {
        sum += amp * value_noise3(freq);
        norm += amp;
        // Irrational-ish lacunarity keeps octaves from re-aligning on the lattice.
        freq = freq * 2.03 + vec3<f32>(17.3, 9.1, 23.7);
        amp *= 0.5;
    }
    return sum / max(norm, 1e-5);
}

// ---------------------------------------------------------------------------
// Scattering
// ---------------------------------------------------------------------------

/// Henyey-Greenstein phase function, normalised over the sphere.
///
/// `c` is `dot(ray_direction, direction_towards_the_light)` -- the ray marching
/// away from the camera, the light vector pointing at the source. Under that
/// convention and the minus sign below, positive `g` is forward scattering, so
/// the bright lobe sits around the sun when looking towards it.
///
/// Worth stating because the sign is genuinely ambiguous in the wild: the
/// Nishita/O'Neil lineage keeps this same denominator but feeds it the opposite
/// cosine, and therefore wants g in -0.75..-0.999 for the identical effect.
fn henyey_greenstein(g: f32, c: f32) -> f32 {
    let g2 = g * g;
    let d = 1.0 + g2 - 2.0 * g * c;
    return INV_4PI * (1.0 - g2) / max(d * sqrt(max(d, 1e-6)), 1e-6);
}
