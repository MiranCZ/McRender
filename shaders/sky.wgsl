#define_import_path mcrender::sky

#import mcrender::common::{Knobs, PI, henyey_greenstein}

// ---------------------------------------------------------------------------
// Preetham analytic daylight
// ---------------------------------------------------------------------------
//
// Preetham, Shirley & Smits, "A Practical Analytic Model for Daylight" (1999).
// Hosek-Wilkie is the better model but ships ~1500 fitted coefficients; Preetham
// is closed-form in turbidity alone, and at the scales this renderer works at the
// difference is a slightly different horizon gradient, not a different image.
//
// The model returns *luminance* in kcd/m^2 through a CIE xyY chromaticity, which
// is why the output has to be scaled into render units rather than used directly.

struct Perez {
    a: f32,
    b: f32,
    c: f32,
    d: f32,
    e: f32,
}

/// F(theta, gamma) = (1 + A e^(B/cos theta)) (1 + C e^(D gamma) + E cos^2 gamma)
///
/// `cos_theta` is floored rather than clamped to zero: B is negative for every
/// turbidity in range, so e^(B/cos) tends to 0 at the horizon and the first
/// bracket collapses to 1 -- a finite value, but only if the division is finite.
fn perez_f(p: Perez, cos_theta: f32, gamma: f32) -> f32 {
    let ct = max(cos_theta, 0.008);
    let cg = cos(gamma);
    return (1.0 + p.a * exp(p.b / ct)) * (1.0 + p.c * exp(p.d * gamma) + p.e * cg * cg);
}

fn xyY_to_rgb(x: f32, y: f32, big_y: f32) -> vec3<f32> {
    let yy = max(y, 1e-4);
    let xyz = vec3<f32>(x * big_y / yy, big_y, (1.0 - x - y) * big_y / yy);
    return vec3<f32>(
        dot(vec3<f32>(3.2404542, -1.5371385, -0.4985314), xyz),
        dot(vec3<f32>(-0.9692660, 1.8760108, 0.0415560), xyz),
        dot(vec3<f32>(0.0556434, -0.2040259, 1.0572252), xyz),
    );
}

/// The normalisation denominator `1 + A_Y e^(B_Y)` passes through zero at
/// T = 1.643 and is negative below it, so the whole dome inverts. It is still
/// only 0.077 at T = 1.8, where the horizon comes out thirteen times the zenith;
/// 2.0 keeps a usable margin. This is the binding constraint, not the sign of B
/// -- that only turns at T = 1.2, well below anything reachable here.
const MIN_TURBIDITY: f32 = 2.0;
const MAX_TURBIDITY: f32 = 12.0;

/// Maps the model's kcd/m^2 into render units, chosen so a clear noon zenith
/// lands near 1.0 and the `sky_intensity` knob starts at unity.
const SKY_UNIT: f32 = 0.02;

/// Sky radiance along `rd`, sun disc excluded.
///
/// Below the horizon the Perez term saturates at its horizon value, and what is
/// returned instead is that value dimmed by the ground albedo -- which is what a
/// distant haze-covered ground actually looks like from a scenery camera.
fn sky_dome(k: Knobs, rd: vec3<f32>) -> vec3<f32> {
    let t = clamp(k.turbidity, MIN_TURBIDITY, MAX_TURBIDITY);
    // The model is only defined for a sun above the horizon; the twilight factor
    // below carries it the rest of the way down.
    let sun_y = clamp(k.sun_dir.y, 0.0, 1.0);
    let theta_s = acos(sun_y);
    let gamma = acos(clamp(dot(normalize(rd), k.sun_dir), -1.0, 1.0));

    let p_y = Perez(0.1787 * t - 1.4630, -0.3554 * t + 0.4275, -0.0227 * t + 5.3251,
                    0.1206 * t - 2.5771, -0.0670 * t + 0.3703);
    let p_x = Perez(-0.0193 * t - 0.2592, -0.0665 * t + 0.0008, -0.0004 * t + 0.2125,
                    -0.0641 * t - 0.8989, -0.0033 * t + 0.0452);
    let p_z = Perez(-0.0167 * t - 0.2608, -0.0950 * t + 0.0092, -0.0079 * t + 0.2102,
                    -0.0441 * t - 1.6537, -0.0109 * t + 0.0529);

    let chi = (4.0 / 9.0 - t / 120.0) * (PI - 2.0 * theta_s);
    let yz = max((4.0453 * t - 4.9710) * tan(chi) - 0.2155 * t + 2.4192, 0.0);

    let s1 = theta_s;
    let s2 = s1 * s1;
    let s3 = s2 * s1;
    let t2 = t * t;
    let xz = (0.00166 * s3 - 0.00375 * s2 + 0.00209 * s1) * t2
        + (-0.02903 * s3 + 0.06377 * s2 - 0.03202 * s1 + 0.00394) * t
        + (0.11693 * s3 - 0.21196 * s2 + 0.06052 * s1 + 0.25886);
    let zz = (0.00275 * s3 - 0.00610 * s2 + 0.00317 * s1) * t2
        + (-0.04214 * s3 + 0.08970 * s2 - 0.04153 * s1 + 0.00516) * t
        + (0.15346 * s3 - 0.26756 * s2 + 0.06670 * s1 + 0.26688);

    let cos_theta = max(rd.y, 0.0);
    let ratio_y = perez_f(p_y, cos_theta, gamma) / perez_f(p_y, 1.0, theta_s);
    let ratio_x = perez_f(p_x, cos_theta, gamma) / perez_f(p_x, 1.0, theta_s);
    let ratio_z = perez_f(p_z, cos_theta, gamma) / perez_f(p_z, 1.0, theta_s);

    var rgb = xyY_to_rgb(xz * ratio_x, zz * ratio_z, yz * ratio_y) * SKY_UNIT;
    // The chromaticity ratios can push a channel slightly negative near the
    // horizon at high turbidity; that is fit error, not light.
    rgb = max(rgb, vec3<f32>(0.0));

    // Twilight: the model has no night, so fade it out as the sun sets and leave
    // a dim blue floor rather than a black hole where the sky was.
    let twilight = smoothstep(-0.14, 0.05, k.sun_dir.y);
    rgb = rgb * twilight + vec3<f32>(0.004, 0.006, 0.014) * (1.0 - twilight);

    let ground = rgb * k.ground_albedo;
    return mix(ground, rgb, smoothstep(-0.015, 0.015, rd.y)) * k.sky_intensity;
}

// ---------------------------------------------------------------------------
// The sun
// ---------------------------------------------------------------------------

/// The rgba16float ceiling is 65504, and an Inf here would reach the bloom
/// chain's Karis average as `Inf * 0` and turn the whole glow into NaN. Leaves
/// headroom under 65504 for a strongly tinted `sun_color`, whose brightest
/// channel reaches 2.7 at the coldest colour temperature the UI offers.
const SUN_RADIANCE_CAP: f32 = 60000.0;

/// Radiance of the solar disc.
///
/// The shading convention folds the Lambertian 1/pi into `sun_intensity`, so
/// the irradiance the knob actually delivers is E = pi * intensity, and the
/// disc a mirror or the camera sees must be L = E / omega = pi * intensity /
/// omega to be the same sun -- without the pi, glitter reads a factor of three
/// too dim against the diffuse light it sits on. Widening the disc dims it in
/// exact proportion, so the angular-diameter knob softens shadows without
/// changing how much light reaches the ground -- but note the cap *binds* for
/// small suns (0.53 degrees at intensity 3 computes ~1.4e5): below ~0.9
/// degrees the visible disc saturates while its lighting effect keeps scaling.
/// That is the price of an f16 output target, stated rather than hidden. The
/// cap is applied to the tinted vector rather than to the scalar -- capping `l`
/// first would let a warm sun push a channel past f16 range.
fn sun_radiance(k: Knobs) -> vec3<f32> {
    let l = k.sun_intensity * PI / max(k.sun_solid_angle, 1e-7);
    return min(k.sun_color * l, vec3<f32>(SUN_RADIANCE_CAP));
}

fn sun_disc(k: Knobs, rd: vec3<f32>) -> vec3<f32> {
    if (dot(rd, k.sun_dir) < k.sun_cos_radius) {
        return vec3<f32>(0.0);
    }
    return sun_radiance(k);
}

/// The disc as a *stochastic* mirror is allowed to see it: the same irradiance,
/// spread over a cone wide enough for the estimator to find.
///
/// A delta lobe gives sun sampling nothing to aim at, so the disc has to be
/// caught by the ray itself. At half a degree that is one hit in 10^5 carrying
/// 60000 radiance against an image mean near 1, and an average of those does
/// not converge at any sample count anyone will render -- it converges to a
/// field of pixels that have caught it once and pixels that have not, which is
/// what a white dot is. Raising the sample count recruits more of them.
///
/// Widening to omega' and dimming by exactly omega/omega' leaves the irradiance
/// the surface receives untouched and divides the variance by that same factor.
/// What it spends is the sharpness of the sun's reflected *image*, which is the
/// one thing a wind-rippled surface does not have. A flat mirror keeps the real
/// disc: there the reflection is a stable image, every sample agrees, and there
/// is no variance to spend anything on.
fn sun_disc_soft(k: Knobs, rd: vec3<f32>) -> vec3<f32> {
    if (dot(rd, k.sun_dir) < k.spec_sun_cos_radius) {
        return vec3<f32>(0.0);
    }
    let l = k.sun_intensity * PI / max(k.spec_sun_solid_angle, 1e-7);
    return min(k.sun_color * l, vec3<f32>(SUN_RADIANCE_CAP));
}

/// Branchless orthonormal basis (Duff et al. 2017). Columns are tangent,
/// bitangent, `n`.
fn onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    return mat3x3<f32>(
        vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x),
        vec3<f32>(b, s + n.y * n.y * a, -n.y),
        n,
    );
}

/// A direction uniformly distributed over the sun's spherical cap.
///
/// This is the whole soft-shadow mechanism: one sample per frame per pixel,
/// averaged by the accumulation buffer. A penumbra is the fraction of the cap
/// that the occluder covers, which is exactly what the average converges to.
fn sample_sun(k: Knobs, u: vec2<f32>) -> vec3<f32> {
    let cos_t = mix(k.sun_cos_radius, 1.0, u.x);
    let sin_t = sqrt(max(0.0, 1.0 - cos_t * cos_t));
    let phi = 2.0 * PI * u.y;
    let basis = onb(k.sun_dir);
    return normalize(basis[0] * (cos(phi) * sin_t) + basis[1] * (sin(phi) * sin_t) + basis[2] * cos_t);
}

// ---------------------------------------------------------------------------
// Height fog
// ---------------------------------------------------------------------------

/// The haze profile is
///
///     rho(y) = density * e^(-max(y - base, 0) * falloff)
///
/// which is exponential above `fog_base` and *uniform* below it: a well-mixed
/// boundary layer under an inversion, the shape the atmosphere actually has.
/// A bare exponential in y grows without bound downward instead, and the growth
/// is not a rounding detail -- at 34 blocks of scale height a camera in a cave
/// sits in air thirteen times thicker than the surface, and at the world floor
/// in air forty times thicker.
///
/// One homogeneous piece of a ray: `dens` is the density where the piece
/// starts, `rate` how fast that density falls along it (exactly zero inside the
/// mixed layer), `len` its length in blocks.
struct FogSeg {
    dens: f32,
    rate: f32,
    len: f32,
}

struct FogSplit {
    first: FogSeg,
    second: FogSeg,
}

/// Optical depth of one piece.
///
/// The exponents are clamped, and the reason is one specific product: a camera
/// far above the layer underflows `dens` to exactly zero, a ray pointing down
/// overflows the integral to infinity, and `0 * Inf` is NaN -- which then
/// spreads through the whole pixel. Clamping keeps both factors finite and
/// non-zero, which is cheaper and less fragile than testing for NaN after.
fn fog_seg_tau(s: FogSeg) -> f32 {
    // The rate -> 0 limit of (1 - e^(-rate t))/rate is t, and near zero the
    // expression loses every significant digit to cancellation. A mixed-layer
    // piece takes this branch by construction rather than by luck: its rate is
    // literally zero.
    let integral = select((1.0 - exp(clamp(-s.rate * s.len, -80.0, 80.0))) / s.rate, s.len, abs(s.rate) < 1e-5);
    return s.dens * max(integral, 0.0);
}

/// Distance into the piece at which its optical depth reaches `tau`: the exact
/// inverse of `fog_seg_tau`, which is what keeps the sampler and the integral
/// from disagreeing -- a disagreement is a bias with no symptom.
///
/// tau(t) = dens (1 - e^-rate*t)/rate, so e^-rate*t = 1 - tau * rate / dens. A
/// climbing ray has tau < dens/rate, which keeps the argument positive; a
/// descending one pushes it above 1, and the negative logarithm that follows is
/// the answer rather than an error.
fn fog_seg_invert(s: FogSeg, tau: f32) -> f32 {
    let x = 1.0 - tau * s.rate / max(s.dens, 1e-30);
    let t = select(-log(max(x, 1e-30)) / s.rate, tau / max(s.dens, 1e-30), abs(s.rate) < 1e-5);
    return clamp(t, 0.0, s.len);
}

/// Cuts [0, t] at the top of the mixed layer, so each piece is either uniform
/// or exponential and the integral and the sampler walk the same two.
fn fog_split(k: Knobs, ro: vec3<f32>, rd: vec3<f32>, t: f32) -> FogSplit {
    // Classified a hair along the ray rather than at the origin, so a camera
    // standing exactly on the inversion takes the regime it is heading into.
    let above = (ro.y + rd.y * 1e-3) >= k.fog_base;
    // Where the ray meets the inversion. A crossing at or behind the origin is a
    // ray heading away from the plane, which keeps the whole segment in the
    // regime it started in.
    var tc = t;
    if (abs(rd.y) > 1e-6) {
        let c = (k.fog_base - ro.y) / rd.y;
        tc = select(t, clamp(c, 0.0, t), c > 0.0);
    }
    // The -60 floor is load-bearing where a plain -80 would not be: rays that hit
    // nothing integrate into open atmosphere, so the integral reaches 1e34
    // routinely and the product is exactly the `0 * Inf` above. At -80 a camera
    // far above a thin layer lands the density in the denormal range, which a
    // GPU that flushes denormals turns into that zero. e^-60 is already
    // radiometrically nothing and stays a normal float for any usable density.
    // The ceiling is 0 because the mixed layer is the densest the haze ever gets.
    let d_start = k.fog_density * exp(clamp(-max(ro.y - k.fog_base, 0.0) * k.fog_falloff, -60.0, 0.0));
    let a = rd.y * k.fog_falloff;
    // Whichever way the ray crossed, the second piece starts on the inversion,
    // where the density is `fog_density` by definition.
    return FogSplit(
        FogSeg(d_start, select(a, 0.0, !above), tc),
        FogSeg(k.fog_density, select(0.0, a, !above), t - tc),
    );
}

/// Optical depth along the ray, integrated in closed form over both pieces.
fn fog_optical_depth(k: Knobs, ro: vec3<f32>, rd: vec3<f32>, t: f32) -> f32 {
    if (k.fog_density <= 0.0) {
        return 0.0;
    }
    let s = fog_split(k, ro, rd, t);
    return min(fog_seg_tau(s.first) + fog_seg_tau(s.second), 64.0);
}

/// Distance along the ray at which to evaluate the volumetric lighting, drawn
/// from the transmittance-weighted density so the sample lands where the light
/// actually is.
///
/// F(t) = (1 - e^-tau(t)) / (1 - e^-tau_max) inverts in two logs, first for tau
/// and then for t, because tau is closed form above. That exactness is
/// load-bearing rather than an optimisation: a ray that hits nothing integrates
/// out to a million blocks, and no uniform stepping of that interval finds the
/// first few hundred where all the density lives.
fn fog_sample_distance(
    k: Knobs,
    ro: vec3<f32>,
    rd: vec3<f32>,
    t_max: f32,
    tau_max: f32,
    u: f32,
) -> f32 {
    let s = fog_split(k, ro, rd, t_max);
    let tau = -log(max(1.0 - u * (1.0 - exp(-tau_max)), 1e-30));
    // Which piece the sample lands in is decided by optical depth, not by
    // distance: the mixed layer can hold the whole budget in a few blocks while
    // the thin air above it takes hundreds to accumulate the same amount.
    let tau_first = fog_seg_tau(s.first);
    if (tau <= tau_first) {
        return clamp(fog_seg_invert(s.first, tau), 0.0, t_max);
    }
    return clamp(s.first.len + fog_seg_invert(s.second, tau - tau_first), 0.0, t_max);
}

/// The sky the fog sits under, which is most of what a hazy distance looks like.
/// Unoccluded: this is the radiance arriving at a point with a clear view of the
/// dome. `volumetric_inscatter` in trace.wgsl weights it by the fraction of sky
/// each sampled point can actually see; the analytic path uses it as it stands.
fn fog_ambient(k: Knobs, rd: vec3<f32>) -> vec3<f32> {
    return k.fog_tint * sky_dome(k, vec3<f32>(rd.x, max(rd.y, 0.06), rd.z));
}

/// The sun's contribution to the in-scatter with nothing occluding it: a
/// forward-scattering lobe that puts a glow around the sun and no shafts, since
/// it cannot tell a backlit forest from an open field.
///
/// The 0.03 is a fudge and always was. Physical strength for this term is
/// pi * intensity (the folded-pi irradiance) against a bare HG, which is 8.3x
/// what this returns; unshadowed, that reads as a smear rather than as light,
/// which is what the constant was hiding. `volumetric_inscatter` in trace.wgsl
/// replaces this whole term when shafts are on, at full strength, because a
/// shadowed lobe at full strength is the effect rather than the problem.
fn fog_sun_lobe(k: Knobs, rd: vec3<f32>) -> vec3<f32> {
    // 4*pi*HG is 1 for an isotropic medium, so this is "how much more than
    // isotropic", which is the quantity worth weighting by a constant.
    let lobe = 4.0 * PI * henyey_greenstein(k.fog_g, dot(rd, k.sun_dir));
    return k.fog_tint * k.sun_color * k.sun_intensity * lobe * 0.03;
}

/// Radiance scattered into the ray by the fog: the sky it sits under, plus the
/// unshadowed solar lobe.
fn fog_inscatter(k: Knobs, rd: vec3<f32>) -> vec3<f32> {
    return fog_ambient(k, rd) + fog_sun_lobe(k, rd);
}
