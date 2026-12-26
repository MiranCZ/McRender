//! Blockstate -> model -> texture resolution, down to the element list the
//! renderer intersects.
//!
//! Everything here is derived from the jar rather than tabled by hand. A list of
//! "blocks that are slabs" goes stale the first time Mojang adds a wood type;
//! reading the element boxes out of the model does not.
//!
//! Nothing is classified. An earlier version compressed every model into one of
//! five shapes and two boxes, which meant a cactus was a plain cube, iron bars
//! were a pair of stairs and fire was whatever its bounding boxes happened to
//! look like. What comes out of here now is what the model file says: boxes,
//! rotations, and the faces the model actually declares -- no more, and in
//! particular no fewer.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::path::Path;

/// down(-Y), up(+Y), north(-Z), south(+Z), west(-X), east(+X).
pub const DIRS: [&str; 6] = ["down", "up", "north", "south", "west", "east"];
pub const NORMALS: [[i32; 3]; 6] = [
    [0, -1, 0],
    [0, 1, 0],
    [0, 0, -1],
    [0, 0, 1],
    [-1, 0, 0],
    [1, 0, 0],
];

// ---------------------------------------------------------------------------
// Raw JSON
// ---------------------------------------------------------------------------

#[derive(Deserialize, Debug)]
pub struct BlockstateFile {
    #[serde(default)]
    pub variants: HashMap<String, VariantValue>,
    #[serde(default)]
    pub multipart: Vec<MultipartCase>,
}

/// A variant is either one placement or a weighted list vanilla picks from per
/// block position. `stone` ships four, which is what stops a floor of it reading
/// as one tile repeated.
#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum VariantValue {
    One(Variant),
    Many(Vec<Variant>),
}

impl VariantValue {
    pub fn first(&self) -> Option<&Variant> {
        match self {
            VariantValue::One(v) => Some(v),
            VariantValue::Many(v) => v.first(),
        }
    }

    /// Whether the list is one model turned several ways, rather than several
    /// models. 46 of the 56 weighted lists in 26.2 are, and all of those are
    /// blocks whose four sides carry the same sprite -- so the choice shows up
    /// as a quarter turn on the top and bottom faces and nowhere else, which is
    /// something the shader can do from the block's own coordinates.
    ///
    /// The other 10 swap the model outright (`turtle_egg`, `sea_pickle`) and
    /// keep taking the first placement, because a different model is different
    /// geometry and there is only one material id per state to put it in.
    pub fn rotates_at_random(&self) -> bool {
        let VariantValue::Many(v) = self else { return false };
        v.len() > 1 && v.iter().all(|a| a.model == v[0].model)
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct Variant {
    pub model: String,
    #[serde(default)]
    pub x: i32,
    #[serde(default)]
    pub y: i32,
    /// New in 26.3. Only a standing icicle uses it, to turn the hanging one over.
    #[serde(default)]
    pub z: i32,
    /// Keep the texture aligned to the world rather than turning it with the
    /// model. Set by every stair, wall, fence, gate and button, and by the
    /// mushroom blocks, where it is what puts the skin on the outward faces.
    #[serde(default)]
    pub uvlock: bool,
}

/// A blockstate's rotation in degrees about each axis, applied in the order x, y, z.
type Turn = [i32; 3];

fn quarters(deg: i32) -> i32 {
    deg.rem_euclid(360) / 90
}

impl Variant {
    fn turn(&self) -> Turn {
        [self.x, self.y, self.z]
    }
}

#[derive(Deserialize, Debug)]
pub struct MultipartCase {
    /// Absent means the case always applies, which is how a fence gets its post.
    pub when: Option<When>,
    pub apply: VariantValue,
}

/// The value standing for "any value no case tests for".
///
/// A fence's blockstate only ever asks `north=true`, so `north=false` is
/// invisible to every predicate and one enumerated state covers it.
pub const ANY: &str = "*";

/// A multipart predicate: a property map, or a combinator over more of them.
///
/// Untagged, and the arms are ordered so the combinators are tried first.
#[derive(Deserialize, Debug)]
#[serde(untagged)]
pub enum When {
    Any {
        #[serde(rename = "OR")]
        or: Vec<When>,
    },
    All {
        #[serde(rename = "AND")]
        and: Vec<When>,
    },
    /// Every entry must hold. A value may list alternatives: `"2|3"`.
    Props(HashMap<String, String>),
}

impl When {
    pub fn matches(&self, state: &HashMap<String, String>) -> bool {
        match self {
            When::Any { or } => or.iter().any(|w| w.matches(state)),
            When::All { and } => and.iter().all(|w| w.matches(state)),
            When::Props(p) => p.iter().all(|(k, v)| {
                state.get(k).is_some_and(|s| v.split('|').any(|alt| alt == s))
            }),
        }
    }

    /// Accumulate every property the predicate reads and the values it compares
    /// against, which is all the enumeration has to go on.
    pub fn tested(&self, out: &mut BTreeMap<String, BTreeSet<String>>) {
        match self {
            When::Any { or } => or.iter().for_each(|w| w.tested(out)),
            When::All { and } => and.iter().for_each(|w| w.tested(out)),
            When::Props(p) => {
                for (k, v) in p {
                    out.entry(k.clone()).or_default().extend(v.split('|').map(str::to_string));
                }
            }
        }
    }
}

/// Above this many enumerated states a block is collapsed to a single
/// unconditional one. Nothing in 26.2 comes close -- the largest is
/// `chiseled_bookshelf` at 320 -- so this is a guard against a future
/// blockstate, not a working approximation.
const MAX_STATES: usize = 4096;

/// Enumerate the states of a multipart block, and the placements each selects.
///
/// Multipart ships no state list: the block is whatever set of cases hold. So
/// the enumeration is rebuilt from the predicates -- every property any `when`
/// reads, crossed with every value it is compared against, plus [`ANY`] for the
/// values no case names. That last part is what gives an unconnected fence post
/// a state at all, since a fence blockstate only ever asks `north=true`.
///
/// Returns the key properties, the value domain of each, and one
/// `(variant key, placements)` pair per state.
pub fn multipart_states(
    cases: &[MultipartCase],
) -> (Vec<String>, Vec<BTreeSet<String>>, Vec<(String, Vec<Variant>)>) {
    let every = || cases.iter().filter_map(|c| c.apply.first().cloned()).collect::<Vec<_>>();

    let mut tested: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for c in cases {
        if let Some(w) = &c.when {
            w.tested(&mut tested);
        }
    }
    for values in tested.values_mut() {
        // A boolean property is already covered by its two values; any other
        // domain can hold something no case names.
        let boolean = values.len() == 2 && values.contains("false") && values.contains("true");
        if !boolean {
            values.insert(ANY.to_string());
        }
    }

    let props: Vec<String> = tested.keys().cloned().collect();
    let domains: Vec<BTreeSet<String>> = tested.into_values().collect();
    let total: usize = domains.iter().map(BTreeSet::len).product();
    if props.is_empty() || total > MAX_STATES {
        return (Vec::new(), Vec::new(), vec![(String::new(), every())]);
    }

    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        let mut rem = i;
        let mut state = HashMap::new();
        let mut key = String::new();
        for (p, d) in props.iter().zip(&domains) {
            let v = d.iter().nth(rem % d.len()).expect("index is taken modulo the domain");
            rem /= d.len();
            if !key.is_empty() {
                key.push(',');
            }
            key.push_str(p);
            key.push('=');
            key.push_str(v);
            state.insert(p.clone(), v.clone());
        }

        let mut applies: Vec<Variant> = cases
            .iter()
            .filter(|c| c.when.as_ref().is_none_or(|w| w.matches(&state)))
            .filter_map(|c| c.apply.first().cloned())
            .collect();
        // Vines and redstone dust have no unconditional case, so their
        // fully-disconnected state selects nothing. That state does not occur in
        // a save, but a lookup can still ask for it, and a block that resolves to
        // no geometry is a hole in the world.
        if applies.is_empty() {
            applies = every();
        }
        out.push((key, applies));
    }
    (props, domains, out)
}

#[derive(Deserialize, Debug, Default, Clone)]
pub struct RawModel {
    pub parent: Option<String>,
    #[serde(default)]
    pub textures: HashMap<String, TextureValue>,
    pub elements: Option<Vec<Element>>,
}

/// A texture entry is usually just a name, but glass and glass panes give an
/// object carrying `force_translucent`. Deserializing the whole model as
/// strings drops every glass block in the game -- 41 models in 26.2 -- and the
/// failure looks like "glass has no geometry" rather than a parse error.
#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum TextureValue {
    Plain(String),
    Rich {
        sprite: String,
        #[serde(default)]
        force_translucent: bool,
    },
}

impl TextureValue {
    pub fn sprite(&self) -> &str {
        match self {
            TextureValue::Plain(s) => s,
            TextureValue::Rich { sprite, .. } => sprite,
        }
    }

    pub fn forced_translucent(&self) -> bool {
        matches!(self, TextureValue::Rich { force_translucent: true, .. })
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct Element {
    pub from: [f32; 3],
    pub to: [f32; 3],
    #[serde(default)]
    pub faces: HashMap<String, FaceDef>,
    pub rotation: Option<ElementRotation>,
}

/// Two spellings occur in 26.2: the long-standing single-axis
/// `{angle, axis, origin}` (301 elements) and a Euler `{x, y, z, origin}` used
/// by the hanging signs (2 elements). Requiring `axis` drops the latter.
#[derive(Deserialize, Debug, Clone)]
pub struct ElementRotation {
    pub axis: Option<String>,
    pub angle: Option<f32>,
    #[serde(default)]
    pub rescale: bool,
    #[serde(default = "block_centre")]
    pub origin: [f32; 3],
    #[serde(default)]
    pub x: f32,
    #[serde(default)]
    pub y: f32,
    #[serde(default)]
    pub z: f32,
}

fn block_centre() -> [f32; 3] {
    [8.0, 8.0, 8.0]
}

impl ElementRotation {
    pub fn max_angle(&self) -> f32 {
        self.angle
            .map(f32::abs)
            .unwrap_or_else(|| self.x.abs().max(self.y.abs()).max(self.z.abs()))
    }
}

#[derive(Deserialize, Debug, Clone)]
pub struct FaceDef {
    pub texture: String,
    pub tintindex: Option<i32>,
    #[serde(default)]
    pub rotation: i32,
    /// `[u0, v0, u1, v1]` in sixteenths of the sprite. Absent means the face
    /// takes [`default_uv`], which is what most of the set relies on.
    pub uv: Option<[f32; 4]>,
}

/// Where a face samples its sprite when the model does not say.
///
/// Vanilla projects the element's own box onto the face's plane, so a half-slab
/// shows the bottom half of its side sprite because that is where the surface
/// physically is. `dir` indexes [`DIRS`].
///
/// The 1440 models that *do* say -- every door, gate, button, pressure plate,
/// sign, lantern and candle -- pack several parts into one sprite, and a box
/// that samples by position instead lands on whatever else the sheet holds.
pub fn default_uv(dir: usize, from: &[f32; 3], to: &[f32; 3]) -> [f32; 4] {
    let (f, t) = (from, to);
    match dir {
        0 => [f[0], 16.0 - t[2], t[0], 16.0 - f[2]],
        1 => [f[0], f[2], t[0], t[2]],
        2 => [16.0 - t[0], 16.0 - t[1], 16.0 - f[0], 16.0 - f[1]],
        3 => [f[0], 16.0 - t[1], t[0], 16.0 - f[1]],
        4 => [f[2], 16.0 - t[1], t[2], 16.0 - f[1]],
        _ => [16.0 - t[2], 16.0 - t[1], 16.0 - f[2], 16.0 - f[1]],
    }
}

// ---------------------------------------------------------------------------
// Loading
// ---------------------------------------------------------------------------

/// Strip the namespace and the `block/` prefix so `minecraft:block/stone`,
/// `block/stone` and `stone` are one key. The jar mixes all three spellings
/// freely, including within a single file.
pub fn short_name(s: &str) -> &str {
    let s = s.strip_prefix("minecraft:").unwrap_or(s);
    s.strip_prefix("block/").unwrap_or(s)
}

pub struct ModelSet {
    models: HashMap<String, RawModel>,
}

impl ModelSet {
    pub fn load(dir: &Path) -> Result<Self> {
        let mut models = HashMap::new();
        for e in std::fs::read_dir(dir).with_context(|| format!("reading {}", dir.display()))? {
            let p = e?.path();
            if p.extension().and_then(|s| s.to_str()) != Some("json") {
                continue;
            }
            let stem = p.file_stem().and_then(|s| s.to_str()).unwrap_or("").to_string();
            let bytes = std::fs::read(&p)?;
            match serde_json::from_slice::<RawModel>(&bytes) {
                Ok(m) => {
                    models.insert(stem, m);
                }
                Err(e) => eprintln!("  skipping model {}: {e}", p.display()),
            }
        }
        Ok(Self { models })
    }

    pub fn len(&self) -> usize {
        self.models.len()
    }

    pub fn is_empty(&self) -> bool {
        self.models.is_empty()
    }

    /// Merge a model with its ancestors: textures accumulate with the child
    /// winning, and `elements` comes from the nearest definition walking up.
    fn flatten(&self, name: &str) -> Option<(HashMap<String, TextureValue>, Vec<Element>)> {
        let mut textures: HashMap<String, TextureValue> = HashMap::new();
        let mut elements: Option<Vec<Element>> = None;
        let mut cur = short_name(name).to_string();

        // Vanilla chains are 2-4 deep; the bound only stops a malformed cycle.
        for _ in 0..16 {
            let Some(m) = self.models.get(&cur) else { break };
            for (k, v) in &m.textures {
                textures.entry(k.clone()).or_insert_with(|| v.clone());
            }
            if elements.is_none() {
                elements = m.elements.clone();
            }
            match &m.parent {
                Some(p) => cur = short_name(p).to_string(),
                None => break,
            }
        }
        Some((textures, elements.unwrap_or_default()))
    }
}

/// Follow `#var` indirection to a real sprite name, reporting whether anything
/// along the chain forced translucency.
/// A face's texture is always a variable reference, `#` or no `#`.
///
/// `heavy_core` writes `"texture": "all"`, and Mojang's own face deserializer
/// prepends the marker before anything else sees it. Read literally the value is
/// the resource location `minecraft:all`, which resolves to no sprite and paints
/// the block magenta on all six faces. Only faces work this way -- a value in the
/// `textures` map really is a location unless it is marked.
fn face_var(name: &str) -> String {
    match name.starts_with('#') {
        true => name.to_string(),
        false => format!("#{name}"),
    }
}

fn resolve_var<'a>(
    textures: &'a HashMap<String, TextureValue>,
    mut val: &'a str,
) -> Option<(String, bool)> {
    let mut forced = false;
    for _ in 0..8 {
        let Some(key) = val.strip_prefix('#') else {
            return Some((short_name(val).to_string(), forced));
        };
        let tv = textures.get(key)?;
        forced |= tv.forced_translucent();
        val = tv.sprite();
    }
    None
}

// ---------------------------------------------------------------------------
// Rotation
// ---------------------------------------------------------------------------

/// Rotate a direction index by the blockstate's `x`, then `y`, then `z` degrees.
///
/// The order is load-bearing and is settled by the jar, not by convention:
/// `cube_column_horizontal` puts `#end` on up/down, and `oak_log` selects
/// `axis=x` with `{x: 90, y: 90}`. Rotating Y first leaves the grain on the Z
/// faces; rotating X first lands it on X, which is what the block looks like in
/// game. So X is applied first.
pub fn rotate_dir(dir: usize, turn: Turn) -> usize {
    let mut n = NORMALS[dir];
    for _ in 0..quarters(turn[0]) {
        // -90 degrees about +X: up -> north.
        n = [n[0], n[2], -n[1]];
    }
    for _ in 0..quarters(turn[1]) {
        // -90 degrees about +Y: north -> east.
        n = [-n[2], n[1], n[0]];
    }
    for _ in 0..quarters(turn[2]) {
        // -90 degrees about +Z: up -> east.
        n = [n[1], -n[0], n[2]];
    }
    NORMALS.iter().position(|&m| m == n).unwrap_or(dir)
}

/// Rotate a point, given in sixteenths, about the block centre.
fn rotate_point(p: [f32; 3], turn: Turn) -> [f32; 3] {
    let mut p = p;
    for _ in 0..quarters(turn[0]) {
        p = [p[0], p[2], 16.0 - p[1]];
    }
    for _ in 0..quarters(turn[1]) {
        p = [16.0 - p[2], p[1], p[0]];
    }
    for _ in 0..quarters(turn[2]) {
        p = [p[1], 16.0 - p[0], p[2]];
    }
    p
}

/// The blockstate rotation as a matrix, built from the very same quarter turns
/// [`rotate_dir`] and [`rotate_box`] step through, so the three cannot disagree.
fn blockstate_mat(turn: Turn) -> [[f32; 3]; 3] {
    // Columns are the images of the basis vectors, which is what the two
    // primitive steps are written in terms of.
    let mut m = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let mut spin = |f: &dyn Fn([f32; 3]) -> [f32; 3]| {
        let cols: [[f32; 3]; 3] = std::array::from_fn(|c| f([m[0][c], m[1][c], m[2][c]]));
        m = std::array::from_fn(|r| std::array::from_fn(|c| cols[c][r]));
    };
    for _ in 0..quarters(turn[0]) {
        spin(&|v: [f32; 3]| [v[0], v[2], -v[1]]);
    }
    for _ in 0..quarters(turn[1]) {
        spin(&|v: [f32; 3]| [-v[2], v[1], v[0]]);
    }
    for _ in 0..quarters(turn[2]) {
        spin(&|v: [f32; 3]| [v[1], -v[0], v[2]]);
    }
    m
}

/// Row major.
pub(crate) type Mat3 = [[f32; 3]; 3];

pub(crate) fn mat_mul(a: &Mat3, b: &Mat3) -> Mat3 {
    std::array::from_fn(|r| std::array::from_fn(|c| (0..3).map(|k| a[r][k] * b[k][c]).sum()))
}

pub(crate) fn mat_t(a: &Mat3) -> Mat3 {
    std::array::from_fn(|r| std::array::from_fn(|c| a[c][r]))
}

pub(crate) fn mat_apply(a: &Mat3, v: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|r| (0..3).map(|k| a[r][k] * v[k]).sum())
}

pub(crate) fn axis_mat(axis: usize, deg: f32) -> Mat3 {
    let (s, c) = deg.to_radians().sin_cos();
    match axis {
        0 => [[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]],
        1 => [[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]],
        _ => [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]],
    }
}

/// An element's rotation, in the form the renderer wants it: the map that takes
/// a world point *into* the element's own frame, plus the pivot it turns about.
///
/// Vanilla transforms a vertex as `origin + R * S * (v - origin)`, where `S` is
/// the `rescale` factor `1/cos(angle)` on the two axes across from the rotation
/// axis -- the stretch that pushes a plant's quad out to the cell corners. So
/// the inverse is `A = S^-1 * R^T`, and because `S` is diagonal the matrix that
/// carries normals back out, `(A^-1)^T`, is exactly `A` transposed. That is why
/// only one matrix is stored.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Rot {
    /// World-to-element, row major.
    pub a: [[f32; 3]; 3],
    /// Pivot, in sixteenths.
    pub origin: [f32; 3],
}

impl Rot {
    /// `None` when the element is not turned at all, which is the common case
    /// and the one worth not paying for.
    pub fn build(r: &ElementRotation) -> Option<Self> {
        let axis = r.axis.as_deref().map(|a| match a {
            "x" => 0usize,
            "y" => 1,
            _ => 2,
        });
        let (rot, scale) = match axis {
            Some(ax) => {
                let angle = r.angle.unwrap_or(0.0);
                if angle == 0.0 && !r.rescale {
                    return None;
                }
                // 1/cos is the stretch that makes a 45-degree quad reach corner
                // to corner instead of staying its authored width.
                let k = match r.rescale {
                    true => 1.0 / angle.to_radians().cos().abs(),
                    false => 1.0,
                };
                let s: [f32; 3] = std::array::from_fn(|i| if i == ax { 1.0 } else { k });
                (axis_mat(ax, angle), s)
            }
            None => {
                if r.x == 0.0 && r.y == 0.0 && r.z == 0.0 {
                    return None;
                }
                // The only Euler element in 26.2 is the hanging sign's, whose X
                // and Z halves are both 180 degrees and therefore diagonal, so
                // they commute and the composition order is unobservable.
                let m = mat_mul(&axis_mat(2, r.z), &mat_mul(&axis_mat(1, r.y), &axis_mat(0, r.x)));
                (m, [1.0; 3])
            }
        };

        // A = S^-1 R^T: scale rows by 1/s, since S^-1 multiplies from the left.
        let t = mat_t(&rot);
        let a = std::array::from_fn(|r| std::array::from_fn(|c| t[r][c] / scale[r]));
        Some(Self { a, origin: r.origin })
    }

    /// Carry the rotation through a blockstate's own `x`/`y`.
    ///
    /// Conjugation rather than composition: the element box is rotated too, so
    /// what is wanted is the same turn expressed in the rotated frame,
    /// `R_bs * A * R_bs^T`.
    fn turned(&self, turn: Turn) -> Self {
        let r = blockstate_mat(turn);
        Self {
            a: mat_mul(&r, &mat_mul(&self.a, &mat_t(&r))),
            origin: rotate_point(self.origin, turn),
        }
    }

    /// Element-space point for a world-space one, both in sixteenths.
    pub fn into_local(&self, p: [f32; 3]) -> [f32; 3] {
        let d = mat_apply(&self.a, [p[0] - self.origin[0], p[1] - self.origin[1], p[2] - self.origin[2]]);
        std::array::from_fn(|i| self.origin[i] + d[i])
    }
}

/// Rotate an axis-aligned box, given in sixteenths, by the same convention.
fn rotate_box(b: [f32; 6], turn: Turn) -> [f32; 6] {
    let (mut lo, mut hi) = ([b[0], b[1], b[2]], [b[3], b[4], b[5]]);
    let mut spin = |f: &dyn Fn([f32; 3]) -> [f32; 3]| {
        let (a, c) = (f(lo), f(hi));
        lo = [a[0].min(c[0]), a[1].min(c[1]), a[2].min(c[2])];
        hi = [a[0].max(c[0]), a[1].max(c[1]), a[2].max(c[2])];
    };
    // Rotation is about the block centre, which is 8 in model units.
    for _ in 0..quarters(turn[0]) {
        spin(&|p: [f32; 3]| [p[0], p[2], 16.0 - p[1]]);
    }
    for _ in 0..quarters(turn[1]) {
        spin(&|p: [f32; 3]| [16.0 - p[2], p[1], p[0]]);
    }
    for _ in 0..quarters(turn[2]) {
        spin(&|p: [f32; 3]| [p[1], 16.0 - p[0], p[2]]);
    }
    [lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]]
}

// ---------------------------------------------------------------------------
// Faces
// ---------------------------------------------------------------------------

/// Where a direction's `(s, t)` runs, as the two axis vectors it grows along.
///
/// This is the same frame the shader's `face_st` encodes, written out so the
/// uvlock correction can be derived from it rather than tabled by hand. Index by
/// [`DIRS`]; `+X` is `[1, 0, 0]`, and a negative entry means `s` or `t` grows
/// the other way.
const FACE_FRAME: [([f32; 3], [f32; 3]); 6] = [
    ([1.0, 0.0, 0.0], [0.0, 0.0, -1.0]),
    ([1.0, 0.0, 0.0], [0.0, 0.0, 1.0]),
    ([-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
    ([1.0, 0.0, 0.0], [0.0, -1.0, 0.0]),
    ([0.0, 0.0, 1.0], [0.0, -1.0, 0.0]),
    ([0.0, 0.0, -1.0], [0.0, -1.0, 0.0]),
];

pub(crate) fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

pub(crate) fn normal(dir: usize) -> [f32; 3] {
    NORMALS[dir].map(|v| v as f32)
}

/// Where on a face of the unit cube a point is, as the shader's `face_st` has it.
#[cfg(test)]
pub(crate) fn face_st(p: [f32; 3], dir: usize) -> [f32; 2] {
    let d = p.map(|v| v - 0.5);
    let (s, t) = FACE_FRAME[dir];
    [0.5 + dot3(d, s), 0.5 + dot3(d, t)]
}

/// How to paint a face so that its image's columns run along `u` and its rows
/// along `v`: the quarter turns, and whether the image is upside down first.
/// A model file never needs the second, but art unfolded off a box can be the
/// mirror image of what the face expects.
pub(crate) fn frame_of(dir: usize, u: [f32; 3], v: [f32; 3]) -> (u8, bool) {
    let (s, t) = FACE_FRAME[dir];
    let (a, b) = (dot3(u, s), dot3(u, t));
    let turn = match (a.round() as i32, b.round() as i32) {
        (0, 1) => 1,
        (-1, 0) => 2,
        (0, -1) => 3,
        _ => 0,
    };
    (turn, a * dot3(v, t) - b * dot3(v, s) < 0.0)
}

/// The extra quarter turn a face needs so its texture turns with the model.
///
/// This is vanilla's *default*, `uvlock: false`. The renderer reads every face
/// through the canonical frame of whichever direction the face ended up facing,
/// and that frame is world-aligned -- so `uvlock: true` is what needs no
/// correction here, and the default needs all of it. A rotated log's bark and a
/// mushroom block's skin are where the difference shows.
///
/// Derived from [`FACE_FRAME`] rather than tabled: the carried frame and the
/// destination's own are both made of axis vectors, so the relation between them
/// is a signed permutation. It is always a pure quarter turn, never a mirror,
/// because all six frames have the same handedness against their normal --
/// `every_face_frame_has_the_same_handedness` is what holds that.
fn frame_turn(dir: usize, turn: Turn) -> u8 {
    let r = blockstate_mat(turn);
    let (s, _) = FACE_FRAME[dir];
    let rs = mat_apply(&r, s);
    let (ds, dt) = FACE_FRAME[rotate_dir(dir, turn)];

    // The carried `s` axis, in the destination frame's components. Its `t` is
    // then fixed, because both frames sit the same way round against the normal.
    let m = [dot3(rs, ds), dot3(rs, dt)];
    // Inverse of that relation: the turn applied to `st` before the sprite rect
    // is what puts the image back on the carried axes.
    match (m[0].round() as i32, m[1].round() as i32) {
        (0, -1) => 3,
        (-1, 0) => 2,
        (0, 1) => 1,
        _ => 0,
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FaceTex {
    pub sprite: String,
    pub tinted: bool,
    /// UV rotation in quarter turns: the model's own `rotation` field plus the
    /// turn that keeps the texture with the model when `uvlock` is off.
    pub uv_rot: u8,
    /// The model asked for blending regardless of what the sprite's texels say.
    /// Plain `glass.png` has no partial alpha at all, so without this it
    /// classifies as a cutout and renders as an opaque pane.
    pub force_translucent: bool,
    /// Sprite rect this face samples, `[u0, v0, u1, v1]` in sixteenths.
    pub uv: [f32; 4],
    /// A second sprite painted over this one and its tint flag, from a
    /// coincident element -- `grass_block_side_overlay` is the whole reason it
    /// exists. Blended by its own alpha, so the base shows where it is clear.
    pub overlay: Option<(String, bool)>,
}

/// One box of a model, with the blockstate rotation already worked in.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedElement {
    /// Sixteenths. Vanilla lets these leave the block, and 424 elements do --
    /// coral fans by nearly half a block -- so they are not clamped here.
    pub from: [f32; 3],
    pub to: [f32; 3],
    /// Per [`DIRS`], the face the model declares there, if any. A direction with
    /// no face is not drawn and does not stop a ray: that is what makes a rail
    /// invisible edge-on and a cactus narrower than its own cube.
    pub faces: [Option<FaceTex>; 6],
    pub rot: Option<Rot>,
}

impl ResolvedElement {
    /// The axis this element has no thickness in, if it is a quad.
    pub fn flat_axis(&self) -> Option<usize> {
        (0..3).find(|&i| (self.to[i] - self.from[i]).abs() < 1e-4)
    }

    /// The box around it in the block, turned or not.
    fn bounds(&self) -> ([f32; 3], [f32; 3]) {
        let Some(r) = &self.rot else { return (self.from, self.to) };
        let (mut lo, mut hi) = ([f32::MAX; 3], [f32::MIN; 3]);
        for k in 0..8 {
            let d = std::array::from_fn(|i| if k >> i & 1 == 0 { self.from[i] } else { self.to[i] } - r.origin[i]);
            // Only plain turns get here, and the way back from one is its transpose.
            let p = mat_apply(&mat_t(&r.a), d);
            for i in 0..3 {
                lo[i] = lo[i].min(p[i] + r.origin[i]);
                hi[i] = hi[i].max(p[i] + r.origin[i]);
            }
        }
        (lo, hi)
    }

    pub fn is_full_cube(&self) -> bool {
        self.rot.is_none()
            && (0..3).all(|i| self.from[i] <= 0.01 && self.to[i] >= 15.99)
            && self.faces.iter().all(Option::is_some)
    }
}

#[derive(Debug, Clone, Default)]
pub struct ResolvedModel {
    pub elements: Vec<ResolvedElement>,
    /// Any sprite the model mentions, for blocks with no drawable geometry.
    pub particle: Option<String>,
}

impl ResolvedModel {
    /// What of this model lies in the blocks around its own, as seen from each.
    /// Anything under half a sixteenth is left out: that much is how a box is
    /// kept from lying in the same plane as its neighbour.
    pub fn spills(&self) -> Vec<([i32; 3], ResolvedModel)> {
        let mut out = Vec::new();
        for k in (0..27).filter(|&k| k != 13) {
            let at: [i32; 3] = [k % 3 - 1, k / 9 - 1, k / 3 % 3 - 1];
            let by = at.map(|v| v as f32 * 16.0);
            let elements: Vec<_> = self
                .elements
                .iter()
                .filter(|e| {
                    let (lo, hi) = e.bounds();
                    (0..3).all(|i| lo[i] < by[i] + 15.5 && hi[i] > by[i] + 0.5)
                })
                .map(|e| {
                    let shift = |p: [f32; 3]| std::array::from_fn(|i| p[i] - by[i]);
                    ResolvedElement {
                        from: shift(e.from),
                        to: shift(e.to),
                        rot: e.rot.map(|r| Rot { origin: shift(r.origin), ..r }),
                        faces: e.faces.clone(),
                    }
                })
                .collect();
            if !elements.is_empty() {
                out.push((at, ResolvedModel { elements, particle: None }));
            }
        }
        out
    }

    /// A ray that enters this block cannot leave it. Only one thing qualifies:
    /// a single element filling the cell with all six faces declared.
    pub fn is_full_cube(&self) -> bool {
        self.elements.len() == 1 && self.elements[0].is_full_cube()
    }

    /// Every element is a zero-thickness quad -- a plant, a rail, a vine, a
    /// lily pad. Nothing here has an inside.
    pub fn is_quads_only(&self) -> bool {
        !self.elements.is_empty() && self.elements.iter().all(|e| e.flat_axis().is_some())
    }
}

/// Collapse elements that occupy the same space, the later one's faces becoming
/// overlays on the earlier one's.
///
/// `grass_block` is a full cube of dirt and grass with a second, coincident cube
/// carrying only the tinted side overlay. Left as two elements they fight for
/// the same surface at the same `t`; merged, the overlay blends over the base by
/// its own alpha, which is what it is for. It also keeps the block a single full
/// cube, and therefore something the bake may still bury its neighbours behind.
fn merge_coincident(elements: &mut Vec<ResolvedElement>) {
    let same = |a: &ResolvedElement, b: &ResolvedElement| {
        a.rot == b.rot
            && (0..3).all(|i| (a.from[i] - b.from[i]).abs() < 1e-4 && (a.to[i] - b.to[i]).abs() < 1e-4)
    };
    let mut i = 0;
    while i < elements.len() {
        let mut j = i + 1;
        while j < elements.len() {
            if !same(&elements[i], &elements[j]) {
                j += 1;
                continue;
            }
            let donor = elements.remove(j);
            for (d, face) in donor.faces.into_iter().enumerate() {
                let Some(face) = face else { continue };
                match &mut elements[i].faces[d] {
                    Some(base) => base.overlay.get_or_insert((face.sprite, face.tinted)),
                    slot => {
                        *slot = Some(face);
                        continue;
                    }
                };
            }
        }
        i += 1;
    }
}

impl ModelSet {
    /// Resolve one placement into the element list it draws.
    pub fn resolve(&self, v: &Variant) -> ResolvedModel {
        self.resolve_all(std::slice::from_ref(v))
    }

    /// Resolve a set of placements that occupy the same block into one model.
    ///
    /// A multipart state is the union of every case whose predicate holds -- a
    /// fence is its post plus one arm per connected side, leaf litter is one
    /// plate per segment -- so elements accumulate across placements rather than
    /// the first one standing in for the rest.
    pub fn resolve_all(&self, vs: &[Variant]) -> ResolvedModel {
        let mut out = ResolvedModel::default();

        for v in vs {
            let Some((textures, elements)) = self.flatten(&v.model) else { continue };
            if out.particle.is_none() {
                out.particle = textures
                    .get("particle")
                    .and_then(|t| resolve_var(&textures, t.sprite()))
                    .map(|(s, _)| s);
            }

            for el in &elements {
                let b = rotate_box(
                    [el.from[0], el.from[1], el.from[2], el.to[0], el.to[1], el.to[2]],
                    v.turn(),
                );
                let mut e = ResolvedElement {
                    from: [b[0], b[1], b[2]],
                    to: [b[3], b[4], b[5]],
                    faces: Default::default(),
                    rot: el.rotation.as_ref().and_then(Rot::build).map(|r| r.turned(v.turn())),
                };

                for (i, d) in DIRS.iter().enumerate() {
                    let Some(f) = el.faces.get(*d) else { continue };
                    let var = face_var(&f.texture);
                    let Some((sprite, forced)) = resolve_var(&textures, &var) else { continue };
                    let carried = match v.uvlock {
                        true => 0,
                        false => frame_turn(i, v.turn()),
                    };
                    e.faces[rotate_dir(i, v.turn())] = Some(FaceTex {
                        sprite,
                        tinted: f.tintindex.is_some_and(|t| t >= 0),
                        uv_rot: (((f.rotation.rem_euclid(360)) / 90) as u8 + carried) % 4,
                        force_translucent: forced,
                        // From the element as written, in its own frame: the
                        // rect belongs to the face the model declared, and the
                        // variant rotation moves that face rather than its rect.
                        uv: f.uv.unwrap_or_else(|| default_uv(i, &el.from, &el.to)),
                        overlay: None,
                    });
                }
                out.elements.push(e);
            }
        }

        merge_coincident(&mut out.elements);
        out
    }
}

/// One element filling the whole cell, wearing `sprite` on every face.
///
/// Two kinds of block need this. Fluids have no geometry at all -- Java renders
/// them from code -- and the entity-drawn blocks (chests, banners, heads, the
/// shulker boxes) carry only a particle texture, so without a stand-in each
/// would be a hole in the world.
pub fn full_cube(sprite: &str, tinted: bool, translucent: bool) -> ResolvedElement {
    let face = FaceTex {
        sprite: sprite.to_string(),
        tinted,
        uv_rot: 0,
        force_translucent: translucent,
        uv: [0.0, 0.0, 16.0, 16.0],
        overlay: None,
    };
    ResolvedElement {
        from: [0.0; 3],
        to: [16.0; 3],
        faces: std::array::from_fn(|_| Some(face.clone())),
        rot: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // Direction indices, for readability.
    const DOWN: usize = 0;
    const UP: usize = 1;
    const NORTH: usize = 2;
    const SOUTH: usize = 3;
    const WEST: usize = 4;
    const EAST: usize = 5;

    /// The default rect is the element's own box projected onto the face, so a
    /// bottom slab shows the bottom half of its side sprite -- the behaviour the
    /// renderer used to get for free by reading the hit position, and the reason
    /// adding rects changes nothing wherever a model stays quiet.
    #[test]
    fn a_face_with_no_rect_samples_where_its_surface_is() {
        let slab = ([0.0, 0.0, 0.0], [16.0, 8.0, 16.0]);
        assert_eq!(default_uv(SOUTH, &slab.0, &slab.1), [0.0, 8.0, 16.0, 16.0]);
        assert_eq!(default_uv(WEST, &slab.0, &slab.1), [0.0, 8.0, 16.0, 16.0]);
        assert_eq!(default_uv(UP, &slab.0, &slab.1), [0.0, 0.0, 16.0, 16.0]);

        for d in [DOWN, UP, NORTH, SOUTH, WEST, EAST] {
            assert_eq!(
                default_uv(d, &[0.0; 3], &[16.0; 3]),
                [0.0, 0.0, 16.0, 16.0],
                "a full cube samples its whole sprite, dir {d}"
            );
        }
    }

    #[test]
    fn y_rotation_turns_north_towards_east() {
        assert_eq!(rotate_dir(NORTH, [0, 90, 0]), EAST);
        assert_eq!(rotate_dir(EAST, [0, 90, 0]), SOUTH);
        assert_eq!(rotate_dir(UP, [0, 90, 0]), UP);
        assert_eq!(rotate_dir(NORTH, [0, 180, 0]), SOUTH);
    }

    #[test]
    fn x_rotation_tips_the_top_face_north() {
        assert_eq!(rotate_dir(UP, [90, 0, 0]), NORTH);
        assert_eq!(rotate_dir(UP, [180, 0, 0]), DOWN);
        assert_eq!(rotate_dir(NORTH, [180, 0, 0]), SOUTH);
    }

    /// `oak_log` picks `axis=x` with `{x: 90, y: 90}` on a model whose end grain
    /// starts on up/down. Only X-before-Y puts the grain on the X faces.
    #[test]
    fn log_axis_x_puts_end_grain_on_the_x_faces() {
        assert_eq!(rotate_dir(UP, [90, 90, 0]), EAST);
        assert_eq!(rotate_dir(DOWN, [90, 90, 0]), WEST);
        // axis=z is x:90 alone, and lands the grain on the Z faces.
        assert_eq!(rotate_dir(UP, [90, 0, 0]), NORTH);
        assert_eq!(rotate_dir(DOWN, [90, 0, 0]), SOUTH);
    }

    /// Vanilla composes z after y after x. The four ways of turning a cell agree
    /// with each other for every combination, z included.
    #[test]
    fn z_rotation_comes_last_and_every_helper_agrees_on_it() {
        assert_eq!(rotate_dir(UP, [0, 0, 180]), DOWN);
        assert_eq!(rotate_dir(UP, [0, 0, 90]), EAST);
        assert_eq!(rotate_dir(NORTH, [0, 90, 90]), DOWN);
        for i in 0..64 {
            let turn = [i % 4 * 90, i / 4 % 4 * 90, i / 16 * 90];
            let m = blockstate_mat(turn);
            for (d, n) in NORMALS.iter().enumerate() {
                let n = n.map(|v| v as f32);
                assert_eq!(NORMALS[rotate_dir(d, turn)].map(|v| v as f32), mat_apply(&m, n));
                let p = rotate_point(n.map(|v| 8.0 + 8.0 * v), turn);
                assert_eq!(p, mat_apply(&m, n).map(|v| 8.0 + 8.0 * v), "{turn:?}");
                let b = rotate_box([p[0], p[1], p[2], p[0], p[1], p[2]], [0; 3]);
                assert_eq!(b[..3], p);
            }
            let (lo, hi) = (rotate_point([1.0, 2.0, 3.0], turn), rotate_point([5.0, 7.0, 11.0], turn));
            let b = rotate_box([1.0, 2.0, 3.0, 5.0, 7.0, 11.0], turn);
            for a in 0..3 {
                assert_eq!((b[a], b[a + 3]), (lo[a].min(hi[a]), lo[a].max(hi[a])), "{turn:?}");
            }
        }
    }

    #[test]
    fn rotating_a_bottom_slab_by_180_makes_it_a_top_slab() {
        let slab = [0.0, 0.0, 0.0, 16.0, 8.0, 16.0];
        let r = rotate_box(slab, [180, 0, 0]);
        assert_eq!(r, [0.0, 8.0, 0.0, 16.0, 16.0, 16.0]);
    }

    #[test]
    fn texture_variables_chase_through_indirection() {
        let mut t = HashMap::new();
        let plain = |s: &str| TextureValue::Plain(s.to_string());
        t.insert("all".to_string(), plain("minecraft:block/stone"));
        t.insert("side".to_string(), plain("#all"));
        t.insert("north".to_string(), plain("#side"));
        assert_eq!(resolve_var(&t, "#north").unwrap().0, "stone");
        // A dangling reference resolves to nothing rather than to a bogus name.
        assert!(resolve_var(&t, "#missing").is_none());

        // `force_translucent` propagates through the chain, not just off the
        // leaf: glass names its sprite in the rich form one hop up.
        t.insert("glass".to_string(), plain("#pane"));
        t.insert(
            "pane".to_string(),
            TextureValue::Rich {
                sprite: "minecraft:block/glass".to_string(),
                force_translucent: true,
            },
        );
        let (name, forced) = resolve_var(&t, "#glass").unwrap();
        assert_eq!(name, "glass");
        assert!(forced, "force_translucent must survive the indirection");
    }

    fn cases(json: &str) -> Vec<MultipartCase> {
        serde_json::from_str(json).expect("multipart cases")
    }

    fn state(pairs: &[(&str, &str)]) -> HashMap<String, String> {
        pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
    }

    #[test]
    fn multipart_predicates_cover_alternation_and_both_combinators() {
        let c = cases(
            r#"[
              {"when": {"segment_amount": "2|3"}, "apply": {"model": "a"}},
              {"when": {"OR": [{"facing": "north"}, {"facing": "south"}]}, "apply": {"model": "b"}},
              {"when": {"AND": [{"up": "true"}, {"facing": "north"}]}, "apply": {"model": "c"}}
            ]"#,
        );
        let w = |i: usize| c[i].when.as_ref().unwrap();

        // `a|b` is alternation, not a literal value.
        assert!(w(0).matches(&state(&[("segment_amount", "3")])));
        assert!(!w(0).matches(&state(&[("segment_amount", "4")])));
        // A property the state does not carry cannot satisfy the predicate.
        assert!(!w(0).matches(&state(&[])));

        assert!(w(1).matches(&state(&[("facing", "south")])));
        assert!(!w(1).matches(&state(&[("facing", "east")])));

        assert!(w(2).matches(&state(&[("up", "true"), ("facing", "north")])));
        assert!(!w(2).matches(&state(&[("up", "false"), ("facing", "north")])));
    }

    #[test]
    fn multipart_states_enumerate_the_cross_product_and_union_the_matches() {
        // Leaf litter in miniature, with a fence's unconditional post on top.
        let c = cases(
            r#"[
              {"apply": {"model": "post"}},
              {"when": {"facing": "north", "segment_amount": "1"}, "apply": {"model": "one"}},
              {"when": {"facing": "north", "segment_amount": "2|3"}, "apply": {"model": "two"}},
              {"when": {"facing": "east",  "segment_amount": "1"}, "apply": {"model": "one", "y": 90}}
            ]"#,
        );
        let (props, domains, states) = multipart_states(&c);
        assert_eq!(props, ["facing", "segment_amount"]);
        // Every value named by a predicate, plus one standing for all the rest:
        // facing is tested for two of its four, segment_amount for three of four.
        assert_eq!(domains[0].len(), 3);
        assert_eq!(domains[1].len(), 4);
        assert_eq!(states.len(), 12);

        let find = |k: &str| states.iter().find(|(s, _)| s == k).map(|(_, v)| v).unwrap();
        let models = |k: &str| find(k).iter().map(|v| v.model.clone()).collect::<Vec<_>>();

        assert_eq!(models("facing=north,segment_amount=1"), ["post", "one"]);
        // `2|3` alternation reaches segment 3, which is what makes it wider than
        // segment 1 -- the state is the union of every case that holds.
        assert_eq!(models("facing=north,segment_amount=3"), ["post", "two"]);
        assert_eq!(find("facing=east,segment_amount=1")[1].y, 90);

        // A value no predicate names still has a state, carrying whatever holds
        // unconditionally. This is the unconnected fence post.
        assert_eq!(models(&format!("facing={ANY},segment_amount={ANY}")), ["post"]);
    }

    #[test]
    fn a_multipart_block_with_no_predicates_collapses_to_one_state() {
        let c = cases(r#"[{"apply": {"model": "post"}}, {"apply": {"model": "cap"}}]"#);
        let (props, _, states) = multipart_states(&c);
        assert!(props.is_empty());
        assert_eq!(states.len(), 1);
        assert_eq!(states[0].0, "");
        assert_eq!(states[0].1.len(), 2, "both unconditional cases apply");
    }

    #[test]
    fn a_face_texture_is_a_variable_with_or_without_the_marker() {
        let mut t = HashMap::new();
        t.insert("all".to_string(), TextureValue::Plain("minecraft:block/heavy_core".into()));
        // `heavy_core` writes the bare form on all six faces.
        assert_eq!(resolve_var(&t, &face_var("all")).unwrap().0, "heavy_core");
        assert_eq!(resolve_var(&t, &face_var("#all")).unwrap().0, "heavy_core");
    }

    fn rotation(json: &str) -> Rot {
        Rot::build(&serde_json::from_str::<ElementRotation>(json).expect("rotation"))
            .expect("not identity")
    }

    /// The plant quad vanilla builds a flower out of: 45 degrees about Y with
    /// `rescale`, which is what stretches an authored 14.4-wide quad until its
    /// ends reach the cell corners. Get the stretch wrong and every plant in the
    /// world is too narrow by root two.
    #[test]
    fn a_rescaled_quad_reaches_the_cell_corners() {
        let r = rotation(r#"{"origin": [8, 8, 8], "axis": "y", "angle": 45, "rescale": true}"#);
        // `cross` is authored as a quad at z = 8 spanning x 0.8..15.2. Turned
        // and stretched it runs corner to corner across the block, so those two
        // corners are the world points that map back onto the quad's own ends.
        for (world, want) in [([15.2, 0.0, 0.8], 15.2), ([0.8, 0.0, 15.2], 0.8)] {
            let p = r.into_local(world);
            assert!((p[0] - want).abs() < 1e-3, "{world:?} -> {p:?}");
            assert!((p[2] - 8.0).abs() < 1e-3, "{world:?} -> {p:?}");
        }

        // Without the stretch the same quad would stop short of the corners:
        // 7.2 out from centre instead of 7.2 * root two.
        let plain = rotation(r#"{"origin": [8, 8, 8], "axis": "y", "angle": 45}"#);
        let p = plain.into_local([15.2, 0.0, 0.8]);
        assert!((p[0] - 18.18).abs() < 1e-2, "{p:?}");
    }

    /// An element with no `rescale` and a plain angle keeps its own size, and a
    /// zero angle is not a rotation at all -- the common case must not allocate
    /// a matrix for nothing.
    #[test]
    fn only_a_real_turn_becomes_a_rotation() {
        assert!(Rot::build(&serde_json::from_str(r#"{"axis": "y", "angle": 0}"#).unwrap()).is_none());
        assert!(Rot::build(&serde_json::from_str(r#"{"x": 0, "y": 0, "z": 0}"#).unwrap()).is_none());
        let r = rotation(r#"{"origin": [8, 8, 8], "axis": "x", "angle": -22.5}"#);
        let p = r.into_local([8.0, 16.0, 8.0]);
        assert!((p[1] - 8.0) > 0.0 && (p[2] - 8.0).abs() > 1e-3, "the turn moved the point: {p:?}");
    }

    /// A blockstate rotation moves an element's box, its faces and its own
    /// rotation, and all three have to agree or a turned model comes apart.
    #[test]
    fn a_blockstate_turn_carries_box_face_and_rotation_together() {
        let m = blockstate_mat([0, 90, 0]);
        // Same convention as rotate_dir: north goes to east.
        assert_eq!(
            mat_apply(&m, [0.0, 0.0, -1.0]).map(|v| v.round()),
            [1.0, 0.0, 0.0]
        );
        let b = rotate_box([0.0, 0.0, 0.0, 16.0, 8.0, 4.0], [0, 90, 0]);
        assert_eq!(b, [12.0, 0.0, 0.0, 16.0, 8.0, 16.0]);

        // A quad turned 45 degrees about Y and then a further 90 by the
        // blockstate is the same as one turned 135 in the first place.
        let a = rotation(r#"{"origin": [8, 8, 8], "axis": "y", "angle": 45}"#).turned([0, 90, 0]);
        let b = rotation(r#"{"origin": [8, 8, 8], "axis": "y", "angle": 45}"#);
        for i in 0..3 {
            for j in 0..3 {
                assert!((a.a[i][j] - b.a[i][j]).abs() < 1e-5, "{a:?} vs {b:?}");
            }
        }
    }

    /// A mirrored face would need a bit in the packed record and a branch in the
    /// shader. It never comes up, and this is why: every face's `(s, t)` sits
    /// the same way round against its own normal, so a proper rotation can only
    /// ever carry one frame onto another by a quarter turn.
    #[test]
    fn every_face_frame_has_the_same_handedness() {
        for (dir, (s, t)) in FACE_FRAME.iter().enumerate() {
            let n = NORMALS[dir].map(|v| v as f32);
            let cross = [
                s[1] * t[2] - s[2] * t[1],
                s[2] * t[0] - s[0] * t[2],
                s[0] * t[1] - s[1] * t[0],
            ];
            assert_eq!(cross, [-n[0], -n[1], -n[2]], "dir {dir}");
        }
    }

    /// Vanilla turns a face's texture with the model unless the variant says
    /// `uvlock`. The renderer reads faces world-aligned, so this is the turn
    /// that has to be put back -- and it is the difference between a rotated
    /// log's bark running up the trunk and running around it.
    #[test]
    fn a_turned_model_carries_its_texture_round_with_it() {
        // An unturned model needs no correction anywhere.
        for dir in 0..6 {
            assert_eq!(frame_turn(dir, [0, 0, 0]), 0, "dir {dir}");
        }
        // A quarter turn about Y takes the top face's texture with it, and the
        // bottom face's the other way, because down's `t` runs against up's.
        assert_eq!(frame_turn(1, [0, 90, 0]), 1);
        assert_eq!(frame_turn(0, [0, 90, 0]), 3);
        assert_eq!(frame_turn(1, [0, 180, 0]), 2);
        // A side face turned about Y lands on another side face upright.
        assert_eq!(frame_turn(2, [0, 90, 0]), 0);
        // Four quarter turns is no turn.
        assert_eq!(frame_turn(1, [0, 360, 0]), 0);
    }

    /// A coincident second element is an overlay, not a second surface. This is
    /// grass_block, and it has to stay one full cube or the bake stops burying
    /// anything behind it.
    #[test]
    fn coincident_elements_become_one_face_with_an_overlay() {
        let face = |s: &str, tinted: bool| {
            Some(FaceTex {
                sprite: s.to_string(),
                tinted,
                uv_rot: 0,
                force_translucent: false,
                uv: [0.0, 0.0, 16.0, 16.0],
                overlay: None,
            })
        };
        let mut base = full_cube("grass_block_side", false, false);
        base.faces[1] = face("grass_block_top", true);
        let mut over = ResolvedElement {
            from: [0.0; 3],
            to: [16.0; 3],
            faces: Default::default(),
            rot: None,
        };
        over.faces[3] = face("grass_block_side_overlay", true);

        let mut els = vec![base, over];
        merge_coincident(&mut els);
        assert_eq!(els.len(), 1);
        let south = els[0].faces[3].as_ref().unwrap();
        assert_eq!(south.sprite, "grass_block_side");
        assert_eq!(south.overlay, Some(("grass_block_side_overlay".to_string(), true)));
        assert!(els[0].is_full_cube(), "still one full cube, so it still buries");

        // A box that is merely near another is not the same box.
        let mut apart = vec![full_cube("stone", false, false), {
            let mut e = full_cube("stone", false, false);
            e.to[1] = 8.0;
            e
        }];
        merge_coincident(&mut apart);
        assert_eq!(apart.len(), 2);
    }

    #[test]
    fn short_name_accepts_every_spelling_the_jar_uses() {
        assert_eq!(short_name("minecraft:block/stone"), "stone");
        assert_eq!(short_name("block/stone"), "stone");
        assert_eq!(short_name("stone"), "stone");
    }
}
