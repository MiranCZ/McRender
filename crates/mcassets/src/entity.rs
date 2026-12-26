//! The blocks Java draws from code: chests, banners, heads, shulker boxes,
//! decorated pots, conduits and copper golem statues.
//!
//! Their block models name a particle sprite and nothing else. The shapes are in
//! the game's classes, as boxes that each unfold onto a sheet in
//! `textures/entity/`, and they are written down here: sizes, places and sheet
//! offsets are the game's own numbers, in its own frame, and so are the
//! transforms that carry them into the block.
//!
//! What comes out is what a model file would have said, so nothing downstream
//! knows the difference. Each face is cut off its sheet into a sprite of its own,
//! because the renderer addresses a sprite in 32nds and a sheet is 64 texels
//! across or more.
//!
//! Not here: what a save keeps beside the block rather than in it. A banner's
//! pattern, the face on a player's head and a pot's sherds all are, so a banner
//! is plain, a player's head is Steve's and a pot is brick.

use crate::atlas::MipStrategy;
use crate::model::{self, axis_mat, dot3, mat_apply, mat_mul, mat_t, FaceTex, Mat3, ResolvedElement, ResolvedModel, Rot};
use crate::sprite::{self, Sprite};
use std::collections::{BTreeMap, HashMap};
use std::f32::consts::{FRAC_PI_2, FRAC_PI_3, FRAC_PI_4, PI};
use std::path::Path;

/// One box as the game writes it: where it unfolds from on the sheet, its low
/// corner and its size. Mostly in a frame whose y points down.
#[derive(Clone, Copy)]
struct Cube {
    sheet_at: [i32; 2],
    at: [f32; 3],
    size: [i32; 3],
    /// Grown by this much on every side, without the art noticing.
    grow: f32,
    mirror: bool,
    /// Which of [`model::DIRS`] have a face.
    faces: u8,
}

const ALL: u8 = 0x3f;

fn cube(sheet_at: [i32; 2], at: [f32; 3], size: [i32; 3]) -> Cube {
    Cube { sheet_at, at, size, grow: 0.0, mirror: false, faces: ALL }
}

/// Turn, then scale, then move.
#[derive(Clone, Copy)]
struct Pose {
    turn: Mat3,
    scale: f32,
    shift: [f32; 3],
}

const UNTURNED: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

fn turn(axis: usize, radians: f32) -> Mat3 {
    axis_mat(axis, radians.to_degrees())
}

fn moved(shift: [f32; 3]) -> Pose {
    Pose { turn: UNTURNED, scale: 1.0, shift }
}

/// A part's offset and its angles, which the game applies x first.
fn posed(shift: [f32; 3], [x, y, z]: [f32; 3]) -> Pose {
    Pose { turn: mat_mul(&turn(2, z), &mat_mul(&turn(1, y), &turn(0, x))), scale: 1.0, shift }
}

/// Half a turn about an axis: what the game writes as a scale by -1 across the
/// other two, to stand a y-down model up.
fn flipped(axis: usize) -> Mat3 {
    std::array::from_fn(|r| std::array::from_fn(|c| if r != c { 0.0 } else if r == axis { 1.0 } else { -1.0 }))
}

impl Pose {
    /// This pose of something already in `inner`.
    fn of(&self, inner: &Pose) -> Pose {
        let t = mat_apply(&self.turn, inner.shift);
        Pose {
            turn: mat_mul(&self.turn, &inner.turn),
            scale: self.scale * inner.scale,
            shift: std::array::from_fn(|i| t[i] * self.scale + self.shift[i]),
        }
    }
}

/// A face of an unfolded box: its direction, the way the sheet's columns and
/// rows run across it, and where on the sheet it is given the box's size.
type Unfolded = (usize, [f32; 3], [f32; 3], fn([i32; 3]) -> [i32; 4]);

const UNFOLDED: [Unfolded; 6] = [
    (0, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], |[w, _, d]| [d, 0, w, d]),
    (1, [1.0, 0.0, 0.0], [0.0, 0.0, -1.0], |[w, _, d]| [d + w, 0, w, d]),
    (2, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], |[w, h, d]| [d, d, w, h]),
    (3, [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], |[w, h, d]| [d + w + d, d, w, h]),
    (4, [0.0, 0.0, -1.0], [0.0, 1.0, 0.0], |[_, h, d]| [0, d, d, h]),
    (5, [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], |[w, h, d]| [d + w, d, d, h]),
];

/// The turn that only swaps and flips axes and comes closest to `m`.
fn nearest_square(m: &Mat3) -> Mat3 {
    let mut out = [[0.0; 3]; 3];
    let (mut rows, mut cols) = (vec![0, 1, 2], vec![0, 1, 2]);
    while !rows.is_empty() {
        // The upright axis goes first when it is a tie, so that what stands up
        // stays standing.
        let (r, c) = [1, 0, 2]
            .into_iter()
            .filter(|r| rows.contains(r))
            .flat_map(|r| cols.iter().map(move |&c| (r, c)))
            .fold((rows[0], cols[0]), |a, b| if m[b.0][b.1].abs() > m[a.0][a.1].abs() + 1e-4 { b } else { a });
        out[r][c] = m[r][c].signum();
        rows.retain(|&k| k != r);
        cols.retain(|&k| k != c);
    }
    // Two flips can cancel into a mirror, which is no turn: undo the weakest.
    let det = out[0][0] * (out[1][1] * out[2][2] - out[1][2] * out[2][1])
        - out[0][1] * (out[1][0] * out[2][2] - out[1][2] * out[2][0])
        + out[0][2] * (out[1][0] * out[2][1] - out[1][1] * out[2][0]);
    if det < 0.0 {
        let weak = |r: usize| (0..3).map(|c| (m[r][c] * out[r][c]).abs()).sum::<f32>();
        let r = (0..3).min_by(|&a, &b| weak(a).total_cmp(&weak(b))).unwrap_or(0);
        out[r] = out[r].map(|v| -v);
    }
    out
}

fn dir_along(n: [f32; 3]) -> usize {
    (0..6).max_by(|&a, &b| dot3(model::normal(a), n).total_cmp(&dot3(model::normal(b), n))).unwrap_or(0)
}

/// The sheets, and the sprites cut from them so far.
struct Cutter<'a> {
    dir: &'a Path,
    sheets: HashMap<String, Option<sprite::Image>>,
    cut: BTreeMap<String, Option<Sprite>>,
}

impl Cutter<'_> {
    /// Cut `[x, y, w, h]` out of a sheet. `None` where there is nothing to see:
    /// a sheet that is missing, or a second layer nobody drew on.
    ///
    /// Returns the sprite's name and how much of it the rect takes up, in
    /// sixteenths. The rest repeats the rect's edge, so that nothing foreign
    /// bleeds in at a distance.
    fn face(&mut self, sheet: &str, dye: Option<[u8; 3]>, [x, y, w, h]: [i32; 4]) -> Option<(String, [f32; 2])> {
        let img = self
            .sheets
            .entry(sheet.to_string())
            .or_insert_with(|| {
                let p = self.dir.join(format!("{sheet}.png"));
                sprite::Image::open(&p).map_err(|e| eprintln!("  entity sheet {sheet}: {e:#}")).ok()
            })
            .as_ref()?;
        let size = [16, 32, 64].into_iter().find(|&s| s >= w.max(h))?;
        // A rect is addressed in 32nds of a sprite, so on a large one a face an
        // odd number of texels across is drawn with every texel doubled.
        let wide = |n: i32| if n * 32 % size == 0 { 1 } else { size / 32 };
        let (kx, ky) = (wide(w), wide(h));
        let dyed = dye.map_or(String::new(), |d| format!("#{:02x}{:02x}{:02x}", d[0], d[1], d[2]));
        let name = format!("entity/{sheet}{dyed}@{x},{y},{w},{h}");
        self.cut
            .entry(name.clone())
            .or_insert_with(|| {
                let texel = |px: i32, py: i32| {
                    let at = [x + (px / kx).min(w - 1), y + (py / ky).min(h - 1)];
                    let mut c = img.texel(at);
                    // The game multiplies the colours as the files have them.
                    if let Some(d) = dye {
                        for i in 0..3 {
                            c[i] = ((c[i] as u32 * d[i] as u32 + 127) / 255) as u8;
                        }
                    }
                    c
                };
                let rgba: Vec<u8> = (0..size * size).flat_map(|i| texel(i % size, i / size)).collect();
                rgba.chunks_exact(4).any(|p| p[3] != 0).then(|| Sprite {
                    name: name.clone(),
                    size: size as u32,
                    alpha: sprite::classify(&rgba),
                    rgba,
                    frames: 1,
                })
            })
            .as_ref()?;
        let part = |n: i32, k: i32| (n * k) as f32 * 16.0 / size as f32;
        Some((name, [part(w, kx), part(h, ky)]))
    }

    /// One box as a model element, or `None` if none of it shows.
    fn place(&mut self, c: &Cube, pose: &Pose, sheet: &str, dye: Option<[u8; 3]>) -> Option<ResolvedElement> {
        // Whatever can be done by swapping axes is done to the box, which leaves
        // nothing to turn at render time for all but the odd angles.
        let square = nearest_square(&pose.turn);
        let rest = mat_mul(&pose.turn, &mat_t(&square));
        let corner = |hi: bool| {
            let p = std::array::from_fn(|i| {
                let at = if hi { c.at[i] + c.size[i] as f32 + c.grow } else { c.at[i] - c.grow };
                at * pose.scale
            });
            let q = mat_apply(&square, p);
            std::array::from_fn::<f32, 3, _>(|i| q[i] + pose.shift[i])
        };
        let (a, b) = (corner(false), corner(true));
        let mut e = ResolvedElement {
            from: std::array::from_fn(|i| a[i].min(b[i])),
            to: std::array::from_fn(|i| a[i].max(b[i])),
            faces: Default::default(),
            rot: (0..3)
                .any(|r| (rest[r][r] - 1.0).abs() > 1e-5)
                .then(|| Rot { a: mat_t(&rest), origin: pose.shift }),
        };
        for (dir, u, v, rect) in UNFOLDED {
            if c.faces & (1 << dir) == 0 {
                continue;
            }
            let [x, y, w, h] = rect(c.size);
            if w == 0 || h == 0 {
                continue;
            }
            let at = [c.sheet_at[0] + x, c.sheet_at[1] + y, w, h];
            let Some((sprite, [pu, pv])) = self.face(sheet, dye, at) else { continue };
            // A mirrored box is the plain one seen in a mirror, art and all.
            let carry = |n: [f32; 3]| mat_apply(&square, if c.mirror { [-n[0], n[1], n[2]] } else { n });
            let to = dir_along(carry(model::normal(dir)));
            let (uv_rot, upside_down) = model::frame_of(to, carry(u), carry(v));
            e.faces[to] = Some(FaceTex {
                sprite,
                tinted: false,
                uv_rot,
                force_translucent: false,
                uv: if upside_down { [0.0, pv, pu, 0.0] } else { [0.0, 0.0, pu, pv] },
                overlay: None,
            });
        }
        e.faces.iter().any(Option::is_some).then_some(e)
    }

    fn model(&mut self, sheet: &str, stand: &Pose, parts: &[(Pose, Cube)]) -> ResolvedModel {
        let elements = parts.iter().filter_map(|(p, c)| self.place(c, &stand.of(p), sheet, None)).collect();
        ResolvedModel { elements, particle: None }
    }
}

/// A block's states in the shape a blockstate file would have given them: the
/// properties that matter, and a model for each way of setting them. The first
/// is what the block looks like when nothing is said about it.
pub struct States {
    pub props: Vec<String>,
    pub models: Vec<(String, ResolvedModel)>,
}

/// `Direction.toYRot`. North first, which is what the contact sheet looks at.
const FACINGS: [(&str, f32); 4] = [("north", 180.0), ("east", 270.0), ("south", 0.0), ("west", 90.0)];

/// Turned the way every one of these renderers turns: clockwise from south.
fn yaw(degrees: f32) -> Mat3 {
    axis_mat(1, -degrees)
}

const DYES: [(&str, u32); 16] = [
    ("white", 0xF9FFFE),
    ("orange", 0xF9801D),
    ("magenta", 0xC74EBD),
    ("light_blue", 0x3AB3DA),
    ("yellow", 0xFED83D),
    ("lime", 0x80C71F),
    ("pink", 0xF38BAA),
    ("gray", 0x474F52),
    ("light_gray", 0x9D9D97),
    ("cyan", 0x169C9C),
    ("purple", 0x8932B8),
    ("blue", 0x3C44AA),
    ("brown", 0x835432),
    ("green", 0x5E7C16),
    ("red", 0xB02E26),
    ("black", 0x1D1D21),
];

/// Every block drawn from code, and the sprites their faces wear. `dir` is the
/// unpacked `textures/entity`.
pub fn build(dir: &Path) -> (HashMap<String, States>, Vec<(Sprite, MipStrategy)>) {
    let mut cut = Cutter { dir, sheets: HashMap::new(), cut: BTreeMap::new() };
    let mut out = HashMap::new();
    let props = |p: &[&str]| p.iter().map(|s| s.to_string()).collect::<Vec<_>>();

    // --- chests ---------------------------------------------------------------
    let mut chests = vec![("chest".into(), "normal".into()), ("trapped_chest".into(), "trapped".into())];
    for (stage, sheet) in COPPER {
        for wax in ["", "waxed_"] {
            chests.push((format!("{wax}{stage}copper_chest"), format!("copper{sheet}")));
        }
    }
    for (block, sheet) in chests {
        let mut models = Vec::new();
        for (half, suffix) in [("single", ""), ("left", "_left"), ("right", "_right")] {
            for (facing, deg) in FACINGS {
                let m = cut.model(&format!("chest/{sheet}{suffix}"), &on_floor(yaw(deg), 0.0), &chest(half));
                models.push((format!("facing={facing},type={half}"), m));
            }
        }
        out.insert(block, States { props: props(&["facing", "type"]), models });
    }
    let models = FACINGS
        .map(|(f, deg)| (format!("facing={f}"), cut.model("chest/ender", &on_floor(yaw(deg), 0.0), &chest("single"))));
    out.insert("ender_chest".into(), States { props: props(&["facing"]), models: models.into() });

    // --- shulker boxes --------------------------------------------------------
    let ways = [
        ("up", UNTURNED),
        ("down", turn(0, PI)),
        ("north", mat_mul(&turn(0, FRAC_PI_2), &turn(2, PI))),
        ("south", turn(0, FRAC_PI_2)),
        ("west", mat_mul(&turn(0, FRAC_PI_2), &turn(2, FRAC_PI_2))),
        ("east", mat_mul(&turn(0, FRAC_PI_2), &turn(2, -FRAC_PI_2))),
    ];
    for dye in std::iter::once("").chain(DYES.map(|d| d.0)) {
        let (block, sheet) = match dye {
            "" => ("shulker_box".to_string(), "shulker/shulker".to_string()),
            d => (format!("{d}_shulker_box"), format!("shulker/shulker_{d}")),
        };
        let models = ways
            .iter()
            .map(|(facing, r)| {
                let stand = Pose { turn: *r, scale: 1.0, shift: [8.0; 3] }
                    .of(&Pose { turn: flipped(0), ..moved([0.0; 3]) })
                    .of(&moved([0.0, 8.0, 0.0]));
                (format!("facing={facing}"), cut.model(&sheet, &stand, &shulker()))
            })
            .collect();
        out.insert(block, States { props: props(&["facing"]), models });
    }

    // --- heads ----------------------------------------------------------------
    type Head = (&'static str, &'static str, fn() -> Vec<(Pose, Cube)>);
    let heads: [Head; 7] = [
        ("skeleton_%skull", "skeleton/skeleton", || head(false)),
        ("wither_skeleton_%skull", "skeleton/wither_skeleton", || head(false)),
        ("creeper_%head", "creeper/creeper", || head(false)),
        ("zombie_%head", "zombie/zombie", || head(true)),
        ("player_%head", "player/wide/steve", || head(true)),
        ("piglin_%head", "piglin/piglin", piglin),
        ("dragon_%head", "enderdragon/dragon", dragon),
    ];
    for (name, sheet, parts) in heads {
        let parts = parts();
        let models = (0..16)
            .map(|r| {
                let stand = on_floor(mat_mul(&yaw(r as f32 * 22.5), &flipped(2)), 0.0);
                (format!("rotation={r}"), cut.model(sheet, &stand, &parts))
            })
            .collect();
        out.insert(name.replace('%', ""), States { props: props(&["rotation"]), models });
        let models = FACINGS
            .map(|(facing, deg)| {
                // Off the wall by a quarter of a block, looking away from it.
                let away = mat_apply(&yaw(deg), [0.0, 0.0, 1.0]);
                let shift = [8.0 - 4.0 * away[0], 4.0, 8.0 - 4.0 * away[2]];
                let stand = Pose { turn: mat_mul(&yaw(deg + 180.0), &flipped(2)), scale: 1.0, shift };
                (format!("facing={facing}"), cut.model(sheet, &stand, &parts))
            })
            .into();
        out.insert(name.replace('%', "wall_"), States { props: props(&["facing"]), models });
    }

    // --- banners --------------------------------------------------------------
    for (dye, rgb) in DYES {
        let rgb = [(rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8];
        let mut hang = |standing: bool, deg: f32| {
            let stand = Pose { scale: 2.0 / 3.0, ..on_floor(mat_mul(&yaw(deg), &flipped(0)), 0.0) };
            let (frame, flag) = banner(standing);
            let mut m = cut.model("banner/banner_base", &stand, &frame);
            // The cloth is a white sheet under its dye.
            m.elements.extend(cut.place(&flag.1, &stand.of(&flag.0), "banner/base", Some(rgb)));
            m
        };
        let models = (0..16).map(|r| (format!("rotation={r}"), hang(true, r as f32 * 22.5))).collect();
        let wall = FACINGS.map(|(f, deg)| (format!("facing={f}"), hang(false, deg))).into();
        out.insert(format!("{dye}_banner"), States { props: props(&["rotation"]), models });
        out.insert(format!("{dye}_wall_banner"), States { props: props(&["facing"]), models: wall });
    }

    // --- decorated pots, conduits ---------------------------------------------
    let models = FACINGS
        .map(|(f, deg)| {
            let stand = on_floor(yaw(deg + 180.0), 0.0).of(&moved([0.0; 3]));
            let mut m = cut.model("decorated_pot/decorated_pot_base", &stand, &pot());
            m.elements.extend(cut.model("decorated_pot/decorated_pot_side", &stand, &pot_sides()).elements);
            (format!("facing={f}"), m)
        })
        .into();
    out.insert("decorated_pot".into(), States { props: props(&["facing"]), models });
    let shell = [(moved([8.0; 3]), cube([0, 0], [-3.0; 3], [6; 3]))];
    let models = vec![(String::new(), cut.model("conduit/base", &moved([0.0; 3]), &shell))];
    out.insert("conduit".into(), States { props: vec![], models });

    // --- copper golem statues -------------------------------------------------
    for (stage, sheet) in COPPER {
        let mut models = Vec::new();
        for pose in ["standing", "running", "sitting", "star"] {
            for (facing, deg) in FACINGS {
                let stand = on_floor(mat_mul(&yaw(deg + 180.0), &flipped(2)), 0.0);
                let m = cut.model(&format!("copper_golem/copper_golem{sheet}"), &stand, &golem(pose));
                models.push((format!("copper_golem_pose={pose},facing={facing}"), m));
            }
        }
        for wax in ["", "waxed_"] {
            out.insert(
                format!("{wax}{stage}copper_golem_statue"),
                States { props: props(&["copper_golem_pose", "facing"]), models: models.clone() },
            );
        }
    }

    let sprites = cut
        .cut
        .into_values()
        .flatten()
        .map(|s| {
            let mips = if s.alpha == sprite::Alpha::Cutout { MipStrategy::KeepCoverage } else { MipStrategy::Mean };
            (s, mips)
        })
        .collect();
    (out, sprites)
}

const COPPER: [(&str, &str); 4] =
    [("", ""), ("exposed_", "_exposed"), ("weathered_", "_weathered"), ("oxidized_", "_oxidized")];

/// Turned about the middle of the block and stood on its floor.
fn on_floor(turn: Mat3, up: f32) -> Pose {
    Pose { turn, scale: 1.0, shift: [8.0, up, 8.0] }
}

// ---------------------------------------------------------------------------
// The shapes
// ---------------------------------------------------------------------------

/// `ChestModel`, whose corner is the block's rather than its middle. The lid
/// comes first because its sides lie in the same plane as the body's where the
/// two overlap, and the first of two is the one that is seen.
fn chest(half: &str) -> Vec<(Pose, Cube)> {
    let (x, w, lock, open) = match half {
        "left" => (0.0, 15, (0.0, 1), 1 << 4),
        "right" => (1.0, 15, (15.0, 1), 1 << 5),
        _ => (1.0, 14, (7.0, 2), 0),
    };
    // The two halves of a pair have no wall between them.
    let part = |c: Cube| Cube { faces: ALL & !open, ..c };
    vec![
        (moved([-8.0, 9.0, -7.0]), part(cube([0, 0], [x, 0.0, 0.0], [w, 5, 14]))),
        (moved([-8.0, 0.0, -8.0]), part(cube([0, 19], [x, 0.0, 1.0], [w, 10, 14]))),
        (moved([-8.0, 9.0, -7.0]), part(cube([0, 0], [lock.0, -2.0, 14.0], [lock.1, 4, 1]))),
    ]
}

/// `ShulkerModel`, closed. The lid reaches down over the base and is ragged at
/// its lower edge, so the base sits a hair inside it.
fn shulker() -> Vec<(Pose, Cube)> {
    vec![
        (moved([0.0; 3]), cube([0, 0], [-8.0, -16.0, -8.0], [16, 12, 16])),
        (moved([0.0; 3]), Cube { grow: -0.03, ..cube([0, 28], [-8.0, -8.0, -8.0], [16, 8, 16]) }),
    ]
}

/// `SkullModel`. People and zombies have a second layer around the first.
fn head(hat: bool) -> Vec<(Pose, Cube)> {
    let skull = cube([0, 0], [-4.0, -8.0, -4.0], [8, 8, 8]);
    let mut parts = vec![(moved([0.0; 3]), skull)];
    if hat {
        parts.push((moved([0.0; 3]), Cube { sheet_at: [32, 0], grow: 0.25, ..skull }));
    }
    parts
}

/// `AbstractPiglinModel.addHead`, with the ears where `PiglinHeadModel` holds
/// them while nothing powers it.
fn piglin() -> Vec<(Pose, Cube)> {
    let ear = 0.7;
    vec![
        (moved([0.0; 3]), cube([0, 0], [-5.0, -8.0, -4.0], [10, 8, 8])),
        (moved([0.0; 3]), cube([31, 1], [-2.0, -4.0, -5.0], [4, 4, 1])),
        (moved([0.0; 3]), cube([2, 4], [2.0, -2.0, -5.0], [1, 2, 1])),
        (moved([0.0; 3]), cube([2, 0], [-3.0, -2.0, -5.0], [1, 2, 1])),
        (posed([4.5, -6.0, 0.0], [0.0, 0.0, -ear]), cube([51, 6], [0.0, 0.0, -2.0], [1, 5, 4])),
        (posed([-4.5, -6.0, 0.0], [0.0, 0.0, ear]), cube([39, 6], [-1.0, 0.0, -2.0], [1, 5, 4])),
    ]
}

/// `DragonHeadModel`, its jaw as far open as it is at rest.
fn dragon() -> Vec<(Pose, Cube)> {
    let head = Pose { scale: 0.75, ..moved([0.0, -7.986666, 0.0]) };
    let jaw = head.of(&posed([0.0, 4.0, -8.0], [0.2, 0.0, 0.0]));
    let mirrored = |c: Cube| Cube { mirror: true, ..c };
    vec![
        (head, cube([176, 44], [-6.0, -1.0, -24.0], [12, 5, 16])),
        (head, cube([112, 30], [-8.0, -8.0, -10.0], [16, 16, 16])),
        (head, mirrored(cube([0, 0], [-5.0, -12.0, -4.0], [2, 4, 6]))),
        (head, mirrored(cube([112, 0], [-5.0, -3.0, -22.0], [2, 2, 4]))),
        (head, cube([0, 0], [3.0, -12.0, -4.0], [2, 4, 6])),
        (head, cube([112, 0], [3.0, -3.0, -22.0], [2, 2, 4])),
        (jaw, cube([176, 65], [-6.0, 0.0, -16.0], [12, 4, 16])),
    ]
}

/// `BannerModel` and `BannerFlagModel`: the wood, and the cloth. The cloth hangs
/// straight, where the game has it stir.
fn banner(standing: bool) -> (Vec<(Pose, Cube)>, (Pose, Cube)) {
    let (top, back) = if standing { (-44.0, -1.0) } else { (-20.5, 9.5) };
    let mut wood = vec![(moved([0.0; 3]), cube([0, 42], [-10.0, top, back], [20, 2, 2]))];
    if standing {
        wood.push((moved([0.0; 3]), cube([44, 0], [-1.0, -42.0, -1.0], [2, 42, 2])));
    }
    (wood, (moved([0.0, top, back + 1.0]), cube([0, 0], [-10.0, 0.0, -2.0], [20, 40, 1])))
}

/// `DecoratedPotRenderer.createBaseLayer`, its corner the block's.
fn pot() -> Vec<(Pose, Cube)> {
    let neck = posed([-8.0, 37.0, 8.0], [PI, 0.0, 0.0]);
    let plate = |up: f32, dir: u8| {
        (moved([-7.0, up, -7.0]), Cube { faces: 1 << dir, ..cube([-14, 13], [0.0; 3], [14, 0, 14]) })
    };
    vec![
        (neck, Cube { grow: -0.1, ..cube([0, 0], [4.0, 17.0, 4.0], [8, 3, 8]) }),
        (neck, Cube { grow: 0.2, ..cube([0, 5], [5.0, 20.0, 5.0], [6, 1, 6]) }),
        plate(16.0, 1),
        plate(0.0, 0),
    ]
}

fn pot_sides() -> Vec<(Pose, Cube)> {
    let side = Cube { faces: 1 << 2, ..cube([1, 0], [0.0; 3], [14, 16, 0]) };
    [
        ([7.0, 16.0, -7.0], [0.0, 0.0, PI]),
        ([-7.0, 16.0, -7.0], [0.0, -FRAC_PI_2, PI]),
        ([7.0, 16.0, 7.0], [0.0, FRAC_PI_2, PI]),
        ([-7.0, 16.0, 7.0], [PI, 0.0, 0.0]),
    ]
    .map(|(at, angles)| (posed(at, angles), side))
    .into()
}

/// `CopperGolemModel`, in the four poses a statue is worn into.
fn golem(pose: &str) -> Vec<(Pose, Cube)> {
    let still = |p: [f32; 3]| moved(p);
    let grown = |grow: f32, c: Cube| Cube { grow, ..c };
    // Every pose cuts the same limbs from the same places on the sheet.
    let torso = |at| cube([0, 15], at, [8, 6, 6]);
    let face = |at| cube([0, 0], at, [8, 5, 10]);
    let nose = |at| cube([56, 0], at, [2, 3, 2]);
    let rod = |at| grown(-0.015, cube([37, 8], at, [2, 4, 2]));
    let knob = |at| grown(-0.015, cube([37, 0], at, [4, 4, 4]));
    let arms = |r, l| [cube([36, 16], r, [3, 10, 4]), cube([50, 16], l, [3, 10, 4])];
    let legs = |r, l| [cube([0, 27], r, [4, 5, 4]), cube([16, 27], l, [4, 5, 4])];
    match pose {
        "running" => {
            let body = still([-1.064, -5.0, 0.0]);
            let head = body.of(&still([0.7, -5.6, -1.8]));
            let [ra, la] = arms([-3.052, -1.11, -2.036], [0.032, -1.1, -2.0]);
            let [rl, ll] = legs([-1.856, -0.1, -1.09], [-2.088, -0.1, -2.0]);
            vec![
                (body.of(&posed([1.1, 0.1, 0.7], [0.1204, -0.0064, -0.0779])), torso([-4.02, -6.116, -3.5])),
                (head, face([-4.0, -5.1, -5.0])),
                (head, nose([-1.02, -2.1, -6.0])),
                (head, rod([-1.02, -9.1, -1.0])),
                (head, knob([-2.0, -13.1, -2.0])),
                (body.of(&still([-4.0, -6.0, 0.0])).of(&posed([0.7, -0.248, -1.62], [1.0036, 0.0, 0.0])), ra),
                (body.of(&still([4.0, -6.0, 0.0])).of(&posed([0.732, 0.0, 0.0], [-0.8715, -0.0535, -0.0449])), la),
                (still([-3.064, -5.0, 0.0]).of(&posed([1.048, 0.0, -0.9], [-0.8727, 0.0, 0.0])), rl),
                (still([0.936, -5.0, 0.0]).of(&posed([1.0, 0.0, 0.0], [FRAC_PI_4, 0.0, 0.0])), ll),
            ]
        }
        "sitting" => {
            let body = still([0.0, -3.0, 2.325]);
            let head = body.of(&still([0.0, -6.0, -0.2]));
            let [ra, la] = arms([-3.075, -0.9733, -1.9966], [0.075, -1.0443, -1.8997]);
            let [rl, ll] = legs([-2.0, 0.975, 0.0], [-2.0, 0.975, 0.0]);
            let shoulder = |x, z| body.of(&posed([x, -5.6, z], [0.4363, 0.0, 0.0]));
            vec![
                (body, cube([3, 19], [-3.0, -4.0, -4.525], [6, 1, 6])),
                (body, torso([-4.0, -3.0, -3.525])),
                (body.of(&posed([0.0, -1.0, -4.325], [0.0, 0.0, -PI])), cube([3, 18], [-4.0, -3.0, -2.2], [8, 6, 3])),
                (head, rod([-1.0, -7.0, -3.3])),
                (head, knob([-2.0, -11.0, -4.3])),
                (head, face([-4.0, -3.0, -7.325])),
                (head, nose([-1.0, 0.0, -8.325])),
                (shoulder(-4.0, -1.8).of(&posed([0.0, 0.0893, 0.1198], [-FRAC_PI_3, 0.0, 0.0])), ra),
                (shoulder(4.0, -1.7).of(&posed([0.0, -0.0015, -0.0808], [-FRAC_PI_3, 0.0, 0.0])), la),
                (still([-2.1, -2.1, -2.075]).of(&posed([0.05, -1.9, 1.075], [-FRAC_PI_2, 0.0, 0.0])), rl),
                (still([2.0, -2.0, -2.075]).of(&posed([0.05, -2.0, 1.075], [-FRAC_PI_2, 0.0, 0.0])), ll),
            ]
        }
        // Standing, or a star with its arms and legs flung out.
        _ => {
            let body = still([0.0, -5.0, 0.0]);
            let head = body.of(&still([0.0, -6.0, 0.0]));
            let mut parts = vec![
                (body, torso([-4.0, -6.0, -3.0])),
                (head, grown(0.015, face([-4.0, -5.0, -5.0]))),
                (head, nose([-1.0, -2.0, -6.0])),
                (head, rod([-1.0, -9.0, -1.0])),
                (head, knob([-2.0, -13.0, -2.0])),
            ];
            if pose == "star" {
                let [ra, la] = arms([-1.5, -5.0, -2.0], [-1.5, -5.0, -2.0]);
                let [rl, ll] = legs([-2.0, -2.5, -2.0], [-2.0, -2.5, -2.0]);
                parts.extend([
                    (body.of(&still([-4.0, -6.0, 0.0])).of(&posed([1.0, 1.0, 0.0], [0.0, 0.0, 1.9199])), ra),
                    (body.of(&still([4.0, -6.0, 0.0])).of(&posed([-1.0, 1.0, 0.0], [0.0, 0.0, -1.9199])), la),
                    (still([-3.0, -5.0, 0.0]).of(&posed([0.35, 2.0, 0.01], [0.0, 0.0, 0.2618])), rl),
                    (still([1.0, -5.0, 0.0]).of(&posed([1.65, 2.0, 0.0], [0.0, 0.0, -0.2618])), ll),
                ]);
            } else {
                let [ra, la] = arms([-3.0, -1.0, -2.0], [0.0, -1.0, -2.0]);
                let [rl, ll] = legs([-4.0, 0.0, -2.0], [0.0, 0.0, -2.0]);
                parts.extend([
                    (body.of(&still([-4.0, -6.0, 0.0])), ra),
                    (body.of(&still([4.0, -6.0, 0.0])), la),
                    (still([0.0, -5.0, 0.0]), rl),
                    (still([0.0, -5.0, 0.0]), ll),
                ]);
            }
            parts
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn det(m: &Mat3) -> f32 {
        let c = |a: [f32; 3], b: [f32; 3]| [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
        dot3(m[0], c(m[1], m[2]))
    }

    /// What is left to turn at render time has to be small, and the part folded
    /// into the box has to be a turn: a mirror would swap a chest's handedness.
    #[test]
    fn the_square_part_of_a_turn_is_a_turn_and_leaves_little() {
        for k in 0..16 {
            for f in [UNTURNED, flipped(0), flipped(2)] {
                let m = mat_mul(&yaw(k as f32 * 22.5), &f);
                let s = nearest_square(&m);
                assert!((det(&s) - 1.0).abs() < 1e-5, "{k}: {s:?}");
                let rest = mat_mul(&m, &mat_t(&s));
                let cos = (rest[0][0] + rest[1][1] + rest[2][2] - 1.0) / 2.0;
                assert!(cos > 0.7, "{k}: {rest:?}");
                assert!((rest[1][1] - 1.0).abs() < 1e-5, "what stands up stays standing");
            }
        }
    }

    /// Follow a texel through the renderer's own mapping, on every face of a box
    /// in every quarter turn, and find it where the game's unfolding puts it.
    #[test]
    fn art_lands_where_the_box_unfolds_it() {
        let rotate = |[s, t]: [f32; 2], q: u8| match q {
            1 => [t, 1.0 - s],
            2 => [1.0 - s, 1.0 - t],
            3 => [1.0 - t, s],
            _ => [s, t],
        };
        for quarter in 0..4 {
            for stand in [UNTURNED, flipped(0), flipped(1), flipped(2), turn(0, FRAC_PI_2), turn(2, FRAC_PI_2)] {
                let m = nearest_square(&mat_mul(&yaw(quarter as f32 * 90.0), &stand));
                for (dir, u, v, _) in UNFOLDED {
                    for mirror in [false, true] {
                        let carry = |n: [f32; 3]| mat_apply(&m, if mirror { [-n[0], n[1], n[2]] } else { n });
                        let (to, u, v) = (dir_along(carry(model::normal(dir))), carry(u), carry(v));
                        let (rot, upside_down) = model::frame_of(to, u, v);
                        // Three quarters along the columns, a quarter down the rows.
                        let p: [f32; 3] = std::array::from_fn(|i| 0.5 + 0.25 * u[i] - 0.25 * v[i]);
                        let [s, t] = rotate(model::face_st(p, to), rot);
                        let t = if upside_down { 1.0 - t } else { t };
                        assert!((s - 0.75).abs() < 1e-4 && (t - 0.25).abs() < 1e-4, "{quarter} {dir}->{to}: {s} {t}");
                    }
                }
            }
        }
    }
}
