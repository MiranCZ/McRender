//! Which block lights can be seen from where.
//!
//! A cave window holds a quarter of a million lights and any one wall is lit by
//! a few dozen of them. The shader follows one light per shadow ray, so what
//! decides the noise is how often that is a light the wall can see at all. This
//! works it out ahead of time, brick by brick: the lights that reach it, and how
//! much of it each one reaches.
//!
//! It is a hint and never a verdict. A few rays between voxel centres miss
//! narrow openings, so the shader still samples the lights that are not on the
//! list, and the image converges to the same answer whatever is written here.
//!
//! Testing hundreds of lights against every brick of a window would take
//! minutes, and a camera sees one brick in fifty. So lists are made for the
//! bricks a view touches, found by tracing a coarse grid of its rays, and kept
//! for as long as the window is.

use crate::brick::{voxel_bit, BrickVolume, BRICK, EMPTY};
use rayon::prelude::*;
use std::collections::HashMap;

/// Marks a list entry that stands for a whole cluster rather than one light.
pub const CLUSTER: u32 = 1 << 23;
/// Most entries on one brick's list: what 8 bits can number, for the alias table.
const MAX_LISTED: usize = 255;
/// Candidate clusters a brick is tested against.
const CANDIDATES: usize = 800;
/// Points of a brick each candidate is tested from.
const POINTS: usize = 16;
/// How far to look for candidates, in blocks.
const RANGE: i32 = 128;
/// Within this many bricks of a point, lights are listed one by one.
pub const APART: i32 = 1;
/// How far from a brick's corner an entry's position can be written.
const REACH: i32 = 256;
/// Blocks per step of how far a cluster spreads. Three cover the diagonal of a
/// brick, corner voxel to corner voxel, and a single light has none.
const SPREAD: f32 = 4.3;
/// Blocks along one side of the buckets clusters are found through.
const BUCKET: i32 = 32;
/// What a light only a neighbouring brick was found to see is credited with, as
/// a fraction of what it is worth there.
const HEARSAY: f32 = 0.25;
/// How far along a camera ray the air is worth a list, in blocks. The glow in
/// the haze beyond is drawn from the common list.
const AIR: f32 = 160.0;

/// The lights of one brick, which sit next to each other in the light list.
pub struct Cluster {
    /// Middle of its lights weighted by brightness, from the window's corner.
    pub mid: [f32; 3],
    /// Farthest any of them is from there.
    pub radius: f32,
    pub luma: f32,
    pub first: u32,
    pub count: u32,
}

/// The camera a set of lists is made for. `right` and `up` are unit vectors.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct View {
    pub pos: [f32; 3],
    pub fwd: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub tan_half_fov: f32,
    pub aspect: f32,
}

/// One brick's list. The first word is how many entries follow and, in the top
/// 8 bits, what share of the light left off it gets here, out of 255. An entry is
/// five words, everything it takes to weigh it without looking elsewhere:
///
/// - a light or cluster in the low 24 bits and the share of the brick it reaches
///   in the top 8, ascending so the shader can search them;
/// - where it is, in half blocks from [`REACH`] blocks below the brick's corner,
///   10 bits an axis, and in the top 2 bits how far from there its lights
///   reach, in steps of [`SPREAD`];
/// - its brightness times that share, as an `f32`;
/// - the odds of drawing it from the [`alias_table`], as an `f32`;
/// - what the table holds at this slot: the entry that replaces it in the low 8
///   bits and how likely it is to stand in the rest.
pub type List = Vec<u32>;

/// Everything about a window's lights that does not depend on the camera.
pub struct LightField {
    min: [i32; 3],
    at: Vec<[i32; 3]>,
    luma: Vec<f32>,
    pub clusters: Vec<Cluster>,
    /// Per light: its cluster, and the running total of luma through its cluster
    /// as a fraction of the whole.
    pub member: Vec<(u32, f32)>,
    /// How far each cluster is seen: as far as its best light.
    reach: Vec<u32>,
    buckets: HashMap<[i32; 3], Vec<u32>>,
    walls: Walls,
}

/// What a test of one candidate found.
#[derive(Clone, Copy)]
struct Seen {
    /// Brightness that gets here, and that would with nothing in the way.
    got: f32,
    clear: f32,
    id: u32,
    /// Share of the tests that got through, out of 255.
    share: u32,
}

struct Tested {
    brick: u32,
    seen: Vec<Seen>,
    all: f32,
    reached: f32,
    points: usize,
}

/// Squared distance to a light, floored the way the shader does it.
fn dist2(a: [f32; 3], b: [f32; 3]) -> f32 {
    (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f32>() + 0.75
}

fn brick_of(p: [i32; 3]) -> [i32; 3] {
    p.map(|v| v.div_euclid(BRICK as i32))
}

impl LightField {
    /// `luma` is each emitter's brightness and `reach` its
    /// [`BrickVolume::emitter_reach`], both in list order.
    pub fn new(vol: &BrickVolume, luma: Vec<f32>, reach: &[u32], occludes: &[bool]) -> Self {
        let at: Vec<[i32; 3]> =
            vol.emitters.iter().map(|(p, _)| [0, 1, 2].map(|k| p[k] - vol.min[k])).collect();
        let mut out = Self {
            min: vol.min,
            clusters: Vec::new(),
            member: Vec::with_capacity(at.len()),
            reach: Vec::new(),
            buckets: HashMap::new(),
            walls: Walls::new(vol, occludes),
            at,
            luma,
        };
        let mut from = 0;
        for run in out.at.chunk_by(|a, b| brick_of(*a) == brick_of(*b)) {
            let span = from..from + run.len();
            let l = &out.luma[span.clone()];
            let total: f32 = l.iter().sum();
            let mut mid = [0.0f32; 3];
            let mut so_far = 0.0;
            for (p, l) in run.iter().zip(l) {
                so_far += l;
                out.member.push((out.clusters.len() as u32, so_far / total));
                (0..3).for_each(|k| mid[k] += (p[k] as f32 + 0.5) * l / total);
            }
            let radius = run
                .iter()
                .map(|p| (0..3).map(|k| (p[k] as f32 + 0.5 - mid[k]).powi(2)).sum::<f32>().sqrt())
                .fold(0.0, f32::max);
            let r = &reach[span];
            out.reach.push(
                (0..8).map(|k| r.iter().map(|w| w >> (4 * k) & 15).max().unwrap_or(0) << (4 * k)).sum(),
            );
            out.buckets
                .entry(run[0].map(|v| v / BUCKET))
                .or_default()
                .push(out.clusters.len() as u32);
            out.clusters.push(Cluster { mid, radius, luma: total, first: from as u32, count: run.len() as u32 });
            from += run.len();
        }
        out
    }

    /// Lists for every brick `view` touches that `done` does not already have.
    pub fn lists(&self, view: &View, done: impl Fn(u32) -> bool + Sync) -> Vec<(u32, List)> {
        // Entries have 23 bits to name a light with.
        if self.at.is_empty() || self.at.len() >= CLUSTER as usize {
            return Vec::new();
        }
        let touched = self.touched(view);
        let tested: Vec<Tested> =
            touched.into_par_iter().filter(|b| !done(*b)).filter_map(|b| self.test(b)).collect();
        let slot: HashMap<u32, usize> = tested.iter().enumerate().map(|(i, t)| (t.brick, i)).collect();
        tested
            .par_iter()
            .map(|t| {
                let c = self.walls.coord(t.brick);
                let near = (0..27)
                    .filter(|n| *n != 13)
                    .filter_map(|n| self.walls.brick([c[0] + n % 3 - 1, c[1] + n / 3 % 3 - 1, c[2] + n / 9 - 1]))
                    .filter_map(|b| slot.get(&b).map(|i| &tested[*i]));
                (t.brick, self.finish(t, near))
            })
            .collect()
    }

    /// Bricks light is asked for in when this view is rendered: the ones its rays
    /// pass, the ones those end in, and the ones two bounces on from there.
    fn touched(&self, view: &View) -> Vec<u32> {
        const H: u32 = 180;
        let w = (H as f32 * view.aspect).ceil().max(1.0) as u32;
        let org = [0, 1, 2].map(|k| view.pos[k] - self.min[k] as f32);
        let mut all: Vec<u32> = (0..w * H)
            .into_par_iter()
            .fold(Vec::new, |mut out: Vec<u32>, i| {
                let mut rng = i.wrapping_mul(0x9e37_79b9) ^ 0x5bd1_e995;
                let x = ((i % w) as f32 + rand(&mut rng)) / w as f32 * 2.0 - 1.0;
                let y = 1.0 - ((i / w) as f32 + rand(&mut rng)) / H as f32 * 2.0;
                let (x, y) = (x * view.aspect * view.tan_half_fov, y * view.tan_half_fov);
                let d = [0, 1, 2].map(|k| view.fwd[k] + view.right[k] * x + view.up[k] * y);
                if let Some((p, n)) = self.walls.walk(org, d, AIR, 4096.0, &mut out) {
                    for _ in 0..4 {
                        let (mut p, mut n) = (p, n);
                        for _ in 0..2 {
                            let d = cosine(n, &mut rng);
                            match self.walls.walk(p, d, 0.0, 256.0, &mut out) {
                                Some(next) => (p, n) = next,
                                None => break,
                            }
                        }
                    }
                }
                out.sort_unstable();
                out.dedup();
                out
            })
            .reduce(Vec::new, |mut a, b| {
                a.extend(b);
                a.sort_unstable();
                a.dedup();
                a
            });
        all.sort_unstable();
        all.dedup();
        all
    }

    /// The candidates one brick sees, out of the ones that would matter most.
    fn test(&self, brick: u32) -> Option<Tested> {
        let b = self.walls.coord(brick);
        let mid = b.map(|v| (v * BRICK as i32) as f32 + BRICK as f32 / 2.0);
        let lo = b.map(|v| (v * BRICK as i32 - RANGE).div_euclid(BUCKET));
        let hi = b.map(|v| (v * BRICK as i32 + RANGE).div_euclid(BUCKET));
        let mut cand: Vec<(f32, u32)> = Vec::new();
        for z in lo[2]..=hi[2] {
            for y in lo[1]..=hi[1] {
                for x in lo[0]..=hi[0] {
                    for &i in self.buckets.get(&[x, y, z]).into_iter().flatten() {
                        let c = &self.clusters[i as usize];
                        let d2 = dist2(mid, c.mid);
                        cand.push((c.luma / d2.max(48.0) * seen_from(self.reach[i as usize], d2), i));
                    }
                }
            }
        }
        if cand.is_empty() {
            return None;
        }
        if cand.len() > CANDIDATES {
            cand.select_nth_unstable_by(CANDIDATES, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            cand.truncate(CANDIDATES);
        }
        let points = self.walls.open_points(brick);
        if points.is_empty() {
            return None;
        }
        let mut out = Tested { brick, seen: Vec::new(), all: 0.0, reached: 0.0, points: points.len() };
        for (_, i) in cand {
            let c = &self.clusters[i as usize];
            if self.one_by_one(c, b) {
                (c.first..c.first + c.count)
                    .for_each(|l| self.probe(&mut out, &points, l, self.luma[l as usize], |_| l as usize));
            } else {
                // A different light of the cluster from each point.
                let n = points.len() * 2;
                self.probe(&mut out, &points, i | CLUSTER, c.luma, |p| {
                    c.first as usize + (p * 2 + 1) * c.count as usize / n
                });
            }
        }
        Some(out)
    }

    /// Brightness and position of a list entry.
    fn light(&self, id: u32) -> (f32, [f32; 3]) {
        if id & CLUSTER != 0 {
            let c = &self.clusters[(id ^ CLUSTER) as usize];
            (c.luma, c.mid)
        } else {
            (self.luma[id as usize], self.at[id as usize].map(|v| v as f32 + 0.5))
        }
    }

    fn probe(&self, out: &mut Tested, points: &[[i32; 3]], id: u32, luma: f32, light: impl Fn(usize) -> usize) {
        let (mut open, mut got, mut clear) = (0, 0.0, 0.0);
        for (n, p) in points.iter().enumerate() {
            let l = self.at[light(n)];
            let w = luma / dist2(p.map(|v| v as f32), l.map(|v| v as f32));
            clear += w;
            if self.walls.clear_between(*p, l) {
                open += 1;
                got += w;
            }
        }
        out.all += clear;
        out.reached += got;
        if open > 0 {
            out.seen.push(Seen { got, clear, id, share: (open * 255u32).div_ceil(points.len() as u32) });
        }
    }

    /// Whether a cluster is too close to a brick to be one entry. The shader
    /// decides by the same rule which of the two to look a light up as.
    fn one_by_one(&self, c: &Cluster, brick: [i32; 3]) -> bool {
        let cb = brick_of(self.at[c.first as usize]);
        (0..3).all(|k| (cb[k] - brick[k]).abs() <= APART)
    }

    /// Add what the neighbours see, which is likely seen from somewhere in here
    /// too, and write the list out.
    fn finish<'a>(&self, own: &Tested, near: impl Iterator<Item = &'a Tested>) -> List {
        let b = self.walls.coord(own.brick);
        let mut heard: HashMap<u32, f32> = HashMap::new();
        for e in near.flat_map(|t| &t.seen) {
            let share = HEARSAY * e.share as f32 / 255.0;
            // The neighbour may have listed this cluster whole where this brick
            // takes it light by light, or the other way about. No light may be
            // on a list twice.
            let c = if e.id & CLUSTER != 0 { e.id ^ CLUSTER } else { self.member[e.id as usize].0 };
            let cluster = &self.clusters[c as usize];
            let mut hear = |id: u32| {
                let s = heard.entry(id).or_insert(0.0);
                *s = s.max(share);
            };
            match (self.one_by_one(cluster, b), e.id & CLUSTER != 0) {
                (true, true) => (cluster.first..cluster.first + cluster.count).for_each(hear),
                (true, false) => hear(e.id),
                (false, _) => hear(c | CLUSTER),
            }
        }
        for e in &own.seen {
            heard.remove(&e.id);
        }
        let mid = b.map(|v| (v * BRICK as i32) as f32 + BRICK as f32 / 2.0);
        let mut seen = own.seen.clone();
        seen.extend(heard.into_iter().map(|(id, share)| {
            let (luma, at) = self.light(id);
            let clear = own.points as f32 * luma / dist2(mid, at).max(16.0);
            Seen { got: clear * share, clear, id, share: (share * 255.0).ceil() as u32 }
        }));
        seen.sort_unstable_by(|a, b| b.got.total_cmp(&a.got).then(a.id.cmp(&b.id)));
        seen.truncate(MAX_LISTED);
        let (got, clear) = seen.iter().fold((0.0, 0.0), |s, e| (s.0 + e.got, s.1 + e.clear));
        let rest = (own.reached - got).max(0.0) / (own.all - clear).max(1e-9);
        let rest = (rest * 255.0).ceil().min(255.0) as u32;
        seen.sort_unstable_by_key(|s| s.id);
        let table = alias_table(&seen.iter().map(|s| s.got).collect::<Vec<_>>());
        let mut out = Vec::with_capacity(1 + seen.len() * 5);
        out.push(seen.len() as u32 | rest << 24);
        for (s, (odds, keep, other)) in seen.iter().zip(table) {
            let (luma, at) = self.light(s.id);
            let at = [0, 1, 2].map(|k| (at[k] - (b[k] * BRICK as i32 - REACH) as f32) * 2.0);
            let at = at.map(|v| (v.round() as u32).min(1023));
            let spread = match s.id & CLUSTER {
                0 => 0,
                // Half a block covers the rounding of the position.
                _ => ((self.clusters[(s.id ^ CLUSTER) as usize].radius + 0.5) / SPREAD).ceil() as u32,
            };
            debug_assert!(spread < 4);
            out.extend([
                s.id | s.share << 24,
                at[0] | at[1] << 10 | at[2] << 20 | spread << 30,
                (luma * s.share as f32 / 255.0).to_bits(),
                odds.to_bits(),
                other | ((keep * 16_777_215.0) as u32) << 8,
            ]);
        }
        out
    }
}

/// The bake's estimate of how much of a light gets `sqrt(d2)` blocks away. The
/// shader's `emitter_open`, with a lower floor: this only ranks.
fn seen_from(reach: u32, d2: f32) -> f32 {
    let k = (0.5 * d2.max(1.0).log2()).floor() as i32 - 2;
    if k < 0 {
        return 1.0;
    }
    ((reach >> (4 * k.min(7)) & 15) as f32 / 15.0).max(0.02)
}

/// Vose's alias method over `worth`, with a tenth of the odds spread evenly so
/// that nothing on a list is ever nearly impossible to draw. Per entry: the odds
/// of drawing it; then for a uniformly chosen slot, how likely it is to stand and
/// which entry replaces it when it does not.
fn alias_table(worth: &[f32]) -> Vec<(f32, f32, u32)> {
    let n = worth.len() as f32;
    let total = worth.iter().sum::<f32>().max(1e-30);
    let odds: Vec<f32> = worth.iter().map(|w| 0.9 * w / total + 0.1 / n).collect();
    let mut left: Vec<f32> = odds.iter().map(|p| p * n).collect();
    let mut out: Vec<(f32, f32, u32)> =
        odds.iter().enumerate().map(|(i, p)| (*p, 1.0, i as u32)).collect();
    let (mut under, mut over): (Vec<usize>, Vec<usize>) =
        (0..left.len()).partition(|&i| left[i] < 1.0);
    while let (Some(&u), Some(&o)) = (under.last(), over.last()) {
        under.pop();
        out[u].1 = left[u];
        out[u].2 = o as u32;
        left[o] -= 1.0 - left[u];
        if left[o] < 1.0 {
            over.pop();
            under.push(o);
        }
    }
    out
}

fn rand(s: &mut u32) -> f32 {
    *s = s.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let w = ((*s >> ((*s >> 28) + 4)) ^ *s).wrapping_mul(277_803_737);
    ((w >> 22) ^ w) as f32 / 4_294_967_296.0
}

/// A cosine-weighted direction about an axis: the normal plus a point on the
/// unit sphere.
fn cosine(n: [f32; 3], rng: &mut u32) -> [f32; 3] {
    let y = 1.0 - 2.0 * rand(rng);
    let r = (1.0 - y * y).max(0.0).sqrt();
    let a = std::f32::consts::TAU * rand(rng);
    [n[0] + r * a.cos(), n[1] + y * 0.999, n[2] + r * a.sin()]
}

/// Which voxels stop light, one bit each, for stored bricks only.
struct Walls {
    /// Per brick: where its bits are, or [`Walls::OPEN`].
    at: Vec<u32>,
    bits: Vec<[u32; 16]>,
    /// Which voxels hold anything at all.
    shell: Vec<[u32; 16]>,
    dims: [i32; 3],
    bd: [i32; 3],
}

impl Walls {
    const OPEN: u32 = u32::MAX;

    fn new(vol: &BrickVolume, occludes: &[bool]) -> Self {
        let mut at = vec![Self::OPEN; vol.index.len()];
        let stored: Vec<usize> = (0..at.len()).filter(|&i| vol.index[i] & EMPTY == 0).collect();
        for (n, &b) in stored.iter().enumerate() {
            at[b] = n as u32;
        }
        let (bits, shell) = stored
            .par_iter()
            .map(|&b| {
                let off = vol.index[b] as usize;
                let shell: [u32; 16] = std::array::from_fn(|w| vol.pool[off + w]);
                let mut bits = [0u32; 16];
                let set = (0..512).filter(|i| shell[i >> 5] >> (i & 31) & 1 != 0);
                for (rank, i) in set.enumerate() {
                    let m = vol.pool[off + 16 + rank / 2] >> (16 * (rank & 1)) & 0xffff;
                    let stops = occludes.get(m as usize).copied().unwrap_or(false);
                    bits[i >> 5] |= u32::from(stops) << (i & 31);
                }
                (bits, shell)
            })
            .unzip();
        Self { at, bits, shell, dims: vol.dims.map(|d| d as i32), bd: vol.brick_dims.map(|d| d as i32) }
    }

    fn brick(&self, c: [i32; 3]) -> Option<u32> {
        (0..3)
            .all(|k| c[k] >= 0 && c[k] < self.bd[k])
            .then(|| ((c[2] * self.bd[1] + c[1]) * self.bd[0] + c[0]) as u32)
    }

    fn coord(&self, brick: u32) -> [i32; 3] {
        let b = brick as i32;
        [b % self.bd[0], b / self.bd[0] % self.bd[1], b / (self.bd[0] * self.bd[1])]
    }

    fn outside(&self, c: [i32; 3]) -> bool {
        (0..3).any(|k| c[k] < 0 || c[k] >= self.dims[k])
    }

    fn stops(&self, c: [i32; 3]) -> bool {
        if self.outside(c) {
            return true;
        }
        let n = self.at[(((c[2] >> 3) * self.bd[1] + (c[1] >> 3)) * self.bd[0] + (c[0] >> 3)) as usize];
        if n == Self::OPEN {
            return false;
        }
        let bit = ((c[2] & 7) * 8 + (c[1] & 7)) * 8 + (c[0] & 7);
        self.bits[n as usize][(bit >> 5) as usize] >> (bit & 31) & 1 != 0
    }

    /// A few voxels of a brick that light can pass through: the ones touching a
    /// surface where there is one, since that is where the shading happens.
    fn open_points(&self, brick: u32) -> Vec<[i32; 3]> {
        let base = self.coord(brick).map(|v| v * BRICK as i32);
        let n = self.at[brick as usize];
        if n == Self::OPEN {
            return [[1, 1, 1], [6, 6, 1], [6, 1, 6], [1, 6, 6]]
                .map(|p: [i32; 3]| [0, 1, 2].map(|k| base[k] + p[k]))
                .into_iter()
                .filter(|p| !self.outside(*p))
                .collect();
        }
        let shell = &self.shell[n as usize];
        let mut found: Vec<[i32; 3]> = Vec::new();
        for z in 0..BRICK {
            for y in 0..BRICK {
                for x in 0..BRICK {
                    let bit = voxel_bit(x, y, z);
                    if shell[bit >> 5] >> (bit & 31) & 1 == 0 {
                        continue;
                    }
                    for (k, s) in [(0, -1), (0, 1), (1, -1), (1, 1), (2, -1), (2, 1)] {
                        let mut p = [base[0] + x as i32, base[1] + y as i32, base[2] + z as i32];
                        p[k] += s;
                        if !self.stops(p) {
                            found.push(p);
                        }
                    }
                }
            }
        }
        if found.len() <= POINTS {
            return found;
        }
        // Spread over the brick rather than bunched at the start of the scan.
        (0..POINTS).map(|i| found[(i * 2 + 1) * found.len() / (POINTS * 2)]).collect()
    }

    /// Whether nothing between two voxel centres stops light. Neither end counts.
    fn clear_between(&self, from: [i32; 3], to: [i32; 3]) -> bool {
        let d = [0, 1, 2].map(|k| (to[k] - from[k]) as f32);
        let delta = d.map(|v| if v == 0.0 { f32::INFINITY } else { 1.0 / v.abs() });
        let mut next = delta.map(|v| v * 0.5);
        let mut c = from;
        let steps = (0..3).map(|k| (to[k] - from[k]).abs()).sum::<i32>();
        for _ in 1..steps {
            let k = first(next);
            next[k] += delta[k];
            c[k] += d[k].signum() as i32;
            if self.stops(c) {
                return false;
            }
        }
        true
    }

    /// Follow a ray to the first voxel that stops it, noting the bricks it passes:
    /// all of them for the first `air` blocks, then only those with something in
    /// them. Returns the open side of the face it ended on.
    fn walk(&self, org: [f32; 3], d: [f32; 3], air: f32, max: f32, out: &mut Vec<u32>) -> Option<([f32; 3], [f32; 3])> {
        let len = d.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9);
        let d = d.map(|v| v / len);
        let delta = d.map(|v| if v.abs() < 1e-9 { f32::INFINITY } else { 1.0 / v.abs() });
        let mut c = org.map(|v| v.floor() as i32);
        let mut next = [0, 1, 2].map(|k| {
            let edge = if d[k] > 0.0 { c[k] as f32 + 1.0 - org[k] } else { org[k] - c[k] as f32 };
            if delta[k].is_finite() { edge * delta[k] } else { f32::INFINITY }
        });
        let mut last = u32::MAX;
        let mut t = 0.0;
        while t < max {
            if let Some(b) = self.brick([c[0] >> 3, c[1] >> 3, c[2] >> 3]) {
                if b != last && (t < air || self.at[b as usize] != Self::OPEN) {
                    out.push(b);
                }
                last = b;
            } else if (0..3).any(|k| (c[k] < 0 && d[k] <= 0.0) || (c[k] >= self.dims[k] && d[k] >= 0.0)) {
                return None;
            }
            let k = first(next);
            t = next[k];
            next[k] += delta[k];
            c[k] += if d[k] > 0.0 { 1 } else { -1 };
            if !self.outside(c) && self.stops(c) {
                if let Some(b) = self.brick([c[0] >> 3, c[1] >> 3, c[2] >> 3]) {
                    out.push(b);
                }
                let mut n = [0.0; 3];
                n[k] = -d[k].signum();
                return Some(([0, 1, 2].map(|j| org[j] + d[j] * t + n[j] * 1e-3), n));
            }
        }
        None
    }
}

/// The axis a march crosses next.
fn first(next: [f32; 3]) -> usize {
    if next[0] < next[1] && next[0] < next[2] {
        0
    } else if next[1] < next[2] {
        1
    } else {
        2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::VoxelGrid;

    const STONE: u16 = 1;
    const LAMP: u16 = 2;

    /// A 64-block box of air with walls and lamps put in.
    fn field(put: impl Fn([u32; 3]) -> u16) -> LightField {
        let mut data = Vec::with_capacity(64 * 64 * 64);
        for y in 0..64 {
            for z in 0..64 {
                data.extend((0..64).map(|x| put([x, y, z])));
            }
        }
        let g = VoxelGrid::dense([-32, 0, -32], [64, 64, 64], data);
        let occludes = [false, true, false];
        let (vol, _) = BrickVolume::build(&g, &occludes, &[mcassets::material::Wet::No; 3], &[false, false, true]);
        let n = vol.emitters.len();
        let reach = vol.emitter_reach(&occludes);
        LightField::new(&vol, vec![1.0; n], &reach, &occludes)
    }

    /// Looking along +x from inside the box.
    fn view() -> View {
        View {
            pos: [-28.0, 32.5, 0.5],
            fwd: [1.0, 0.0, 0.0],
            right: [0.0, 0.0, 1.0],
            up: [0.0, 1.0, 0.0],
            tan_half_fov: 0.7,
            aspect: 1.0,
        }
    }

    fn ids(l: &List) -> Vec<u32> {
        let ids: Vec<u32> = l[1..].chunks(5).map(|e| e[0] & 0xff_ffff).collect();
        assert_eq!(ids.len() as u32, l[0] & 0xff_ffff);
        ids
    }

    /// Lights an entry list stands for, one by one.
    fn lights(f: &LightField, l: &List) -> Vec<u32> {
        ids(l)
            .into_iter()
            .flat_map(|id| match id & CLUSTER {
                0 => id..id + 1,
                _ => {
                    let c = &f.clusters[(id ^ CLUSTER) as usize];
                    c.first..c.first + c.count
                }
            })
            .collect()
    }

    #[test]
    fn a_wall_hides_a_light_and_open_air_does_not() {
        // A wall across the box, one lamp on either side of it.
        let f = field(|p| match p {
            [40, ..] => STONE,
            [30, 32, 32] | [50, 32, 32] => LAMP,
            _ => 0,
        });
        let near = f.at.iter().position(|p| p[0] == 30).unwrap() as u32;
        let lists = f.lists(&view(), |_| false);
        // The brick on the camera's side of the wall, off to one side.
        let brick = f.walls.brick([4, 4, 2]).unwrap();
        let (_, l) = lists.iter().find(|(b, _)| *b == brick).expect("the wall is in view");
        assert_eq!(lights(&f, l), [near]);
    }

    /// The shader looks a light up as itself or as its cluster by how far off it
    /// is, and a light found twice would be counted twice.
    #[test]
    fn every_light_is_listed_once_and_in_order() {
        let f = field(|[x, y, z]| match y {
            0 | 63 => STONE,
            1 if (x * 7 + z * 13) % 11 == 0 => LAMP,
            _ => 0,
        });
        let lists = f.lists(&view(), |_| false);
        assert!(lists.len() > 100, "{}", lists.len());
        for (b, l) in &lists {
            let ids = ids(l);
            assert!(ids.windows(2).all(|w| w[0] < w[1]), "a list has to be searchable");
            let mut all = lights(&f, l);
            let n = all.len();
            all.sort_unstable();
            all.dedup();
            assert_eq!(all.len(), n, "a light is on the list twice");
            for id in ids {
                let c = if id & CLUSTER != 0 { id ^ CLUSTER } else { f.member[id as usize].0 };
                let close = f.one_by_one(&f.clusters[c as usize], f.walls.coord(*b));
                assert_eq!(close, id & CLUSTER == 0);
            }
        }
        // The same view asks for nothing more, and the answer never varies.
        let have: std::collections::HashSet<u32> = lists.iter().map(|(b, _)| *b).collect();
        assert!(f.lists(&view(), |b| have.contains(&b)).is_empty());
        assert_eq!(f.lists(&view(), |_| false), lists);
    }

    /// Drawing by the table has to give the odds the shader divides by.
    #[test]
    fn the_alias_table_draws_at_the_odds_it_states() {
        let worth = [5.0, 0.0, 1.0, 0.25, 30.0, 0.001];
        let table = alias_table(&worth);
        let n = worth.len() as f32;
        let mut drawn = vec![0.0f32; worth.len()];
        for (slot, (_, keep, other)) in table.iter().enumerate() {
            drawn[slot] += keep / n;
            drawn[*other as usize] += (1.0 - keep) / n;
        }
        for ((odds, ..), drawn) in table.iter().zip(&drawn) {
            assert!((odds - drawn).abs() < 1e-5, "{odds} against {drawn}");
            assert!(*odds > 0.01, "nothing on a list may be nearly impossible");
        }
        assert!(alias_table(&[]).is_empty());
    }

    #[test]
    fn a_cluster_spans_no_more_than_its_entry_can_say() {
        // Opposite corners of one brick, as far apart as its lights can be.
        let f = field(|p| if p == [8, 8, 8] || p == [15, 15, 15] { LAMP } else { 0 });
        let [c] = &f.clusters[..] else { panic!("one brick, one cluster") };
        assert_eq!(c.count, 2);
        assert!(((c.radius + 0.5) / SPREAD).ceil() <= 3.0);
        // Uneven brightness pulls the middle to one end and doubles the reach.
        assert!(((7.0 * 3f32.sqrt() + 0.5) / SPREAD).ceil() <= 3.0);
    }
}
