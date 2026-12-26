//! The packed geometry the shader intersects: elements, their faces, and the
//! rotations they are turned by.
//!
//! Three tables rather than one record per material, because model complexity is
//! wildly uneven. Half the set is a single full cube and a third of it is a
//! single quad, but `chiseled_bookshelf` runs to 22 elements -- a fixed stride
//! would size every block for the worst one. Interning does the rest: identical
//! geometry is written once however many blockstates arrive at it, which is what
//! keeps the thousands of stair, wall and fence states from multiplying out.
//!
//! Everything is addressed by index and appended to the one buffer the shader
//! already binds, so this adds no bind group entry and no upload path.

use crate::atlas::Atlas;
use crate::model::{FaceTex, ResolvedElement, Rot};
use std::collections::HashMap;

pub const ELEM_WORDS: usize = 5;
pub const FACE_WORDS: usize = 2;
pub const ROT_WORDS: usize = 12;
/// Faces are stored six to an element, indexed by direction, so a hit turns
/// into a texture read with one add.
pub const FACES_PER_ELEM: usize = 6;

/// Element coordinates in 1/256 of a model unit, biased so [`POS_MIN`] is zero.
///
/// Sixteenths are not enough: the set uses 162 distinct coordinates and a good
/// many of them (0.33333, 2.96447, 15.2, 1.02) sit on no sixteenth grid at all.
/// A 1/256 step is exact to within 1/4096 of a block, and the bias leaves room
/// for the elements vanilla lets hang outside their own cell, a banner and a
/// dragon's head the farthest.
const POS_STEP: f32 = 256.0;
const POS_MIN: f32 = -64.0;
/// Sprite rects in half-sixteenths, which the whole vanilla set lands on.
const UV_STEP: f32 = 2.0;

fn quant_pos(v: f32) -> u32 {
    (((v - POS_MIN) * POS_STEP).round()).clamp(0.0, u16::MAX as f32) as u32
}

fn quant_uv(v: f32) -> u32 {
    (v.clamp(0.0, 16.0) * UV_STEP).round() as u32
}

fn pair(a: u32, b: u32) -> u32 {
    a | (b << 16)
}

/// One direction of one element. All zero means the model declares nothing
/// here, which is a direction a ray passes straight through.
fn pack_face(f: Option<&FaceTex>, atlas: &Atlas) -> [u32; FACE_WORDS] {
    let Some(f) = f else { return [0; FACE_WORDS] };
    let slot = |n: &str| atlas.slot(n).unwrap_or(0) as u32;
    // Nothing that glows wears an overlay, so a glow can ride in its place.
    let (over, over_tinted, glows) = match &f.overlay {
        Some((n, t)) => (slot(n), *t, false),
        None => match atlas.slot(&crate::glow::name_of(&f.sprite)) {
            Some(g) => (g as u32, false, true),
            None => (0, false, false),
        },
    };
    [
        pair(slot(&f.sprite), over),
        quant_uv(f.uv[0])
            | (quant_uv(f.uv[1]) << 6)
            | (quant_uv(f.uv[2]) << 12)
            | (quant_uv(f.uv[3]) << 18)
            | ((f.uv_rot as u32 & 3) << 24)
            | ((f.tinted as u32) << 26)
            | ((over_tinted as u32) << 27)
            | ((glows as u32) << 28),
    ]
}

fn pack_rot(r: &Rot) -> [u32; ROT_WORDS] {
    let mut w = [0u32; ROT_WORDS];
    for row in 0..3 {
        for col in 0..3 {
            w[row * 3 + col] = r.a[row][col].to_bits();
        }
    }
    // Block units, so the shader's block-local ray needs no conversion.
    for i in 0..3 {
        w[9 + i] = (r.origin[i] / 16.0).to_bits();
    }
    w
}

/// Where one material's geometry lives.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct GeomRef {
    pub elem_base: u32,
    pub elem_count: u32,
    /// The first element's block of six faces. The full-cube fast path indexes
    /// it directly by direction, which is what keeps a plain cube at the same
    /// number of dependent loads it cost before there were elements at all.
    pub face_base: u32,
}

#[derive(Default)]
pub struct GeomTable {
    pub elements: Vec<u32>,
    pub faces: Vec<u32>,
    pub rotations: Vec<u32>,
    face_ids: HashMap<[u32; FACE_WORDS * FACES_PER_ELEM], u32>,
    rot_ids: HashMap<[u32; ROT_WORDS], u32>,
    runs: HashMap<Vec<u32>, u32>,
}

impl GeomTable {
    pub fn add(&mut self, els: &[ResolvedElement], atlas: &Atlas) -> GeomRef {
        if els.is_empty() {
            return GeomRef::default();
        }

        let mut run: Vec<u32> = Vec::with_capacity(els.len() * ELEM_WORDS);
        let mut first_face = 0;
        for (i, e) in els.iter().enumerate() {
            let face_base = self.intern_faces(e, atlas);
            if i == 0 {
                first_face = face_base;
            }
            let mask = (0..6).fold(0u32, |m, d| m | ((e.faces[d].is_some() as u32) << d));
            let flat = e.flat_axis().unwrap_or(3) as u32;
            let rot = e.rot.map_or(0, |r| self.intern_rot(&r) + 1);
            run.extend_from_slice(&[
                pair(quant_pos(e.from[0]), quant_pos(e.from[1])),
                pair(quant_pos(e.from[2]), quant_pos(e.to[0])),
                pair(quant_pos(e.to[1]), quant_pos(e.to[2])),
                face_base,
                mask | (flat << 6) | (rot << 8),
            ]);
        }

        let next = (self.elements.len() / ELEM_WORDS) as u32;
        let elem_base = *self.runs.entry(run.clone()).or_insert_with(|| {
            self.elements.extend_from_slice(&run);
            next
        });
        GeomRef { elem_base, elem_count: els.len() as u32, face_base: first_face }
    }

    fn intern_faces(&mut self, e: &ResolvedElement, atlas: &Atlas) -> u32 {
        let mut block = [0u32; FACE_WORDS * FACES_PER_ELEM];
        for d in 0..FACES_PER_ELEM {
            let w = pack_face(e.faces[d].as_ref(), atlas);
            block[d * FACE_WORDS..(d + 1) * FACE_WORDS].copy_from_slice(&w);
        }
        let next = (self.faces.len() / FACE_WORDS) as u32;
        *self.face_ids.entry(block).or_insert_with(|| {
            self.faces.extend_from_slice(&block);
            next
        })
    }

    fn intern_rot(&mut self, r: &Rot) -> u32 {
        let w = pack_rot(r);
        let next = (self.rotations.len() / ROT_WORDS) as u32;
        *self.rot_ids.entry(w).or_insert_with(|| {
            self.rotations.extend_from_slice(&w);
            next
        })
    }

    /// Atlas slot one face of an element block wears, for the map and the
    /// emitter colours, which want a colour without tracing anything.
    pub fn face_slot(&self, face_base: u32, dir: usize) -> u16 {
        let w = (face_base as usize + dir) * FACE_WORDS;
        self.faces.get(w).map_or(0, |v| (*v & 0xffff) as u16)
    }

    /// The CPU mirror of what the shader unpacks. Tests read the table through
    /// this rather than through the resolver, so a packing mistake shows up as a
    /// failing test instead of as a wrong image.
    pub fn element(&self, i: u32) -> ElementView {
        let w = i as usize * ELEM_WORDS;
        let q = |word: usize, hi: bool| {
            let v = self.elements[w + word];
            (if hi { v >> 16 } else { v & 0xffff }) as f32 / POS_STEP + POS_MIN
        };
        let last = self.elements[w + 4];
        let flat = (last >> 6) & 3;
        ElementView {
            from: [q(0, false), q(0, true), q(1, false)],
            to: [q(1, true), q(2, false), q(2, true)],
            face_base: self.elements[w + 3],
            face_mask: (last & 0x3f) as u8,
            flat_axis: (flat < 3).then_some(flat as usize),
            rot: ((last >> 8) != 0).then(|| (last >> 8) - 1),
        }
    }

    pub fn elements_of(&self, g: &GeomRef) -> impl Iterator<Item = ElementView> + '_ {
        let base = g.elem_base;
        (0..g.elem_count).map(move |i| self.element(base + i))
    }

    /// `None` where the model declares no face, which is a direction the shader
    /// draws nothing on and lets a ray straight through.
    pub fn face(&self, face_base: u32, dir: usize) -> Option<FaceView> {
        let w = (face_base as usize + dir) * FACE_WORDS;
        let (a, b) = (*self.faces.get(w)?, *self.faces.get(w + 1)?);
        if a == 0 && b == 0 {
            return None;
        }
        let uv = |shift: u32| ((b >> shift) & 0x3f) as f32 / UV_STEP;
        let second = (a >> 16) as u16;
        let glows = (b >> 28) & 1 != 0;
        Some(FaceView {
            base: (a & 0xffff) as u16,
            overlay: if glows { 0 } else { second },
            glow: glows.then_some(second),
            uv: [uv(0), uv(6), uv(12), uv(18)],
            uv_rot: ((b >> 24) & 3) as u8,
            tinted: (b >> 26) & 1 != 0,
            overlay_tinted: (b >> 27) & 1 != 0,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ElementView {
    /// Sixteenths, as the model wrote them.
    pub from: [f32; 3],
    pub to: [f32; 3],
    pub face_base: u32,
    pub face_mask: u8,
    pub flat_axis: Option<usize>,
    pub rot: Option<u32>,
}

impl ElementView {
    pub fn declares(&self, dir: usize) -> bool {
        self.face_mask & (1 << dir) != 0
    }

    pub fn face_count(&self) -> u32 {
        self.face_mask.count_ones()
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceView {
    pub base: u16,
    pub overlay: u16,
    /// The sprite of the light this face gives off, if only part of it glows.
    pub glow: Option<u16>,
    /// Sixteenths, in the model's own order -- which runs backwards as often as
    /// forwards.
    pub uv: [f32; 4],
    pub uv_rot: u8,
    pub tinted: bool,
    pub overlay_tinted: bool,

}

impl GeomTable {
    pub fn counts(&self) -> (usize, usize, usize) {
        (
            self.elements.len() / ELEM_WORDS,
            self.faces.len() / FACE_WORDS,
            self.rotations.len() / ROT_WORDS,
        )
    }

    pub fn words(&self) -> usize {
        self.elements.len() + self.faces.len() + self.rotations.len()
    }

    /// The element section with every reference turned into an absolute word
    /// offset into the finished buffer.
    ///
    /// Indices would be one multiply cheaper to store and one dependent load
    /// more expensive to follow, because the shader would have to fetch where
    /// each section begins before it could fetch anything in it. The tables are
    /// interned by index and only ever resolved here, at the end.
    pub fn elements_at(&self, faces_at: u32, rots_at: u32) -> Vec<u32> {
        let mut w = self.elements.clone();
        for e in w.chunks_mut(ELEM_WORDS) {
            e[3] = faces_at + e[3] * FACE_WORDS as u32;
            let rot = e[4] >> 8;
            e[4] = (e[4] & 0xff) | (match rot {
                0 => 0,
                slot => rots_at + (slot - 1) * ROT_WORDS as u32,
            } << 8);
        }
        w
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn round_trip(v: f32) -> f32 {
        // The shader's own unpacking: model units to block units in one step.
        quant_pos(v) as f32 / 4096.0 - 4.0
    }

    /// Element coordinates have to survive the trip, including the ones off any
    /// sixteenth grid and the ones outside the block.
    #[test]
    fn positions_quantise_finely_enough_to_be_invisible() {
        for v in [-8.0, -0.41, 0.0, 0.33333, 1.02, 2.96447, 8.0, 15.2, 16.0, 22.78, 24.0, -29.3, 45.3] {
            let got = round_trip(v) * 16.0;
            assert!((got - v).abs() < 1.0 / 256.0, "{v} -> {got}");
        }
    }

    /// Half a sixteenth is the finest step any vanilla rect uses, and rects run
    /// backwards as often as forwards -- a rail's `down` is `[0, 16, 16, 0]`.
    #[test]
    fn uv_rects_keep_their_order_and_their_halves() {
        assert_eq!(quant_uv(0.0), 0);
        assert_eq!(quant_uv(2.5), 5);
        assert_eq!(quant_uv(16.0), 32);
        let f = FaceTex {
            sprite: "x".into(),
            tinted: true,
            uv_rot: 2,
            force_translucent: false,
            uv: [0.0, 16.0, 16.0, 0.0],
            overlay: None,
        };
        let w = pack_face(Some(&f), &Atlas::default())[1];
        assert_eq!(w & 0x3f, 0);
        assert_eq!((w >> 6) & 0x3f, 32);
        assert_eq!((w >> 12) & 0x3f, 32);
        assert_eq!((w >> 18) & 0x3f, 0);
        assert_eq!((w >> 24) & 3, 2);
        assert_eq!((w >> 26) & 1, 1, "tint flag");
        assert_eq!((w >> 27) & 1, 0, "no overlay");
    }

    /// A direction the model does not declare must pack to nothing, because
    /// nothing is exactly what the shader draws there.
    #[test]
    fn an_undeclared_face_packs_to_zero() {
        assert_eq!(pack_face(None, &Atlas::default()), [0, 0]);
    }

    /// Identical geometry arriving twice is written once. Stairs and walls reach
    /// the same handful of shapes from thousands of blockstates.
    #[test]
    fn identical_geometry_is_stored_once() {
        let atlas = Atlas::default();
        let mut t = GeomTable::default();
        let els = vec![crate::model::full_cube("stone", false, false)];
        let a = t.add(&els, &atlas);
        let b = t.add(&els, &atlas);
        assert_eq!(a, b);
        assert_eq!(t.counts().0, 1, "one element");
        assert_eq!(t.counts().1, 6, "six faces, one per direction");

        let mut other = els.clone();
        other[0].to[1] = 8.0;
        let c = t.add(&other, &atlas);
        assert_ne!(a.elem_base, c.elem_base);
        assert_eq!(c.face_base, a.face_base, "same faces, different box");
    }

    /// An empty model has no geometry and must not point at somebody else's.
    #[test]
    fn a_model_with_no_elements_points_nowhere() {
        let mut t = GeomTable::default();
        let r = t.add(&[], &Atlas::default());
        assert_eq!(r.elem_count, 0);
        assert_eq!(t.words(), 0);
    }
}
