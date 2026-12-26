//! The compiled material table: one flat record per distinct rendered block
//! state, and nothing downstream ever sees a JSON again.
//!
//! Which blocks are tinted is read out of the models (`tintindex`), not tabled.
//! That is what settles questions like azalea leaves, whose art is already
//! coloured and which carries no tint index, against every other leaf, which
//! does. *Which* tint applies is a name rule, because that lives in Java code
//! rather than in any asset.

use crate::{atlas::Atlas, geom::GeomRef, model::ResolvedModel};

pub const TINT_NONE: u32 = 0;
pub const TINT_GRASS: u32 = 1;
pub const TINT_FOLIAGE: u32 = 2;
pub const TINT_WATER: u32 = 3;
pub const TINT_DRY_FOLIAGE: u32 = 4;
/// A fixed colour carried in the record, for the leaves Java hardcodes.
pub const TINT_CONST: u32 = 5;

pub const ALPHA_SOLID: u32 = 0;
pub const ALPHA_CUTOUT: u32 = 1;
pub const ALPHA_TRANSLUCENT: u32 = 2;

pub const FLAG_WATER: u32 = 1 << 0;
pub const FLAG_EMISSIVE: u32 = 1 << 1;
/// The sprite does not cover its whole face, so the traversal has to sample its
/// alpha and keep marching where it is clear.
pub const FLAG_CUTOUT: u32 = 1 << 2;
/// Thin organic matter -- a leaf, a blade, a vine. Light passes through it:
/// shadow rays filter by its colour instead of stopping, and a sun behind it
/// lights its front through the transmission lobe.
pub const FLAG_THIN: u32 = 1 << 3;
/// One element, filling the cell, with all six faces declared. The shader's
/// whole fast path hangs off this bit, and so does the bake's burial rule.
pub const FLAG_FULL_CUBE: u32 = 1 << 4;
/// Every element is a zero-thickness quad: a plant, a rail, a vine, a lily pad.
pub const FLAG_QUADS_ONLY: u32 = 1 << 5;

/// Water fills whatever the model leaves of the cell. The traversal shows a ray
/// from the air the water's surface first, and the model only from inside it.
pub const FLAG_WATERLOGGED: u32 = 1 << 6;
/// Part of a model that reaches into other cells, each of which draws its own
/// part and no more.
pub const FLAG_SPILLS: u32 = 1 << 7;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Liquid {
    Water,
    Lava,
}

/// How a material fills its cell, as the fluid in it and beside it sees it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Body {
    pub liquid: Option<Liquid>,
    /// Eighths of a full block of it. A source is 8 of them, and so is a fall.
    pub amount: u8,
    /// The fluid is all there is, rather than what a fence or a kelp stem stands
    /// in.
    pub pure: bool,
    /// A wall to a fluid, as opposed to air or a plant that it runs out over.
    pub solid: bool,
}

impl Body {
    pub const AIR: Self = Self { liquid: None, amount: 0, pure: false, solid: false };
    pub const ROCK: Self = Self { solid: true, ..Self::AIR };
    pub const WATER: Self = Self { liquid: Some(Liquid::Water), amount: 8, pure: true, solid: false };
    /// Something standing in water.
    pub const SOAKED: Self = Self { pure: false, ..Self::WATER };

    pub fn has_water(&self) -> bool {
        self.liquid == Some(Liquid::Water)
    }
}

/// 6 u32 per material. Laid out by hand rather than through `encase` because it
/// is a packed record, not a struct of named scalars, and the WGSL side unpacks
/// it with the same shifts.
pub const WORDS: usize = 6;

/// Quarter turns a block picks between when its blockstate ships a weighted
/// variant list. Four, always: 45 of the 46 rotation-only lists in 26.2 are
/// exactly `y` in 0/90/180/270.
pub const RAND_TURNS: u8 = 4;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub struct MaterialRecord {
    pub tint_source: u32,
    pub const_tint: u32,
    pub alpha: u32,
    pub flags: u32,
    /// 0, or [`RAND_TURNS`] where vanilla picks a rotation per position.
    pub rand_turns: u8,
    pub geom: GeomRef,
    pub roughness: u8,
    pub metalness: u8,
    pub f0: u8,
    pub emission: u8,
    /// The material of the water around a [`FLAG_WATERLOGGED`] one, else 0.
    pub water: u16,
    /// Eighths of a block of fluid, for the fluids, else 0.
    pub amount: u8,
}

impl Default for MaterialRecord {
    fn default() -> Self {
        Self {
            tint_source: TINT_NONE,
            const_tint: 0xffffff,
            alpha: ALPHA_SOLID,
            flags: 0,
            rand_turns: 0,
            geom: GeomRef::default(),
            roughness: 220,
            metalness: 0,
            f0: 10,
            emission: 0,
            water: 0,
            amount: 0,
        }
    }
}

impl MaterialRecord {
    /// Nothing to draw at all: air, and the blocks whose models carry neither
    /// geometry nor a particle sprite to stand in for one.
    pub fn is_empty(&self) -> bool {
        self.geom.elem_count == 0
    }

    /// Whether a ray that enters this voxel is guaranteed not to leave it.
    ///
    /// This is what decides which voxels the bake may drop as buried, and it is
    /// strictly narrower than "a block is here". Only a single element filling
    /// the cell with all six faces declared qualifies -- and only if its sprite
    /// has no holes to march through.
    ///
    /// Cactus is the case that shows why the faces have to be counted: its outer
    /// cube declares up and down only, so a ray goes past it through the 1/16
    /// gap at its waist and whatever is beyond has to still be there.
    ///
    /// Cut-out art is excluded because its empty texels are empty at any cut-off.
    /// Water is excluded because refracted and shadow rays march through it with
    /// `skip_water`, so the floor beneath must survive the bake. Translucent art
    /// is excluded because rays filter through it and continue -- a floor sealed
    /// under a glass roof must still be there when they arrive.
    pub fn occludes(&self) -> bool {
        (self.flags & FLAG_FULL_CUBE) != 0
            && self.alpha == ALPHA_SOLID
            && (self.flags & FLAG_WATER) == 0
    }

    pub fn body(&self) -> Body {
        if self.flags & FLAG_WATERLOGGED != 0 {
            return Body::SOAKED;
        }
        let liquid = match self.amount {
            0 => None,
            _ if self.flags & FLAG_WATER != 0 => Some(Liquid::Water),
            _ => Some(Liquid::Lava),
        };
        Body {
            liquid,
            amount: self.amount,
            pure: liquid.is_some(),
            solid: liquid.is_none() && !self.is_empty() && self.flags & FLAG_QUADS_ONLY == 0,
        }
    }

    /// The same block standing in water, whose own material is `water`.
    pub fn waterlogged(&self, water: u16) -> Self {
        Self { flags: self.flags | FLAG_WATERLOGGED, water, ..self.clone() }
    }

    /// The constant tint in linear light, white for a material without one. The
    /// packed record keeps the sRGB bytes and the shader decodes them itself.
    pub fn linear_const_tint(&self) -> [f32; 3] {
        [16, 8, 0].map(|s| crate::srgb_to_linear((self.const_tint >> s) as u8))
    }

    /// `elems_at` and `faces_at` are where those sections begin in the finished
    /// buffer, so the record carries absolute word offsets and the shader needs
    /// no lookup to follow them.
    pub fn to_words(&self, elems_at: u32, faces_at: u32) -> [u32; WORDS] {
        [
            self.flags
                | (self.alpha << 8)
                | (self.tint_source << 10)
                | ((self.rand_turns as u32) << 13)
                | (self.geom.elem_count << 16),
            self.roughness as u32
                | ((self.metalness as u32) << 8)
                | ((self.f0 as u32) << 16)
                | ((self.emission as u32) << 24),
            self.const_tint,
            elems_at + self.geom.elem_base * crate::geom::ELEM_WORDS as u32,
            faces_at + self.geom.face_base * crate::geom::FACE_WORDS as u32,
            self.water as u32,
        ]
    }
}

// ---------------------------------------------------------------------------
// Name rules
// ---------------------------------------------------------------------------

/// Leaves Java tints with a fixed colour instead of the biome colormap. Their
/// models still carry a tint index, so without this a spruce forest takes on the
/// surrounding biome's grass colour instead of its own dark evergreen.
const CONST_TINTS: &[(&str, u32)] = &[
    ("spruce_leaves", 0x619961),
    ("birch_leaves", 0x80a755),
    ("lily_pad", 0x71c35c),
];

fn tint_source(block: &str) -> (u32, u32) {
    for (n, c) in CONST_TINTS {
        if block == *n {
            return (TINT_CONST, *c);
        }
    }
    let has = |s: &str| block.contains(s);
    let src = if has("water") {
        TINT_WATER
    } else if has("leaf_litter") || has("dry_grass") || has("dry_foliage") {
        TINT_DRY_FOLIAGE
    } else if has("leaves") || has("vine") || has("bush") {
        TINT_FOLIAGE
    } else if has("grass") || has("fern") || has("sugar_cane") {
        TINT_GRASS
    } else {
        // Tinted in the model but not registered in Java's block colours, which
        // there means a white multiplier. Matching that is better than guessing.
        TINT_NONE
    };
    (src, 0xffffff)
}

/// The resolved blockstate variant key, e.g. `"facing=north,lit=true"`.
/// Blockstate properties reach material rules only through this string.
struct StateKey<'a>(&'a str);

impl StateKey<'_> {
    fn get(&self, key: &str) -> Option<&str> {
        self.0
            .split(',')
            .filter_map(|kv| kv.split_once('='))
            .find(|(k, _)| *k == key)
            .map(|(_, v)| v)
    }

    fn is(&self, key: &str, value: &str) -> bool {
        self.get(key) == Some(value)
    }
}

/// Emitters the substring table cannot express: gated on blockstate, or exact
/// names a substring would overmatch -- `fire` also names the fire corals, and
/// none of those is a light.
fn gated_emission(block: &str, state: &StateKey) -> Option<u8> {
    let lit = state.is("lit", "true");
    match block {
        "furnace" | "smoker" | "blast_furnace" => lit.then_some(140),
        "redstone_torch" | "redstone_wall_torch" => lit.then_some(140),
        "redstone_lamp" => lit.then_some(180),
        "campfire" | "soul_campfire" => lit.then_some(220),
        b if b.contains("copper_bulb") => lit.then_some(180),
        b if b.contains("candle") => lit.then_some(180),
        "respawn_anchor" => state
            .get("charges")
            .and_then(|c| c.parse::<u8>().ok())
            .filter(|&c| c > 0)
            .map(|c| 55 * c.min(4)),
        "cave_vines" | "cave_vines_plant" => state.is("berries", "true").then_some(160),
        // A flower, not a torch; the substring row below would light it.
        b if b.contains("torchflower") => Some(0),
        "fire" | "soul_fire" => Some(220),
        "nether_portal" => Some(200),
        "end_rod" => Some(235),
        "glow_lichen" => Some(60),
        "amethyst_cluster" => Some(90),
        "large_amethyst_bud" | "ice_crystal" => Some(60),
        "medium_amethyst_bud" => Some(40),
        "small_amethyst_bud" => Some(25),
        "sculk_sensor" | "calibrated_sculk_sensor" => Some(30),
        "sculk_catalyst" => Some(60),
        "sculk_shrieker" => Some(25),
        "enchanting_table" => Some(60),
        "ender_chest" => Some(50),
        "dragon_egg" => Some(40),
        "brewing_stand" => Some(35),
        // Vanilla pickles only glow underwater, which is where they generate, so
        // a dim always-on is right for all but the rare one placed on land.
        "sea_pickle" => Some(90),
        _ => None,
    }
}

/// Roughness / F0 / metalness / emission by name.
///
/// Deliberately hand-written. Synthesising PBR from the albedo is the tempting
/// shortcut and it is wrong here: luminance-as-height turns coal specks into
/// pits, roughness-from-brightness inverts white wool against coal, and a large
/// part of vanilla's art is intentionally greyscale because it is tint-driven,
/// so the generator would be reading the wrong image entirely.
fn pbr(block: &str, state: &StateKey) -> (u8, u8, u8, u8) {
    if let Some(em) = gated_emission(block, state) {
        return (200, 0, 8, em);
    }
    // (roughness, metalness, f0, emission). First match wins, so a specific
    // name must sit above every substring that also matches it.
    let rules: &[(&[&str], (u8, u8, u8, u8))] = &[
        (&["water"], (10, 0, 5, 0)),
        (&["ice", "packed_ice", "blue_ice", "icicle"], (30, 0, 18, 0)),
        (&["glass"], (12, 0, 20, 0)),
        (&["crying_obsidian"], (70, 0, 25, 90)),
        (&["obsidian"], (60, 0, 25, 0)),
        (&["polished_", "_tiles", "quartz", "prismarine"], (110, 0, 14, 0)),
        (&["iron_block", "gold_block", "copper_block", "netherite", "anvil"], (90, 235, 200, 0)),
        (&["_ore", "raw_"], (200, 40, 20, 0)),
        (&["diamond_block", "emerald_block", "amethyst"], (70, 0, 30, 0)),
        (&["leaves", "grass", "fern", "vine", "moss", "flower", "petals"], (245, 0, 6, 0)),
        (&["snow", "powder_snow"], (235, 0, 8, 0)),
        (&["sand", "gravel", "dirt", "clay", "mud", "podzol"], (250, 0, 5, 0)),
        (&["_log", "_wood", "planks", "_stem"], (215, 0, 8, 0)),
        (&["wool", "carpet"], (250, 0, 4, 0)),
        (&["lava", "magma"], (180, 0, 6, 200)),
        (&["glowstone", "sea_lantern", "shroomlight", "froglight"], (200, 0, 8, 255)),
        (&["torch", "lantern"], (200, 0, 8, 220)),
        (&["beacon", "conduit"], (150, 0, 12, 180)),
        (&["deepslate", "tuff", "basalt", "blackstone"], (215, 0, 9, 0)),
        (&["stone", "andesite", "diorite", "granite", "cobble", "bedrock"], (225, 0, 9, 0)),
        (&["terracotta", "concrete", "brick"], (215, 0, 8, 0)),
    ];
    for (keys, v) in rules {
        if keys.iter().any(|k| block.contains(k)) {
            return *v;
        }
    }
    (220, 0, 10, 0)
}

fn flags_for(block: &str, m: &MaterialRecord) -> u32 {
    // The geometry bits are already decided; this only adds the material ones.
    let mut f = m.flags;
    if block.contains("water") || block.contains("bubble_column") {
        f |= FLAG_WATER;
    }
    if m.emission > 0 {
        f |= FLAG_EMISSIVE;
    }
    // Every shape whose sprite has holes needs the alpha test, boxes included:
    // leaf litter, vines, panes, bars, ladders and crops are all analytic boxes
    // wearing a cut-out sprite, and untested their transparent texels shade as
    // opaque black instead of showing what is behind them.
    //
    // The silhouette argument for exempting boxes does not survive contact with
    // `alpha`, which is measured from the texels: an oak stair is ALPHA_SOLID and
    // never reaches here, so the exemption only ever fired on the blocks that
    // needed the test most.
    //
    // Cut-out only: translucent art takes the filter path in the shader, where
    // fractional alpha is a tint rather than a threshold to binarise against.
    if m.alpha == ALPHA_CUTOUT {
        f |= FLAG_CUTOUT;
    }
    // A block made of nothing but zero-thickness quads is thin by construction;
    // cutout cubes named for canopy are the leaves themselves. Excluded is
    // anything emissive -- a light source is not a leaf, and its shadow is
    // filled by its own glow.
    if m.emission == 0
        && ((m.flags & FLAG_QUADS_ONLY) != 0
            || (m.alpha == ALPHA_CUTOUT
                && (block.contains("leaves") || block.contains("vine"))))
    {
        f |= FLAG_THIN;
    }
    f
}

/// Turn a resolved model into a record, resolving sprite names against `atlas`.
///
/// `state` is the resolved variant key ("facing=north,lit=true"); it exists so
/// emission can depend on `lit` and friends. Lit and unlit variants then
/// compile to different records, and the by-value interning downstream keeps
/// them distinct automatically.
pub fn compile(block: &str, state: &str, r: &ResolvedModel, atlas: &Atlas) -> MaterialRecord {
    let mut m = MaterialRecord::default();
    if r.is_full_cube() {
        m.flags |= FLAG_FULL_CUBE;
    }
    if r.is_quads_only() {
        m.flags |= FLAG_QUADS_ONLY;
    }

    let mut worst = ALPHA_SOLID;
    let mut tinted = false;
    for f in r.elements.iter().flat_map(|e| e.faces.iter().flatten()) {
        tinted |= f.tinted || f.overlay.as_ref().is_some_and(|(_, t)| *t);
        // `glass.png` has no partially transparent texel anywhere, so texel
        // content alone classifies it as a cutout and it renders opaque. The
        // model says otherwise, and the model wins.
        worst = worst.max(if f.force_translucent {
            ALPHA_TRANSLUCENT
        } else {
            match atlas.slot(&f.sprite).map(|s| atlas.meta[s as usize].alpha) {
                Some(crate::sprite::Alpha::Cutout) => ALPHA_CUTOUT,
                Some(crate::sprite::Alpha::Translucent) => ALPHA_TRANSLUCENT,
                _ => ALPHA_SOLID,
            }
        });
    }
    m.alpha = worst;

    let (src, konst) = tint_source(block);
    if tinted {
        m.tint_source = src;
        m.const_tint = konst;
    }

    let (rough, metal, f0, em) = pbr(block, &StateKey(state));
    m.roughness = rough;
    m.metalness = metal;
    m.f0 = f0;
    m.emission = em;
    m.flags = flags_for(block, &m);
    if crate::is_fluid(block) {
        m.amount = 8;
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cube(alpha: u32) -> MaterialRecord {
        MaterialRecord { flags: FLAG_FULL_CUBE, alpha, ..Default::default() }
    }

    #[test]
    fn no_translucent_block_buries_its_neighbours() {
        let mut glass = cube(ALPHA_TRANSLUCENT);
        assert!(!glass.occludes(), "rays filter through glass and must find what is behind it");
        glass.flags |= FLAG_WATER;
        assert!(!glass.occludes(), "a refracted ray must find the floor");
        assert!(cube(ALPHA_SOLID).occludes(), "an opaque cube still buries");

        // A cactus is a cube of elements but not a full cube of faces: the gap
        // at its waist is a way past, so nothing behind it may be dropped.
        let cactus = MaterialRecord { flags: 0, ..Default::default() };
        assert!(!cactus.occludes());
    }

    #[test]
    fn packed_words_keep_every_field_separable() {
        let m = MaterialRecord {
            tint_source: TINT_FOLIAGE,
            alpha: ALPHA_CUTOUT,
            flags: FLAG_CUTOUT | FLAG_QUADS_ONLY,
            rand_turns: RAND_TURNS,
            geom: GeomRef { elem_base: 900_001, elem_count: 22, face_base: 700_002 },
            roughness: 11,
            metalness: 22,
            f0: 33,
            emission: 44,
            ..Default::default()
        };
        // Section starts as they would be in a finished buffer, so the two
        // offsets in the record come out absolute.
        let w = m.to_words(1_000, 2_000);
        assert_eq!(w[0] & 0xff, FLAG_CUTOUT | FLAG_QUADS_ONLY);
        assert_eq!((w[0] >> 8) & 3, ALPHA_CUTOUT);
        assert_eq!((w[0] >> 10) & 7, TINT_FOLIAGE);
        assert_eq!((w[0] >> 13) & 7, RAND_TURNS as u32);
        // 22 elements is the worst model in 26.2, and the count has to survive.
        assert_eq!(w[0] >> 16, 22);
        assert_eq!(w[1] & 0xff, 11);
        assert_eq!((w[1] >> 24) & 0xff, 44);
        assert_eq!(w[3], 1_000 + 900_001 * crate::geom::ELEM_WORDS as u32);
        assert_eq!(w[4], 2_000 + 700_002 * crate::geom::FACE_WORDS as u32);
    }

    #[test]
    fn hardcoded_leaf_tints_beat_the_biome_colormap() {
        assert_eq!(tint_source("spruce_leaves"), (TINT_CONST, 0x619961));
        assert_eq!(tint_source("birch_leaves"), (TINT_CONST, 0x80a755));
        // Every other leaf follows the foliage map.
        assert_eq!(tint_source("oak_leaves").0, TINT_FOLIAGE);
        assert_eq!(tint_source("jungle_leaves").0, TINT_FOLIAGE);
        assert_eq!(tint_source("grass_block").0, TINT_GRASS);
        assert_eq!(tint_source("short_grass").0, TINT_GRASS);
        assert_eq!(tint_source("water").0, TINT_WATER);
        assert_eq!(tint_source("leaf_litter").0, TINT_DRY_FOLIAGE);
    }

    #[test]
    fn sprites_with_holes_are_alpha_tested_whatever_their_shape() {
        assert_ne!(flags_for("oak_leaves", &cube(ALPHA_CUTOUT)) & FLAG_CUTOUT, 0);
        assert_eq!(flags_for("stone", &cube(ALPHA_SOLID)) & FLAG_CUTOUT, 0);

        // The thin-plate and thin-panel families: without the test their
        // transparent texels are opaque black patches lying on the ground.
        let plate = MaterialRecord { alpha: ALPHA_CUTOUT, ..Default::default() };
        assert_ne!(flags_for("leaf_litter", &plate) & FLAG_CUTOUT, 0);
        assert_ne!(flags_for("iron_bars", &plate) & FLAG_CUTOUT, 0);

        // Solid art is untouched: `alpha` is measured from the texels, so an oak
        // stair never carries a cut-out to begin with.
        let stair = MaterialRecord { alpha: ALPHA_SOLID, ..Default::default() };
        assert_eq!(flags_for("oak_stairs", &stair) & FLAG_CUTOUT, 0);
    }

    #[test]
    fn emissive_blocks_are_flagged_from_their_pbr_rule() {
        let none = StateKey("");
        let m = MaterialRecord { emission: pbr("glowstone", &none).3, ..Default::default() };
        assert!(m.emission > 0);
        assert_ne!(flags_for("glowstone", &m) & FLAG_EMISSIVE, 0);
        assert_ne!(flags_for("water", &MaterialRecord::default()) & FLAG_WATER, 0);
    }

    #[test]
    fn translucent_art_is_filtered_not_binarised() {
        assert_eq!(
            flags_for("glass", &cube(ALPHA_TRANSLUCENT)) & FLAG_CUTOUT,
            0,
            "a 0.5 threshold on fractional alpha is what made stained glass a lattice"
        );
    }

    #[test]
    fn thin_covers_anything_made_of_quads_and_the_canopy_cubes() {
        let quads = MaterialRecord {
            flags: FLAG_QUADS_ONLY,
            alpha: ALPHA_CUTOUT,
            ..Default::default()
        };
        assert_ne!(flags_for("short_grass", &quads) & FLAG_THIN, 0);
        // A lily pad is a single quad, so it is thin by construction now rather
        // than by being a plant: light filters through it the same way.
        assert_ne!(flags_for("lily_pad", &quads) & FLAG_THIN, 0);

        // Leaves are a cube with holes in the sprite, so the name rule stays.
        assert_ne!(flags_for("oak_leaves", &cube(ALPHA_CUTOUT)) & FLAG_THIN, 0);
        assert_ne!(flags_for("vine", &cube(ALPHA_CUTOUT)) & FLAG_THIN, 0);

        // A light source is not a leaf: its own glow fills its shadow.
        let fire = MaterialRecord { emission: 220, ..quads.clone() };
        assert_eq!(flags_for("fire", &fire) & FLAG_THIN, 0);

        assert_eq!(flags_for("stone", &cube(ALPHA_SOLID)) & FLAG_THIN, 0);
    }

    #[test]
    fn emission_follows_the_blockstate_where_vanilla_does() {
        let em = |b: &str, s: &str| pbr(b, &StateKey(s)).3;

        assert!(em("furnace", "facing=north,lit=true") > 0);
        assert_eq!(em("furnace", "facing=north,lit=false"), 0);
        assert!(em("redstone_lamp", "lit=true") > 0);
        assert_eq!(em("redstone_lamp", "lit=false"), 0);
        assert!(em("white_candle", "candles=3,lit=true,waterlogged=false") > 0);
        assert_eq!(em("white_candle", "candles=3,lit=false,waterlogged=false"), 0);
        assert!(em("campfire", "lit=true") > 0);
        assert_eq!(em("campfire", "lit=false"), 0);
        assert!(em("cave_vines", "berries=true") > 0);
        assert_eq!(em("cave_vines", "berries=false"), 0);

        // Charges scale monotonically and 0 is dark.
        assert_eq!(em("respawn_anchor", "charges=0"), 0);
        let anchor: Vec<u8> =
            (1..=4).map(|c| em("respawn_anchor", &format!("charges={c}"))).collect();
        assert!(anchor.windows(2).all(|w| w[0] < w[1]), "{anchor:?}");
    }

    #[test]
    fn the_emission_table_names_the_right_blocks() {
        let none = StateKey("");
        let em = |b: &str| pbr(b, &none).3;

        // Rule order used to shadow this behind the plain obsidian rule.
        assert!(em("crying_obsidian") > 0);
        assert_eq!(em("obsidian"), 0);
        // `fire` the substring used to light the corals and the flower.
        assert!(em("fire") > 0);
        assert_eq!(em("fire_coral"), 0);
        assert_eq!(em("fire_coral_block"), 0);
        assert_eq!(em("torchflower"), 0);
        assert!(em("torch") > 0);
        // A sample of the vanilla emitters the table used to miss.
        for b in ["end_rod", "nether_portal", "glow_lichen", "amethyst_cluster", "sea_pickle"] {
            assert!(em(b) > 0, "{b} should glow");
        }
    }
}
