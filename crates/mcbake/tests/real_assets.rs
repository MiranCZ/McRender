//! End-to-end checks against the real jar and the real save.
//!
//! Skipped rather than failed when neither is present, so the suite still runs
//! on a fresh checkout that has not pregenerated a world.

use mcassets::{geom::ElementView, material, Assets};
use std::{collections::HashMap, path::Path};

/// Direction indices, for readability. Same order as `model::DIRS`.
const DOWN: usize = 0;
const UP: usize = 1;
const NORTH: usize = 2;
const SOUTH: usize = 3;
const WEST: usize = 4;
const EAST: usize = 5;

fn assets() -> Option<Assets> {
    let cache = Path::new("../../assets/generated");
    if !mcassets::jar::available(cache, mcassets::DEFAULT_VERSION) {
        eprintln!("skipping: no Minecraft client on this machine");
        return None;
    }
    Some(
        Assets::load(cache, mcassets::DEFAULT_VERSION, None, 0)
            .expect("compiling the asset tables"),
    )
}

fn props(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

/// Everything below reads the *packed* table rather than the resolver, so a
/// packing mistake fails a test instead of quietly rendering wrong.
struct Model<'a> {
    assets: &'a Assets,
    mat: &'a material::MaterialRecord,
    elements: Vec<ElementView>,
}

fn model<'a>(a: &'a Assets, n: &str, p: &[(&str, &str)]) -> Model<'a> {
    let mat = &a.materials[a.material_for(n, &props(p)) as usize];
    Model { assets: a, mat, elements: a.geom.elements_of(&mat.geom).collect() }
}

impl Model<'_> {
    /// One element's box in sixteenths, as `[x0, y0, z0, x1, y1, z1]`.
    fn boxed(&self, i: usize) -> [f32; 6] {
        let e = self.elements[i];
        [e.from[0], e.from[1], e.from[2], e.to[0], e.to[1], e.to[2]]
    }

    /// The sprite one element paints a direction with, or "-" where the model
    /// declares nothing there.
    fn sprite(&self, i: usize, dir: usize) -> String {
        match self.assets.geom.face(self.elements[i].face_base, dir) {
            Some(f) => self.assets.atlas.meta[f.base as usize].name.clone(),
            None => "-".to_string(),
        }
    }

    fn face(&self, i: usize, dir: usize) -> mcassets::geom::FaceView {
        self.assets
            .geom
            .face(self.elements[i].face_base, dir)
            .unwrap_or_else(|| panic!("element {i} declares no face on dir {dir}"))
    }

    fn alpha_of(&self) -> u32 {
        self.mat.alpha
    }
}

/// Coordinates are stored in 1/256 of a model unit, so anything off an integer
/// comes back a shade out. Half a step is well under a texel.
#[track_caller]
fn close(got: [f32; 6], want: [f32; 6]) {
    for i in 0..6 {
        assert!((got[i] - want[i]).abs() < 1.0 / 256.0, "{got:?} != {want:?}");
    }
}

/// Air must stay material 0. Everything downstream reads a nonzero id as
/// occupancy, and `air.json` is a real blockstate with a real model, so a
/// generic lookup resolves it to a solid cube and fills the sky with terrain.
#[test]
fn air_resolves_to_material_zero() {
    let Some(a) = assets() else { return };
    for n in ["minecraft:air", "minecraft:cave_air", "minecraft:void_air", "air"] {
        assert_eq!(a.material_for(n, &HashMap::new()), mcassets::AIR, "{n}");
    }
    // An unknown block is air too, rather than a magenta cube in the terrain.
    assert_eq!(a.material_for("somemod:reactor", &HashMap::new()), mcassets::AIR);
}

/// Block properties have to reach the model, or every stair is a cube and every
/// snow layer is full height.
#[test]
fn properties_select_the_right_variant() {
    let Some(a) = assets() else { return };

    let stone = model(&a, "minecraft:stone", &[]);
    assert_eq!(stone.elements.len(), 1);
    close(stone.boxed(0), [0.0, 0.0, 0.0, 16.0, 16.0, 16.0]);
    assert_ne!(stone.mat.flags & material::FLAG_FULL_CUBE, 0);
    assert!(stone.mat.occludes());

    // Snow height tracks the layer count: two sixteenths per layer.
    for (layers, height) in [("1", 2.0), ("3", 6.0), ("7", 14.0)] {
        let m = model(&a, "minecraft:snow", &[("layers", layers)]);
        close(m.boxed(0), [0.0, 0.0, 0.0, 16.0, height, 16.0]);
        assert_eq!(m.mat.flags & material::FLAG_FULL_CUBE, 0, "layers={layers}");
    }
    // Eight layers is a full block, not a layer model.
    let full = model(&a, "minecraft:snow", &[("layers", "8")]);
    assert_ne!(full.mat.flags & material::FLAG_FULL_CUBE, 0);

    // Slab halves occupy opposite ends of the same cell.
    close(
        model(&a, "minecraft:oak_slab", &[("type", "bottom")]).boxed(0),
        [0.0, 0.0, 0.0, 16.0, 8.0, 16.0],
    );
    close(
        model(&a, "minecraft:oak_slab", &[("type", "top")]).boxed(0),
        [0.0, 8.0, 0.0, 16.0, 16.0, 16.0],
    );
}

/// The whole point of the rework: a model is rendered as the list of boxes it
/// actually is, with only the faces it actually declares.
///
/// Each of these was wrong under the old five-class scheme, and each is wrong in
/// its own way -- a merged cube, a dropped box, a fabricated side, an ignored
/// rotation.
#[test]
fn models_keep_every_box_and_only_the_faces_they_declare() {
    let Some(a) = assets() else { return };

    // A cactus is a full cube carrying top and bottom, plus two inset boxes
    // carrying the sides. Merged into its bounding box it loses the 1/16 waist
    // and, worse, starts burying whatever is behind it.
    let cactus = model(&a, "minecraft:cactus", &[]);
    assert_eq!(cactus.elements.len(), 3);
    close(cactus.boxed(0), [0.0, 0.0, 0.0, 16.0, 16.0, 16.0]);
    assert_eq!(cactus.elements[0].face_mask, (1 << DOWN) | (1 << UP));
    close(cactus.boxed(1), [0.0, 0.0, 1.0, 16.0, 16.0, 15.0]);
    close(cactus.boxed(2), [1.0, 0.0, 0.0, 15.0, 16.0, 16.0]);
    assert!(!cactus.mat.occludes(), "a ray fits past its waist");

    // A rail is one flat quad painted on its two faces and nothing else. The
    // four sides a thickened box used to fabricate are the rim the user could
    // see edge-on, where in game there is nothing at all.
    for (block, p) in
        [("minecraft:rail", &[("shape", "north_south")][..]), ("minecraft:lily_pad", &[])]
    {
        let m = model(&a, block, p);
        assert_eq!(m.elements.len(), 1, "{block}");
        assert_eq!(m.elements[0].face_mask, (1 << DOWN) | (1 << UP), "{block}");
        assert_eq!(m.elements[0].flat_axis, Some(1), "{block} is flat in y");
        assert!(m.elements[0].rot.is_none(), "{block}");
    }

    // Iron bars are a post of two crossed quads plus an arm per connection --
    // five elements once north is joined, where the two-box class kept two.
    let bars = model(&a, "minecraft:iron_bars", &[("north", "true")]);
    assert!(bars.elements.len() >= 3, "{} elements", bars.elements.len());
    assert!(bars.elements.iter().all(|e| e.flat_axis.is_some()), "every one is a quad");
    assert_ne!(bars.mat.flags & material::FLAG_QUADS_ONLY, 0);

    // Fire is quads turned 22.5 degrees and rescaled, each declaring the single
    // direction it faces. Read as boxes it came out a pair of stairs.
    let fire = model(&a, "minecraft:fire", &[]);
    assert!(fire.elements.len() >= 4, "{} elements", fire.elements.len());
    for (i, e) in fire.elements.iter().enumerate() {
        assert!(e.flat_axis.is_some(), "element {i} is a quad");
    }
    assert!(
        fire.elements.iter().filter(|e| e.rot.is_some()).count() >= 4,
        "the floor sheets lean; a fire of upright quads is a fire of cardboard"
    );

    // Chorus flower is six boxes and a core. The two largest reproduced a lump.
    let chorus = model(&a, "minecraft:chorus_flower", &[("age", "0")]);
    assert!(chorus.elements.len() >= 5, "{} elements", chorus.elements.len());

    // A plant is two rescaled 45-degree quads, which needs no special case now:
    // it is just an element list with rotations in it.
    let grass = model(&a, "minecraft:short_grass", &[]);
    assert_eq!(grass.elements.len(), 2);
    assert!(grass.elements.iter().all(|e| e.rot.is_some() && e.flat_axis.is_some()));
    assert_ne!(grass.mat.flags & material::FLAG_QUADS_ONLY, 0);
}

/// A coincident second element paints over the first rather than fighting it
/// for the same surface -- and, because it stays one element, the block is still
/// something the bake may bury its neighbours behind.
#[test]
fn a_grass_block_is_one_cube_wearing_its_overlay() {
    let Some(a) = assets() else { return };
    let grass = model(&a, "minecraft:grass_block", &[("snowy", "false")]);
    assert_eq!(grass.elements.len(), 1);
    assert_ne!(grass.mat.flags & material::FLAG_FULL_CUBE, 0);
    assert!(grass.mat.occludes());

    let side = grass.face(0, NORTH);
    assert_eq!(a.atlas.meta[side.base as usize].name, "grass_block_side");
    assert_eq!(a.atlas.meta[side.overlay as usize].name, "grass_block_side_overlay");
    assert!(side.overlay_tinted, "the overlay takes the biome colour");
    assert!(!side.tinted, "the dirt under it does not");
    assert!(grass.face(0, UP).tinted);
    assert_eq!(grass.mat.tint_source, material::TINT_GRASS);
    // And vanilla turns it at random per position, which is what stops a field
    // of it reading as one tile repeated.
    assert_eq!(grass.mat.rand_turns, material::RAND_TURNS);
    assert_eq!(model(&a, "minecraft:oak_planks", &[]).mat.rand_turns, 0);
}

/// The leafy top of a bamboo stalk is a multipart union of a stalk box and a
/// tuft of axis-aligned quads. Read as a solid it merges into a 14x16x14 opaque
/// block, and taking face textures in element order paints it with bark.
#[test]
fn bamboo_wears_its_leaves_where_it_has_them() {
    let Some(a) = assets() else { return };
    let bamboo = |p: &[(&str, &str)]| model(&a, "minecraft:bamboo", p);

    // A bare segment is the stalk itself: two sixteenths across, and bark.
    let stalk = bamboo(&[("age", "0"), ("leaves", "none")]);
    assert_eq!(stalk.elements.len(), 1);
    close(stalk.boxed(0), [7.0, 0.0, 7.0, 9.0, 16.0, 9.0]);
    assert_eq!(stalk.sprite(0, SOUTH), "bamboo_stalk");

    // With leaves the stalk keeps its own box and the tuft gets its own, so the
    // leaf art no longer has to fight the bark for a single set of six faces.
    for (leaves, want) in [("small", "bamboo_small_leaves"), ("large", "bamboo_large_leaves")] {
        let m = bamboo(&[("age", "0"), ("leaves", leaves)]);
        assert!(m.elements.len() > 1, "leaves={leaves}");
        close(m.boxed(0), [7.0, 0.0, 7.0, 9.0, 16.0, 9.0]);
        assert_eq!(m.sprite(0, SOUTH), "bamboo_stalk", "leaves={leaves}");
        assert!(
            (1..m.elements.len()).any(|i| m.sprite(i, SOUTH) == want),
            "leaves={leaves}: no element wears {want}"
        );
        // Leaf art is full of holes, and the stalk's opaque faces must not be
        // what decides the material's alpha.
        assert_eq!(m.alpha_of(), material::ALPHA_CUTOUT, "leaves={leaves}");
        assert_ne!(m.mat.flags & material::FLAG_CUTOUT, 0, "leaves={leaves}");
    }
}

/// Crops, seagrass and the like are pairs of axis-aligned quads; a vine, a sculk
/// shrieker and mangrove roots have quads in them but are not made of them.
/// Under the old scheme the first group had to be told from the second by a
/// width threshold, and now nothing has to tell them apart at all.
#[test]
fn plants_are_quads_and_the_blocks_that_merely_contain_quads_are_not() {
    let Some(a) = assets() else { return };
    let quads = |n: &str, p: &[(&str, &str)]| {
        model(&a, n, p).mat.flags & material::FLAG_QUADS_ONLY != 0
    };

    for (block, p) in [
        ("minecraft:wheat", &[("age", "7")][..]),
        ("minecraft:carrots", &[("age", "7")]),
        ("minecraft:beetroots", &[("age", "3")]),
        ("minecraft:nether_wart", &[("age", "3")]),
        ("minecraft:seagrass", &[]),
        ("minecraft:tall_seagrass", &[("half", "lower")]),
        ("minecraft:poppy", &[]),
        ("minecraft:short_grass", &[]),
        ("minecraft:vine", &[("north", "true"), ("east", "true")]),
    ] {
        assert!(quads(block, p), "{block}");
    }

    // These carry quads and solids together, so they have an inside.
    assert!(!quads("minecraft:mangrove_roots", &[]));
    assert!(!quads("minecraft:sculk_shrieker", &[("can_summon", "false")]));
    assert!(!quads("minecraft:cake", &[("bites", "0")]));
    assert!(!quads("minecraft:lantern", &[("hanging", "false")]));
}

/// The decorations that a "is this a plant" heuristic used to mistake for
/// billboards. They are all still solid geometry with a turned quad attached,
/// and each of these was a visible bug at some point.
#[test]
fn decorations_keep_the_solid_they_decorate() {
    let Some(a) = assets() else { return };
    for (block, p) in [
        ("minecraft:lantern", &[("hanging", "false")][..]),
        ("minecraft:white_candle", &[("candles", "1"), ("lit", "false")]),
        ("minecraft:sculk_sensor", &[("sculk_sensor_phase", "inactive")]),
        ("minecraft:brewing_stand", &[("has_bottle_0", "false"), ("has_bottle_1", "false"), ("has_bottle_2", "false")]),
    ] {
        let m = model(&a, block, p);
        assert!(!m.elements.is_empty(), "{block}");
        assert!(
            m.elements.iter().any(|e| e.flat_axis.is_none()),
            "{block} has a solid in it"
        );
    }

    // A flowerbed is all quads, but the one that matters lies *flat* on the
    // ground: read as a billboard it stands the petals up as white slabs, which
    // is what a lawn of cherry petals looked like.
    let petals = model(&a, "minecraft:pink_petals", &[("facing", "north"), ("flower_amount", "1")]);
    assert_eq!(petals.elements[0].flat_axis, Some(1), "the petal plate lies flat");
    assert_eq!(petals.elements[0].face_mask, (1 << DOWN) | (1 << UP));
    assert!(petals.elements[0].rot.is_none());
    // The stems behind it are turned quads that paint only their own edges, and
    // they must not lend their sprite to the plate.
    assert!(petals.elements[1..].iter().all(|e| e.rot.is_some()));

    // A lantern's body is a box a sixth of its cell, and its art sits in the
    // corner of a shared sheet. Sampling by cell position lands on the
    // transparent remainder and cuts the whole block away.
    let lantern = model(&a, "minecraft:lantern", &[("hanging", "false")]);
    close(lantern.boxed(0), [5.0, 0.0, 5.0, 11.0, 7.0, 11.0]);
    assert_eq!(lantern.face(0, SOUTH).uv, [0.0, 2.0, 6.0, 9.0]);
}

/// Half the model set packs several parts into one sprite and says with a `uv`
/// rect which part each face takes. A lantern is the clearest: its body sits in
/// the middle of its cell but its art is in the corner of the sheet, so a face
/// that sampled by position would land on the transparent remainder and the
/// block would be cut away to nothing.
#[test]
fn faces_carry_the_rect_their_model_asked_for() {
    let Some(a) = assets() else { return };

    // A quiet model still gets the default, which for a full cube is the whole
    // sprite on every face.
    let stone = model(&a, "minecraft:stone", &[]);
    for d in 0..6 {
        assert_eq!(stone.face(0, d).uv, [0.0, 0.0, 16.0, 16.0], "dir {d}");
    }

    // A bottom slab's sides show the bottom half of the sprite, top half for a
    // top slab: the rect follows the surface, which is what reading the hit
    // position used to reproduce for free and must keep reproducing.
    assert_eq!(
        model(&a, "minecraft:oak_slab", &[("type", "bottom")]).face(0, SOUTH).uv,
        [0.0, 8.0, 16.0, 16.0]
    );
    assert_eq!(
        model(&a, "minecraft:oak_slab", &[("type", "top")]).face(0, SOUTH).uv,
        [0.0, 0.0, 16.0, 8.0]
    );

    // Rects run backwards as often as forwards; a rail's `down` is authored
    // upside down, and packing that as a min/max pair would flip the sprite.
    assert_eq!(model(&a, "minecraft:rail", &[]).face(0, DOWN).uv, [0.0, 16.0, 16.0, 0.0]);
}

/// `axis` rotates the model, and the rotation has to reach the face textures or
/// every horizontal log shows end grain on the wrong pair of faces.
#[test]
fn log_axis_moves_the_end_grain() {
    let Some(a) = assets() else { return };
    let ends = |axis: &str| {
        let m = model(&a, "minecraft:oak_log", &[("axis", axis)]);
        (0..6).filter(|&d| m.sprite(0, d).ends_with("_top")).collect::<Vec<_>>()
    };
    assert_eq!(ends("y"), vec![DOWN, UP], "axis=y puts end grain on down/up");
    assert_eq!(ends("z"), vec![NORTH, SOUTH], "axis=z puts end grain on north/south");
    assert_eq!(ends("x"), vec![WEST, EAST], "axis=x puts end grain on west/east");
}

/// Vanilla turns a face's texture with the model unless the variant sets
/// `uvlock`. Bark is the visible case: a log laid on its side has its grain
/// running along the trunk, not around it.
#[test]
fn a_turned_model_takes_its_texture_with_it_unless_uvlock_says_otherwise() {
    let Some(a) = assets() else { return };

    // `oak_log` axis=x is {x: 90, y: 90} with no uvlock, so the bark on the
    // sides has to come back round with the model.
    let log = model(&a, "minecraft:oak_log", &[("axis", "x")]);
    assert!(
        (0..6).any(|d| log.assets.geom.face(log.elements[0].face_base, d).unwrap().uv_rot != 0),
        "a turned log with every face upright is a log with its grain going the wrong way"
    );
    // Unturned, nothing is corrected.
    let upright = model(&a, "minecraft:oak_log", &[("axis", "y")]);
    for d in 0..6 {
        assert_eq!(upright.face(0, d).uv_rot, 0, "dir {d}");
    }

    // Stairs set uvlock, so a turned one keeps its top texture world-aligned --
    // which for the renderer means no correction at all.
    let stair = |facing: &str| {
        model(
            &a,
            "minecraft:oak_stairs",
            &[("facing", facing), ("half", "bottom"), ("shape", "straight")],
        )
    };
    assert_eq!(stair("east").face(0, UP).uv_rot, 0);
    assert_eq!(stair("north").face(0, UP).uv_rot, 0);
}

/// Tinting is read from the models, and which colormap applies is a name rule.
/// Both halves have to be right or the world is grey-green.
#[test]
fn tint_sources_follow_the_models_and_the_hardcoded_exceptions() {
    let Some(a) = assets() else { return };
    let mat = |n: &str, p: &[(&str, &str)]| &a.materials[a.material_for(n, &props(p)) as usize];

    assert_eq!(mat("minecraft:oak_leaves", &[]).tint_source, material::TINT_FOLIAGE);
    // Spruce and birch are hardcoded in Java, not looked up in the colormap.
    let spruce = mat("minecraft:spruce_leaves", &[]);
    assert_eq!(spruce.tint_source, material::TINT_CONST);
    assert_eq!(spruce.const_tint, 0x619961);
    // Azalea art is already coloured and carries no tint index at all.
    assert_eq!(mat("minecraft:azalea_leaves", &[]).tint_source, material::TINT_NONE);
    assert_eq!(mat("minecraft:water", &[]).tint_source, material::TINT_WATER);
}

/// Water fills the cell of anything standing in it. Drawn without, a fence in a
/// lake is a fence in a shaft of air, with the water walling it in.
#[test]
fn blocks_standing_in_water_bring_the_water_with_them() {
    use mcassets::material::Body;
    let Some(a) = assets() else { return };
    let water = a.material_for("minecraft:water", &HashMap::new());
    let id = |n: &str, wet: &str| {
        a.material_for(n, &props(&[("waterlogged", wet), ("type", "bottom"), ("berries", "false")]))
    };
    let mat = |id: u16| &a.materials[id as usize];

    for n in ["oak_fence", "oak_slab", "oak_leaves", "glass_pane", "lantern", "fire_coral", "copper_grate"] {
        let (dry, wet) = (id(n, "false"), id(n, "true"));
        assert_eq!(mat(dry).body().liquid, None, "{n}");
        assert_eq!((mat(wet).body(), mat(wet).water), (Body::SOAKED, water), "{n}");
        assert_eq!((&mat(wet).geom, mat(wet).emission), (&mat(dry).geom, mat(dry).emission), "{n}");
        assert!(!mat(wet).occludes(), "{n}");
    }
    // These have no such property, because they are never without.
    for n in ["kelp", "kelp_plant", "seagrass", "tall_seagrass"] {
        let m = a.material_for(n, &props(&[("half", "lower")]));
        assert_eq!(mat(m).body(), Body::SOAKED, "{n}");
        assert_eq!(a.from_above()[m as usize], water, "{n} is no hole in the lake it tops");
    }
    // Nothing to see but the water, and no room for any.
    assert_eq!(id("barrier", "true"), water);
    assert_eq!(id("stone", "true"), id("stone", "false"));
    assert_eq!(id("water", "true"), water);
    assert_eq!(id("somemod:pipe", "true"), mcassets::AIR);
}

/// Fluids have no elements in their models; without the override every ocean is
/// a hole in the world.
#[test]
fn fluids_are_solid_and_textured() {
    let Some(a) = assets() else { return };
    for (block, sprite) in [("minecraft:water", "water_still"), ("minecraft:lava", "lava_still")] {
        let m = model(&a, block, &[]);
        assert_ne!(m.mat.flags & material::FLAG_FULL_CUBE, 0, "{block}");
        assert_eq!(m.sprite(0, UP), sprite, "{block}");
    }
    assert_ne!(
        a.materials[a.material_for("minecraft:lava", &HashMap::new()) as usize].flags
            & material::FLAG_EMISSIVE,
        0
    );
}

/// The M9 material truth: translucency filters, thinness transmits, and
/// emission follows the blockstate.
#[test]
fn translucency_emission_and_thinness_survive_the_real_assets() {
    let Some(a) = assets() else { return };
    let mat = |n: &str, p: &[(&str, &str)]| &a.materials[a.material_for(n, &props(p)) as usize];

    // Glass-class cubes filter: translucent, never cutout-binarised, never bury.
    for b in [
        "minecraft:glass",
        "minecraft:white_stained_glass",
        "minecraft:tinted_glass",
        "minecraft:ice",
    ] {
        let m = mat(b, &[]);
        assert_eq!(m.alpha, material::ALPHA_TRANSLUCENT, "{b}");
        assert_eq!(m.flags & material::FLAG_CUTOUT, 0, "{b} must filter, not binarise");
        assert!(!m.occludes(), "{b} must not bury its neighbours");
    }

    // Leaves and anything made of quads transmit; a solid does not.
    assert_ne!(mat("minecraft:oak_leaves", &[]).flags & material::FLAG_THIN, 0);
    assert_ne!(mat("minecraft:short_grass", &[]).flags & material::FLAG_THIN, 0);
    assert_ne!(mat("minecraft:lily_pad", &[]).flags & material::FLAG_THIN, 0);
    assert_eq!(mat("minecraft:stone", &[]).flags & material::FLAG_THIN, 0);
    assert_eq!(mat("minecraft:oak_stairs", &[]).flags & material::FLAG_THIN, 0);

    // Emission follows the blockstate, and lit/unlit are distinct records.
    let em = |n: &str, p: &[(&str, &str)]| mat(n, p).emission;
    assert!(em("minecraft:furnace", &[("facing", "north"), ("lit", "true")]) > 0);
    assert_eq!(em("minecraft:furnace", &[("facing", "north"), ("lit", "false")]), 0);
    assert_ne!(
        a.material_for("minecraft:furnace", &props(&[("facing", "north"), ("lit", "true")])),
        a.material_for("minecraft:furnace", &props(&[("facing", "north"), ("lit", "false")])),
    );

    // The table bugs: rule order hid crying obsidian, `fire` lit the corals.
    assert!(em("minecraft:crying_obsidian", &[]) > 0);
    assert_eq!(em("minecraft:obsidian", &[]), 0);
    assert_eq!(em("minecraft:fire_coral", &[]), 0);
    assert_eq!(em("minecraft:fire_coral_block", &[]), 0);
    assert!(em("minecraft:glowstone", &[]) > 0);

    // A sample of the vanilla emitters the table used to miss entirely.
    for b in ["minecraft:end_rod", "minecraft:nether_portal", "minecraft:sea_pickle"] {
        assert!(em(b, &[]) > 0, "{b} should glow");
    }
}

/// Multipart blocks carry no state list, so the enumeration is rebuilt from the
/// predicates. If that regresses the symptom is silent: every leaf litter patch
/// becomes the same north-facing quarter plate, and every fence a bare post.
#[test]
fn multipart_states_follow_their_properties() {
    let Some(a) = assets() else { return };
    // Leaf litter grows a quarter of the block per segment, and `facing` turns
    // the plate: with segments running east the strip lies along x, not z.
    let litter = |seg: &str, face: &str| {
        model(&a, "minecraft:leaf_litter", &[("segment_amount", seg), ("facing", face)])
    };
    close(litter("1", "north").boxed(0), [0.0, 0.25, 0.0, 8.0, 0.25, 8.0]);
    close(litter("2", "north").boxed(0), [0.0, 0.25, 0.0, 8.0, 0.25, 16.0]);
    close(litter("4", "north").boxed(0), [0.0, 0.25, 0.0, 16.0, 0.25, 16.0]);
    // Three segments is two plates, and both have to survive: a rule that kept
    // the larger would drop the corner one every time.
    let three = litter("3", "north");
    assert_eq!(three.elements.len(), 2);
    close(three.boxed(1), [8.0, 0.25, 8.0, 16.0, 0.25, 16.0]);
    // Facing turns the plates rather than replacing them.
    close(litter("2", "east").boxed(0), [0.0, 0.25, 0.0, 16.0, 0.25, 8.0]);

    // A fence with nothing to connect to is its post alone; one connection adds
    // an arm. `north=false` is named by no predicate, so this only works if
    // untested values get a state of their own.
    let sides = [("north", "false"), ("east", "false"), ("south", "false"), ("west", "false")];
    let bare = model(&a, "minecraft:oak_fence", &sides);
    close(bare.boxed(0), [6.0, 0.0, 6.0, 10.0, 16.0, 10.0]);
    let mut joined = sides;
    joined[0].1 = "true";
    let one = model(&a, "minecraft:oak_fence", &joined);
    assert!(one.elements.len() > bare.elements.len(), "a connection adds an arm");

    // Sculk vein is a face decal, and which face is a property. Taking the first
    // case instead would put every one of them on a north wall.
    let vein = |d: &str| {
        let mut p = vec![("down", "false"), ("up", "false"), ("north", "false"), ("east", "false"), ("south", "false"), ("west", "false")];
        p.iter_mut().find(|(k, _)| *k == d).unwrap().1 = "true";
        model(&a, "minecraft:sculk_vein", &p).boxed(0)
    };
    close(vein("down"), [0.0, 0.1, 0.0, 16.0, 0.1, 16.0]);
    close(vein("up"), [0.0, 15.9, 0.0, 16.0, 15.9, 16.0]);
    close(vein("north"), [0.0, 0.0, 0.1, 16.0, 16.0, 0.1]);
}

/// Only air, and the handful of genuinely invisible technical blocks, may have
/// no geometry. Anything else classified empty is a hole in the world.
#[test]
fn nothing_visible_is_left_without_geometry() {
    let Some(a) = assets() else { return };
    let mut invisible: Vec<&str> = a
        .block_names()
        .filter(|b| a.materials[a.material_for(b, &HashMap::new()) as usize].is_empty())
        .collect();
    invisible.sort();
    assert_eq!(
        invisible,
        ["air", "barrier", "cave_air", "light", "structure_void", "void_air"],
        "unexpected blocks render as nothing"
    );

    // And nothing visible has a face the atlas could not resolve, which renders
    // as the magenta miss marker.
    assert_eq!(a.stats.unresolved_sprites, 0, "materials with an unresolved sprite");
}

/// The blocks the game draws from code have their own shapes, whichever way they
/// are turned, and what is too tall for its block goes on in the next.
#[test]
fn blocks_drawn_from_code_have_their_shapes() {
    let Some(a) = assets() else { return };
    let chest = model(&a, "chest", &[("facing", "south"), ("type", "single")]);
    close(chest.boxed(0), [1.0, 9.0, 1.0, 15.0, 14.0, 15.0]);
    close(chest.boxed(1), [1.0, 0.0, 1.0, 15.0, 10.0, 15.0]);
    close(chest.boxed(2), [7.0, 7.0, 15.0, 9.0, 11.0, 16.0]);
    let west = model(&a, "chest", &[("facing", "west"), ("type", "single")]);
    close(west.boxed(2), [0.0, 7.0, 7.0, 1.0, 11.0, 9.0]);

    // The halves of a pair meet with nothing between them.
    let left = model(&a, "chest", &[("facing", "south"), ("type", "left")]);
    close(left.boxed(1), [0.0, 0.0, 1.0, 15.0, 10.0, 15.0]);
    assert!(!left.elements[1].declares(WEST) && left.elements[1].declares(EAST));

    for (name, _) in mcassets::entity::build(Path::new("nowhere")).0 {
        let m = &a.materials[a.material_for(&name, &HashMap::new()) as usize];
        assert_eq!(m.flags & material::FLAG_FULL_CUBE, 0, "{name} is still a stand-in");
    }

    let id = |n: &str, p: &[(&str, &str)]| a.material_for(n, &props(p));
    let standing = id("red_banner", &[("rotation", "3")]);
    let hanging = id("red_wall_banner", &[("facing", "east")]);
    let at = |m: u16| a.spills(m).iter().map(|s| s.0).collect::<Vec<_>>();
    assert_eq!((at(standing), at(hanging)), (vec![[0, 1, 0]], vec![[0, -1, 0]]));
    assert!(at(id("chest", &[("facing", "north"), ("type", "single")])).is_empty());

    // Into air and water, and over nothing else.
    let part = a.spills(standing)[0].1;
    let water = id("water", &[]);
    assert_eq!(a.with_spill(mcassets::AIR, part), Some(part));
    assert!(a.with_spill(water, part).is_some_and(|m| a.materials[m as usize].flags & material::FLAG_WATERLOGGED != 0));
    assert_eq!(a.with_spill(id("stone", &[]), part), None);
    let mut grid = mcbake::VoxelGrid { min: [0; 3], dims: [1, 3, 1], data: vec![standing, 0, 0], biomes: vec![0], biome_dims: [1, 1] };
    grid.spill(vec![[0, 0, 0]], &a);
    assert_eq!(grid.data, [standing, part, 0]);
}

/// Widening the burial rule is how a bake starts leaking rays through the
/// ground, and narrowing it is how it starts costing memory. Both are worth
/// noticing, so the set is pinned to what a full cube of opaque art means.
#[test]
fn only_solid_full_cubes_bury_their_neighbours() {
    let Some(a) = assets() else { return };
    let occl = |n: &str, p: &[(&str, &str)]| model(&a, n, p).mat.occludes();

    for b in ["minecraft:stone", "minecraft:dirt", "minecraft:oak_planks", "minecraft:deepslate"] {
        assert!(occl(b, &[]), "{b}");
    }
    // A cactus fills its cell with boxes but leaves a gap at the waist; leaves
    // and glass are full cubes a ray goes through for other reasons.
    for (b, p) in [
        ("minecraft:cactus", &[][..]),
        ("minecraft:oak_leaves", &[]),
        ("minecraft:glass", &[]),
        ("minecraft:water", &[]),
        ("minecraft:short_grass", &[]),
        ("minecraft:oak_slab", &[("type", "bottom")]),
    ] {
        assert!(!occl(b, p), "{b}");
    }
}

/// Progress has to reach the caller *during* the bake, not as one report at the
/// end -- a bar that only fills when the work is already over is a bar that was
/// never needed. Also pins that the region count is known before any region is
/// read, which is what makes it the only honest denominator.
#[test]
fn a_bake_reports_regions_as_it_reads_them() {
    let Some(a) = assets() else { return };
    let save = Path::new("../../worlds/alpha");
    if !save.join("world").exists() {
        eprintln!("skipping: no generated world");
        return;
    }

    #[derive(Default)]
    struct Spy {
        phases: std::sync::Mutex<Vec<mcbake::Phase>>,
    }
    impl mcbake::BakeSink for Spy {
        fn at(&self, phase: mcbake::Phase) {
            self.phases.lock().unwrap().push(phase);
        }
    }

    let spy = Spy::default();
    let opts = mcbake::BakeOptions { sink: Some(&spy), ..Default::default() };
    let (_, stats) =
        mcbake::bake_window_with(save, [-488, -232], 256, (-64, 200), &a, &opts).unwrap();

    let phases = spy.phases.lock().unwrap().clone();
    let regions: Vec<(usize, usize)> = phases
        .iter()
        .filter_map(|p| match p {
            mcbake::Phase::Regions { done, total, .. } => Some((*done, *total)),
            _ => None,
        })
        .collect();

    assert_eq!(regions.first().map(|r| r.0), Some(0), "the total is announced before any read");
    let total = regions[0].1;
    assert!(total > 0, "no regions overlapped the window");
    assert_eq!(regions.last().map(|r| r.0), Some(total), "every region reported");
    assert_eq!(regions.len(), total + 1, "one report per region, plus the opening one");

    // The two passes after the chunk loop are the ones that look like a hang.
    assert!(phases.contains(&mcbake::Phase::Scanning));
    let hashed = phases.iter().any(|p| matches!(p, mcbake::Phase::Hashing { done, total } if done == total && *total > 0));
    assert!(hashed, "hashing never reported completion: {phases:?}");

    // The chunk count is live, not stamped at the end.
    let peak = phases
        .iter()
        .filter_map(|p| match p {
            mcbake::Phase::Regions { chunks, .. } => Some(*chunks),
            _ => None,
        })
        .max()
        .unwrap_or(0);
    assert!(peak > 0 && peak <= stats.chunks_used, "chunk count {peak} vs {}", stats.chunks_used);
}

/// The survey reads heightmaps and never looks at a block, so its idea of
/// "water" is a claim that has to be checked against the blocks themselves.
///
/// This is that check: bake a window for ground truth, survey the same save, and
/// compare per chunk. If `MOTION_BLOCKING - OCEAN_FLOOR` ever stops meaning
/// "there is fluid here", this fails rather than the map quietly drawing a world
/// with no lakes in it.
#[test]
fn the_surveys_water_agrees_with_the_blocks() {
    let Some(a) = assets() else { return };
    let save = Path::new("../../worlds/alpha");
    if !save.join("world").exists() {
        eprintln!("skipping: no generated world");
        return;
    }

    let map = mcbake::survey::survey(save, &Default::default()).unwrap();
    assert!(map.resolved() > 100, "only {} chunks surveyed", map.resolved());

    // Ground truth over one window: which columns have water at the surface.
    let extent = 512i32;
    let center = [0i32, 0];
    let (grid, _) = mcbake::bake_window(save, center, extent as u32, (-64, 200), &a).unwrap();
    let bodies = a.bodies();

    let mut agree = 0usize;
    let mut disagree = 0usize;
    let mut wet_chunks = 0usize;
    for cz in 0..(extent / 16) {
        for cx in 0..(extent / 16) {
            // Column at the centre of this chunk, in grid coordinates.
            let (gx, gz) = (cx as u32 * 16 + 8, cz as u32 * 16 + 8);
            let mut truth = false;
            for y in (0..grid.dims[1]).rev() {
                let m = grid.get(gx, y, gz);
                if m == 0 {
                    continue;
                }
                truth = bodies[m as usize].has_water();
                break;
            }

            let world_cx = (center[0] - extent / 2) / 16 + cx;
            let world_cz = (center[1] - extent / 2) / 16 + cz;
            let Some((_, _, w)) = map.at(world_cx, world_cz) else { continue };
            // The survey averages a chunk while the truth samples its centre, so
            // they are compared as "mostly wet" against "wet in the middle".
            let claim = w > 128;
            if claim {
                wet_chunks += 1;
            }
            if claim == truth {
                agree += 1;
            } else {
                disagree += 1;
            }
        }
    }

    assert!(wet_chunks > 0, "the survey found no water anywhere in a 512-block window");
    let total = agree + disagree;
    let ratio = agree as f32 / total as f32;
    eprintln!("survey vs blocks: {agree}/{total} agree ({:.1}%), {wet_chunks} wet chunks", ratio * 100.0);
    assert!(
        ratio > 0.9,
        "heightmap water disagrees with the blocks in {disagree} of {total} chunks"
    );
}

/// A survey of a large save reads every region file once, so it is cached. The
/// round trip has to survive a real map, not just the synthetic one the unit
/// test uses -- a real one has empty cells, saturated relief and a non-square
/// extent all at once.
#[test]
fn a_real_survey_survives_its_cache() {
    let save = Path::new("../../worlds/alpha");
    if !save.join("world").exists() {
        eprintln!("skipping: no generated world");
        return;
    }
    use mcbake::survey;

    let map = survey::survey(save, &Default::default()).unwrap();
    let dir = std::env::temp_dir().join(format!("mcbake-survey-real-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let key = survey::cache_key(save).expect("a save with regions has a key");
    let file = dir.join(format!("{key:016x}.bin"));

    survey::save_cached(&map, &file).unwrap();
    let back = survey::load_cached(&file).expect("round trip");

    assert_eq!(back.min, map.min);
    assert_eq!(back.dims, map.dims);
    assert_eq!(back.height, map.height);
    assert_eq!(back.relief, map.relief);
    assert_eq!(back.water, map.water);
    assert_eq!(back.resolved(), map.resolved());
    // Chunky pregenerates a square, and the bounding box is taken over the
    // chunks that resolved, so a completed run surveys as a solid rectangle.
    // A gap here would mean chunks inside the pregenerated area failed to read.
    assert_eq!(map.resolved(), map.cells(), "holes inside a completed pregen");
    assert!(map.cells() > 10_000, "only {} cells", map.cells());

    // The key follows the region files, so it is stable across two reads of an
    // untouched world -- otherwise the cache would never hit.
    assert_eq!(survey::cache_key(save).unwrap(), key);
    // And a different save is a different key.
    let beta = Path::new("../../worlds/beta");
    if beta.join("world").exists() {
        assert_ne!(survey::cache_key(beta).unwrap(), key);
    }

    std::fs::remove_dir_all(&dir).unwrap();
}

/// The census must find nothing in a world generated by the very version the
/// tables were compiled from. A count above zero here means block resolution has
/// regressed -- and because an unresolved block bakes as air, that is a failure
/// that otherwise shows up only as quietly missing terrain.
#[test]
fn a_matched_world_loses_no_blocks_to_the_census() {
    let Some(a) = assets() else { return };
    let save = Path::new("../../worlds/alpha");
    if !save.join("world").exists() {
        eprintln!("skipping: no generated world");
        return;
    }

    struct Silent;
    impl mcbake::BakeSink for Silent {
        fn at(&self, _: mcbake::Phase) {}
    }

    let opts = mcbake::BakeOptions { sink: Some(&Silent), census: true };
    let (_, stats) =
        mcbake::bake_window_with(save, [-488, -232], 256, (-64, 200), &a, &opts).unwrap();

    assert_eq!(
        stats.unknown_voxels, 0,
        "blocks this version's own world uses are missing from the table: {:?}",
        stats.unknown_names
    );
    assert!(stats.unknown_names.is_empty(), "{:?}", stats.unknown_names);

    // And the census is genuinely off by default, so `shoot` in a loop pays
    // nothing for it.
    let (_, plain) = mcbake::bake_window(save, [-488, -232], 256, (-64, 200), &a).unwrap();
    assert_eq!(plain.unknown_voxels, 0);
    assert!(plain.unknown_names.is_empty());
}

/// A cancelled bake stops rather than running to completion into a receiver
/// nobody is reading.
#[test]
fn a_cancelled_bake_fails_instead_of_returning_a_half_filled_grid() {
    let Some(a) = assets() else { return };
    let save = Path::new("../../worlds/alpha");
    if !save.join("world").exists() {
        eprintln!("skipping: no generated world");
        return;
    }

    struct StopAtOnce;
    impl mcbake::BakeSink for StopAtOnce {
        fn at(&self, _: mcbake::Phase) {}
        fn cancelled(&self) -> bool {
            true
        }
    }

    let opts = mcbake::BakeOptions { sink: Some(&StopAtOnce), ..Default::default() };
    match mcbake::bake_window_with(save, [-488, -232], 256, (-64, 200), &a, &opts) {
        Ok(_) => panic!("a cancelled bake must not return a grid"),
        Err(e) => assert!(e.to_string().contains("cancelled"), "{e}"),
    }
}

/// The bake has to resolve real chunk palettes and sample a plausible biome per
/// column, not fall back to zero everywhere.
#[test]
fn baking_a_real_window_resolves_materials_and_biomes() {
    let Some(a) = assets() else { return };
    let save = Path::new("../../worlds/alpha");
    if !save.join("world").exists() {
        eprintln!("skipping: no generated world");
        return;
    }

    let (grid, stats) = mcbake::bake_window(save, [-488, -232], 256, (-64, 200), &a).unwrap();
    assert!(stats.chunks_used > 100, "only {} chunks", stats.chunks_used);
    assert!(stats.non_air > 1_000_000, "only {} solid voxels", stats.non_air);

    // Every material id the bake produced must index the table.
    let max = grid.data.iter().copied().max().unwrap_or(0);
    assert!((max as usize) < a.materials.len(), "material id {max} is out of range");

    // Real terrain is not one biome, and it is not all the fallback either.
    let mut seen: Vec<u16> = grid.biomes.clone();
    seen.sort_unstable();
    seen.dedup();
    assert!(seen.len() > 1, "the whole window resolved to one biome: {seen:?}");
    let named: Vec<&str> =
        seen.iter().filter_map(|&b| a.biomes.names.get(b as usize)).map(String::as_str).collect();
    eprintln!("biomes in window: {named:?}");
    assert_eq!(seen.len(), named.len(), "a biome id fell outside the table");
}

/// The ring colours a meadow on the CPU and the window colours it in the shader,
/// through an sRGB texture. Skipping the decode on one side is a pale band
/// around every world, which nothing but a pair of renders would show.
#[test]
fn distant_plants_are_as_dark_as_near_ones() {
    let Some(a) = assets() else { return };
    let biome = a.biomes.id("minecraft:plains").expect("plains");
    let t = a.biomes.tint(biome);
    let decode = |v: f32| if v <= 0.04045 { v / 12.92 } else { ((v + 0.055) / 1.055).powf(2.4) };
    let hex = |c: u32| [16, 8, 0].map(|s| (c >> s & 0xff) as f32 / 255.0);
    for (block, tint) in [
        ("minecraft:grass_block", t.grass),
        ("minecraft:oak_leaves", t.foliage),
        ("minecraft:spruce_leaves", hex(0x619961)),
        ("minecraft:birch_leaves", hex(0x80a755)),
    ] {
        let mat = a.material_for(block, &props(&[])) as usize;
        let far = mcbake::horizon::column_color(&a, mat, biome);
        for k in 0..3 {
            let near = a.avg_color[mat][k] * decode(tint[k]);
            assert!((far[k] - near).abs() < 2e-3, "{block}: {far:?}, channel {k} should be {near}");
        }
    }
}
