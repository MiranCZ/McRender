//! Checks against the real generator and the real jar.
//!
//! Bumping the pinned Pumpkin revision is the one change here nothing else would
//! notice: it can compile and still place no trees, or place different ones on
//! every run. Skipped rather than failed when there is no jar.

use mcassets::Assets;
use mcbake::{MapData, VoxelGrid};
use mcpumpkin::World;
use std::{collections::HashMap, path::Path};

const SEED: i64 = 12345;
/// Forest over lush caves. The caves matter: their vegetation patches are what
/// came out differently on every run before revision 386020ef.
const CENTER: [i32; 2] = [80, -512];

fn assets() -> Option<Assets> {
    let cache = Path::new("../../assets/generated");
    if !mcassets::jar::available(cache, mcassets::DEFAULT_VERSION) {
        eprintln!("skipping: no Minecraft client on this machine");
        return None;
    }
    Some(Assets::load(cache, mcassets::DEFAULT_VERSION, None, 0).expect("compiling the asset tables"))
}

fn window(a: &Assets, center: [i32; 2], extent: u32) -> VoxelGrid {
    World::new(SEED).window(center, extent, (-64, 320), a, &|_, _| {})
}

fn count(a: &Assets, g: &VoxelGrid, block: &str) -> usize {
    // Deepslate is a pillar, and without its axis it resolves to a fallback the
    // generator never places. Blocks with no axis ignore the property.
    let m = a.material_for(block, &HashMap::from([("axis".to_string(), "y".to_string())]));
    assert_ne!(m, mcassets::AIR, "{block} is not a block");
    g.data.iter().filter(|&&v| v == m).count()
}

#[test]
fn a_seed_generates_the_same_world_every_time() {
    let Some(a) = assets() else { return };
    let (x, y) = (window(&a, CENTER, 192), window(&a, CENTER, 192));
    assert!(count(&a, &x, "moss_block") > 0, "the window no longer covers a vegetation patch");
    let differ = x.data.iter().zip(&y.data).filter(|(p, q)| p != q).count();
    assert_eq!(differ, 0, "voxels differ between two bakes of one seed");
    assert_eq!(x.biomes, y.biomes);
}

#[test]
fn the_window_holds_a_landscape_and_not_just_stone() {
    let Some(a) = assets() else { return };
    let g = window(&a, CENTER, 192);
    for block in ["stone", "deepslate", "dirt", "bedrock"] {
        assert!(count(&a, &g, block) > 100, "hardly any {block}");
    }
    let leaves: usize =
        ["oak_leaves", "dark_oak_leaves", "birch_leaves", "pale_oak_leaves"].iter().map(|b| count(&a, &g, b)).sum();
    assert!(leaves > 1000, "a forest with {leaves} leaves in it");
}

/// Features spill over chunk borders, so a window has to come out the same
/// whichever larger window it is cut from -- otherwise trees are sliced at the
/// edge of whatever was asked for.
#[test]
fn a_window_agrees_with_a_larger_one_around_it() {
    let Some(a) = assets() else { return };
    let (small, large) = (window(&a, CENTER, 64), window(&a, CENTER, 160));
    let off = [0, 2].map(|k| (small.min[k] - large.min[k]) as u32);
    let mut differ = 0;
    for y in 0..small.dims[1] {
        for z in 0..small.dims[2] {
            for x in 0..small.dims[0] {
                differ += (small.get(x, y, z) != large.get(x + off[0], y, z + off[1])) as usize;
            }
        }
    }
    let share = differ as f64 / small.data.len() as f64;
    assert!(share < 0.001, "{differ} voxels ({:.3}%) depend on the window size", share * 100.0);
}

#[test]
fn stitching_closes_the_horizon_seam_and_leaves_the_distance_alone() {
    let Some(a) = assets() else { return };
    let world = World::new(SEED);
    let grid = window(&a, CENTER, 256);
    let surface: Vec<bool> =
        a.materials.iter().map(|m| m.flags & mcassets::material::FLAG_QUADS_ONLY == 0).collect();
    let map = MapData::build(&grid, &surface);
    let cal = world.calibrate(&map, &a);
    let plain = world.horizon(CENTER, 1024, 4, &a, &cal);
    let mut field = world.horizon(CENTER, 1024, 4, &a, &cal);
    let water = a.material_for("water", &HashMap::new());
    let (before, after) = field.stitch(&map, &a, water, world.sea_level() as f32);
    assert!(after < before * 0.6, "seam went from {before} to {after} blocks");
    // The corner cell is far outside the reach of the correction.
    assert_eq!(field.height[0], plain.height[0]);
    assert_eq!(field.color[0], plain.color[0]);
}

/// `pregen --pumpkin` and `scenic` drive the generator differently -- bands kept
/// in step against one square -- and must still make the same world, including
/// where two bands meet. This one takes two.
#[test]
fn a_saved_world_bakes_to_the_window_generated_in_memory() {
    let Some(a) = assets() else { return };
    let root = std::env::temp_dir().join(format!("mcpumpkin-save-{}", std::process::id()));
    let written =
        World::new(SEED).save(&root, CENTER, 320, &|_| {}, &|| false).expect("generating");
    assert_eq!(written, World::save_chunks(320));

    let memory = window(&a, CENTER, 640);
    let (disk, stats) = mcbake::bake_window(&root, CENTER, 640, (-64, 320), &a).expect("baking");
    std::fs::remove_dir_all(&root).unwrap();
    assert_eq!((stats.chunks_failed, stats.chunks_partial), (0, 0));
    assert_eq!(disk.biomes, memory.biomes);
    let differ = disk.data.iter().zip(&memory.data).filter(|(p, q)| p != q).count();
    let share = differ as f64 / disk.data.len() as f64;
    eprintln!("{differ} voxels differ ({:.4}%)", share * 100.0);
    assert!(share < 0.001, "{:.3}% of the voxels differ", share * 100.0);
}

/// Two lists of what a block is by default, taken from the game separately: ours
/// from the server's report, theirs from Pumpkin's own extractor. A block missing
/// or changed after a version bump shows up here.
#[test]
fn default_states_agree_with_pumpkins() {
    let mut checked = 0;
    for (name, props) in mcanvil::defaults::all() {
        let block = pumpkin_data::Block::from_name(name).unwrap_or_else(|| panic!("no {name}"));
        let id = block.default_state.id;
        let theirs: std::collections::HashMap<String, String> = block
            .properties(id)
            .map(|p| p.to_props().into_iter().map(|p| (p.key().to_str().to_string(), p.value_str().to_string())).collect())
            .unwrap_or_default();
        assert_eq!(&theirs, props, "{name}");
        checked += 1;
    }
    assert!(checked > 800);
}
