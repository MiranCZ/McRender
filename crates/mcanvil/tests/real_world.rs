//! Ground-truth tests against locally generated worlds, `worlds/alpha` from 26.2
//! and, for what 26.4.1 changed, any that `mcrender pregen` made since.
//!
//! These lock in what `examples/dump_chunk` measured on real data, so a future
//! Minecraft version that changes the format fails here loudly rather than
//! producing plausible garbage. Skipped when no world has been generated --
//! `mcrender pregen 12345 512 worlds/alpha` creates one.

use mcanvil::{
    bits,
    chunk::Chunk,
    paths::{region_dir, region_files, Dimension},
    region::Region,
};
use std::path::{Path, PathBuf};

const EXPECTED_DATA_VERSION: i32 = 4903; // 26.2

fn world_root() -> Option<PathBuf> {
    // Tests run with CWD at the crate root.
    for candidate in ["../../worlds/alpha/world", "worlds/alpha/world"] {
        let p = Path::new(candidate);
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
    }
    None
}

/// The region containing spawn. Deliberately not "the first file": a pregenerated
/// area has a ragged edge whose outer regions hold only `structure_starts`
/// chunks, and r.-1.-1 in this world is entirely such an edge.
fn any_region() -> Option<(PathBuf, Region)> {
    let world = world_root()?;
    let dir = region_dir(&world, Dimension::Overworld)?;
    let files = region_files(&dir).ok()?;
    let (_, _, path) = files
        .iter()
        .find(|(x, z, _)| *x == 0 && *z == 0)
        .cloned()
        .or_else(|| files.first().cloned())?;
    let region = Region::open(&path).ok()?;
    Some((path, region))
}

/// The spawn region of one world per version a real server wrote.
fn regions_by_version() -> Vec<(i32, Region)> {
    let mut found = std::collections::BTreeMap::new();
    for dir in std::fs::read_dir("../../worlds").into_iter().flatten().flatten() {
        // Only what the server wrote is ground truth; `--pumpkin` is our own.
        let root = dir.path().join("world");
        if !dir.path().join("server.jar").is_file() {
            continue;
        }
        let Some(version) = mcanvil::level::read_level(&root).ok().and_then(|l| l.data_version)
        else {
            continue;
        };
        let Some(regions) = region_dir(&root, Dimension::Overworld) else { continue };
        if let Ok(region) = Region::open(&regions.join("r.0.0.mca")) {
            found.entry(version).or_insert(region);
        }
    }
    found.into_iter().collect()
}

/// What 26.4.1 changed without changing a single key's name, so that nothing but
/// a count can notice: `biomes` went from one entry per cell to one per block.
#[test]
fn every_versions_biomes_and_states_have_the_length_they_are_read_at() {
    for (version, region) in regions_by_version() {
        let (chunks, skipped) = region.chunks().expect("read region");
        assert!(!chunks.is_empty(), "{version}: no chunk parsed; {:?}", skipped.first());
        let mut mixed = 0;
        for section in chunks.iter().flat_map(|c| &c.sections) {
            if let Some(b) = section.block_states.as_ref().filter(|b| b.data.is_some()) {
                let want = bits::expected_longs(bits::block_bits(b.palette.len()), 4096);
                assert_eq!(b.data.as_ref().unwrap().len(), want, "{version}: block states");
            }
            if let Some(b) = section.biomes.as_ref().filter(|b| b.data.is_some()) {
                let want = bits::expected_longs(bits::biome_bits(b.palette.len()), b.side().pow(3));
                assert_eq!(b.data.as_ref().unwrap().len(), want, "{version}: biomes");
                mixed += 1;
            }
        }
        assert!(mixed > 0, "{version}: no section with two biomes in a whole region");
        eprintln!("DataVersion {version}: {} chunks, {mixed} mixed biome sections", chunks.len());
    }
}

/// 26.4.1 leaves out every property of a block in its default state. Whatever the
/// file spells out or leaves out, a block has to come back with all of them.
#[test]
fn no_block_is_read_without_its_properties() {
    for (version, region) in regions_by_version() {
        let (chunks, _) = region.chunks().expect("read region");
        let palettes = chunks.iter().flat_map(|c| &c.sections).filter_map(|s| s.block_states.as_ref());
        for state in palettes.flat_map(|b| &b.palette) {
            let want = mcanvil::defaults::of(&state.name).map_or(0, |p| p.len());
            assert_eq!(state.properties.len(), want, "{version}: {state:?}");
        }
    }
}

/// Every region in the save, for tests that need to reason about the edge.
fn all_regions() -> Vec<(i32, i32, PathBuf)> {
    let Some(world) = world_root() else { return vec![] };
    let Some(dir) = region_dir(&world, Dimension::Overworld) else { return vec![] };
    region_files(&dir).unwrap_or_default()
}

macro_rules! world_or_skip {
    () => {
        match any_region() {
            Some(v) => v,
            None => {
                eprintln!("skipping: no generated world (run `mcrender pregen`)");
                return;
            }
        }
    };
}

#[test]
fn regions_live_under_the_modern_dimensions_path() {
    let Some(world) = world_root() else { return };
    let dir = region_dir(&world, Dimension::Overworld).expect("overworld region dir");
    assert!(
        dir.ends_with("dimensions/minecraft/overworld/region"),
        "26.1+ moved regions here, got {}",
        dir.display()
    );
}

#[test]
fn chunks_decompress_and_parse() {
    let (path, region) = world_or_skip!();
    let present = region.present().expect("chunk table");
    assert!(!present.is_empty(), "{} has no chunks", path.display());

    let (x, z) = present[present.len() / 2];
    let chunk: Chunk = region.read_chunk(x, z).expect("chunk should parse");

    assert_eq!(chunk.data_version, EXPECTED_DATA_VERSION);
    assert_eq!(chunk.status, "minecraft:full");
    assert_eq!(chunk.y_pos, -4, "world floor should be y=-64");
    assert!(!chunk.sections.is_empty());
}

/// The single most valuable assertion here: it validates `bits.rs` against real
/// data across every section of a real chunk. A wrong bit width still produces
/// a self-consistent-looking result, so only the long count catches it.
#[test]
fn palette_bit_widths_match_real_long_counts() {
    let (_, region) = world_or_skip!();
    let (chunks, skipped) = region.chunks().expect("read region");
    assert!(!chunks.is_empty(), "no chunks parsed; skipped {}", skipped.len());

    let mut checked = 0;
    let mut no_data_sections = 0;
    for chunk in chunks.iter().take(64) {
        for section in &chunk.sections {
            let Some(bs) = &section.block_states else { continue };
            let bits = bits::block_bits(bs.palette.len());
            match &bs.data {
                None => {
                    // A single-entry palette ships no data array at all.
                    assert_eq!(
                        bs.palette.len(),
                        1,
                        "only single-entry palettes may omit `data`"
                    );
                    assert_eq!(bits, 0);
                    no_data_sections += 1;
                }
                Some(data) => {
                    assert_eq!(
                        data.len(),
                        bits::expected_longs(bits, 4096),
                        "palette of {} => {} bits, expected {} longs but found {}",
                        bs.palette.len(),
                        bits,
                        bits::expected_longs(bits, 4096),
                        data.len()
                    );
                    assert_eq!(bs.indices().len(), 4096);
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 0, "no populated sections found");
    assert!(no_data_sections > 0, "expected some all-air sections");
    eprintln!("verified {checked} packed sections, {no_data_sections} single-entry");
}

/// The wiki claims these are compounds with a `Name` key. They are not.
#[test]
fn biome_palette_entries_are_plain_strings() {
    let (_, region) = world_or_skip!();
    let (chunks, _) = region.chunks().expect("read region");

    let mut seen = 0;
    for chunk in chunks.iter().take(16) {
        for section in &chunk.sections {
            let Some(biomes) = &section.biomes else { continue };
            for name in &biomes.palette {
                assert!(
                    name.starts_with("minecraft:"),
                    "biome palette entry should be a namespaced string, got {name:?}"
                );
                seen += 1;
            }
            assert_eq!(biomes.indices().len(), 64);
        }
    }
    assert!(seen > 0, "no biome palettes found");
}

/// Heightmaps use the same no-straddle packing at 9 bits over 256 columns,
/// which lands on 37 longs rather than the 36 a naive bit-count would predict.
#[test]
fn heightmaps_are_the_four_a_survey_can_rely_on() {
    let (_, region) = world_or_skip!();
    let present = region.present().unwrap();
    let (x, z) = present[0];
    let chunk = region.read_chunk(x, z).expect("chunk");

    // A whole-save survey reads these instead of block data, which is what makes
    // it affordable. `MOTION_BLOCKING` minus `OCEAN_FLOOR` is how it tells water
    // from land without a palette: the first stops at a fluid surface, the second
    // ignores fluids entirely. If a version stops writing either, the survey
    // silently reports a world with no water, so the set is pinned here.
    let mut names: Vec<&str> = chunk.heightmaps.keys().map(String::as_str).collect();
    names.sort();
    assert_eq!(
        names,
        ["MOTION_BLOCKING", "MOTION_BLOCKING_NO_LEAVES", "OCEAN_FLOOR", "WORLD_SURFACE"],
        "the heightmap set changed"
    );
}

#[test]
fn heightmaps_use_nine_bit_packing() {
    let (_, region) = world_or_skip!();
    let present = region.present().unwrap();
    let (x, z) = present[0];
    let chunk = region.read_chunk(x, z).expect("chunk");

    assert!(chunk.heightmaps.contains_key("WORLD_SURFACE"));
    for (name, data) in &chunk.heightmaps {
        assert_eq!(
            data.len(),
            bits::expected_longs(9, 256),
            "heightmap {name} should be 37 longs"
        );
    }
}

/// A pregenerated area has a ragged edge: outer regions contain chunks stalled
/// at `structure_starts`. Those must be skipped, not treated as an error and not
/// baked as if they were terrain.
#[test]
fn ragged_pregen_edge_is_skipped_not_fatal() {
    let regions = all_regions();
    if regions.is_empty() {
        eprintln!("skipping: no generated world");
        return;
    }

    let mut full = 0usize;
    let mut not_full = 0usize;
    let mut failed = 0usize;
    for (_, _, path) in &regions {
        let Ok(region) = Region::open(path) else { continue };
        let Ok((chunks, skipped)) = region.chunks() else { continue };
        full += chunks.len();
        for (_, why) in skipped {
            match why {
                mcanvil::region::Skipped::NotFull(_) => not_full += 1,
                mcanvil::region::Skipped::Failed(e) => {
                    failed += 1;
                    eprintln!("unexpected parse failure: {e:#}");
                }
                mcanvil::region::Skipped::Absent => {}
            }
        }
    }

    eprintln!("{} regions: {full} full, {not_full} partial, {failed} failed", regions.len());
    assert!(full > 0, "no fully-generated chunks anywhere");
    assert!(not_full > 0, "expected a ragged edge of partial chunks");
    // Partial chunks are expected; genuine parse errors are not.
    assert_eq!(failed, 0, "chunks failed to parse");
}

#[test]
fn known_blocks_appear_with_properties_intact() {
    let (_, region) = world_or_skip!();
    let (chunks, _) = region.chunks().expect("read region");

    let mut saw_bedrock = false;
    let mut saw_properties = false;
    for chunk in chunks.iter().take(32) {
        for section in &chunk.sections {
            let Some(bs) = &section.block_states else { continue };
            for entry in &bs.palette {
                if entry.name == "minecraft:bedrock" {
                    saw_bedrock = true;
                }
                if !entry.properties.is_empty() {
                    saw_properties = true;
                }
            }
        }
    }
    assert!(saw_bedrock, "a full region should contain bedrock");
    // fastanvil's convenience types would have discarded these entirely.
    assert!(saw_properties, "block properties must survive deserialization");
}

/// `level.dat` is where a save says which Minecraft owns it, which is the number
/// worth showing before someone bakes a world against mismatched asset tables.
/// A chunk's own `DataVersion` answers a different question -- when that chunk
/// was last written -- and a world played across an update carries several.
#[test]
fn level_dat_names_the_save_and_its_data_version() {
    let Some(root) = world_root() else {
        eprintln!("skipping: no generated world (run `mcrender pregen`)");
        return;
    };
    let level = mcanvil::level::read_level(&root).expect("reading level.dat");

    assert_eq!(
        level.data_version,
        Some(EXPECTED_DATA_VERSION),
        "level.dat disagrees with the chunks about which version wrote this save"
    );
    // `pregen` sets `level-name=world`, so this is not merely non-empty.
    assert_eq!(level.name.as_deref(), Some("world"));
}
