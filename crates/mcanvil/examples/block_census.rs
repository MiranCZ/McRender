//! Count block types by how many section palettes they appear in, so the M0
//! material table is built from what actually shows up in terrain rather than
//! from guesswork.
//!
//!     cargo run --release -p mcanvil --example block_census -- worlds/alpha

use mcanvil::{
    chunk::section_index,
    paths::{region_dir, region_files, save_root, Dimension},
    region::Region,
};
use std::collections::HashMap;

fn main() -> anyhow::Result<()> {
    let save = std::env::args().nth(1).unwrap_or_else(|| "worlds/alpha".into());
    let world = save_root(std::path::Path::new(&save));
    let dir = region_dir(&world, Dimension::Overworld)
        .ok_or_else(|| anyhow::anyhow!("no region dir"))?;

    // Volume counts, and how often a block is the topmost solid in a column --
    // the second is what actually dominates a scenery shot.
    let mut volume: HashMap<String, u64> = HashMap::new();
    let mut surface: HashMap<String, u64> = HashMap::new();
    let mut chunks_done = 0usize;

    for (_, _, path) in region_files(&dir)? {
        let region = Region::open(&path)?;
        let (chunks, _) = region.chunks()?;
        for chunk in chunks {
            // Track the highest non-air block per column within this chunk.
            let mut top: [Option<(i32, String)>; 256] = std::array::from_fn(|_| None);

            for section in &chunk.sections {
                let Some(bs) = &section.block_states else { continue };
                if bs.is_uniform_air() {
                    continue;
                }
                let idx = bs.indices();
                let base_y = section.y as i32 * 16;
                for (i, &p) in idx.iter().enumerate() {
                    let entry = &bs.palette[p as usize];
                    if entry.is_air() {
                        continue;
                    }
                    *volume.entry(entry.name.clone()).or_default() += 1;

                    let y = base_y + (i >> 8) as i32;
                    let col = i & 0xff;
                    if top[col].as_ref().is_none_or(|(oy, _)| y > *oy) {
                        top[col] = Some((y, entry.name.clone()));
                    }
                }
            }
            for slot in top.into_iter().flatten() {
                *surface.entry(slot.1).or_default() += 1;
            }
            chunks_done += 1;
        }
    }

    let _ = section_index(0, 0, 0); // keep the helper exercised

    let mut vol: Vec<_> = volume.iter().collect();
    vol.sort_by_key(|(_, c)| std::cmp::Reverse(**c));
    let mut sur: Vec<_> = surface.iter().collect();
    sur.sort_by_key(|(_, c)| std::cmp::Reverse(**c));

    println!("chunks: {chunks_done}, distinct blocks: {}\n", volume.len());
    println!("=== by volume ===");
    for (name, count) in vol.iter().take(30) {
        println!("  {:40} {:>12}", name.strip_prefix("minecraft:").unwrap(), count);
    }
    println!("\n=== topmost solid in a column (what a scenery shot sees) ===");
    for (name, count) in sur.iter().take(30) {
        println!("  {:40} {:>12}", name.strip_prefix("minecraft:").unwrap(), count);
    }
    Ok(())
}
