//! Dump the real NBT shape of a chunk, so the structs are written against
//! ground truth rather than against the wiki (whose chunk-format page carries a
//! live incompleteness banner and is known to be wrong about the biome palette).
//!
//!     cargo run -p mcanvil --example dump_chunk -- worlds/alpha

use fastnbt::Value;
use mcanvil::paths::{region_dir, region_files, save_root, Dimension};
use std::{collections::BTreeMap, path::PathBuf};

fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Byte(_) => "Byte",
        Value::Short(_) => "Short",
        Value::Int(_) => "Int",
        Value::Long(_) => "Long",
        Value::Float(_) => "Float",
        Value::Double(_) => "Double",
        Value::String(_) => "String",
        Value::ByteArray(_) => "ByteArray",
        Value::IntArray(_) => "IntArray",
        Value::LongArray(_) => "LongArray",
        Value::List(_) => "List",
        Value::Compound(_) => "Compound",
    }
}

fn summary(v: &Value) -> String {
    match v {
        Value::Byte(x) => format!("{x}"),
        Value::Short(x) => format!("{x}"),
        Value::Int(x) => format!("{x}"),
        Value::Long(x) => format!("{x}"),
        Value::Float(x) => format!("{x}"),
        Value::Double(x) => format!("{x}"),
        Value::String(s) => format!("{s:?}"),
        Value::ByteArray(a) => format!("[{} bytes]", a.len()),
        Value::IntArray(a) => format!("[{} ints]", a.len()),
        Value::LongArray(a) => format!("[{} longs]", a.len()),
        Value::List(l) => format!(
            "[{} x {}]",
            l.len(),
            l.first().map(type_name).unwrap_or("?")
        ),
        Value::Compound(c) => format!("{{{} keys}}", c.len()),
    }
}

fn walk(v: &Value, depth: usize, max_depth: usize, prefix: &str) {
    let pad = "  ".repeat(depth);
    match v {
        Value::Compound(map) if depth < max_depth => {
            println!("{pad}{prefix}Compound {{");
            for (k, val) in map {
                walk(val, depth + 1, max_depth, &format!("{k}: "));
            }
            println!("{pad}}}");
        }
        Value::List(items) if depth < max_depth && !items.is_empty() => {
            println!("{pad}{prefix}List[{}] of {} {{", items.len(), type_name(&items[0]));
            // One representative element is enough to learn the shape.
            walk(&items[0], depth + 1, max_depth, "[0]: ");
            println!("{pad}}}");
        }
        other => println!("{pad}{prefix}{} = {}", type_name(other), summary(other)),
    }
}

fn main() -> anyhow::Result<()> {
    let save: PathBuf = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "worlds/alpha".into())
        .into();
    let world = save_root(&save);

    let dir = region_dir(&world, Dimension::Overworld)
        .ok_or_else(|| anyhow::anyhow!("no overworld region dir under {}", world.display()))?;
    println!("region dir: {}", dir.display());

    let files = region_files(&dir)?;
    println!("region files: {}", files.len());
    let (rx, rz, path) = files
        .iter()
        .find(|(x, z, _)| *x == 0 && *z == 0)
        .or_else(|| files.first())
        .ok_or_else(|| anyhow::anyhow!("no region files"))?;
    println!("reading r.{rx}.{rz}.mca\n");

    let bytes = std::fs::read(path)?;
    let mut reader = mca::RegionReader::new(&bytes)?;
    let generated = reader.generated_chunks()?;
    println!("generated chunks in region: {}", generated.len());

    let (cx, cz) = generated[generated.len() / 2];
    let scheme = reader
        .chunk_data(cx, cz)?
        .ok_or_else(|| anyhow::anyhow!("chunk ({cx},{cz}) absent"))?
        .compression;
    println!("chunk ({cx},{cz}) compression = {scheme:?}");

    // `chunk` decompresses into the reader's internal buffer, dispatching on the
    // per-chunk scheme byte rather than assuming one codec for the whole file.
    let nbt = reader
        .chunk(cx, cz)?
        .ok_or_else(|| anyhow::anyhow!("chunk ({cx},{cz}) absent"))?
        .to_vec();
    println!("decompressed {} bytes\n", nbt.len());

    let root: BTreeMap<String, Value> = fastnbt::from_bytes(&nbt)?;

    println!("=== top-level keys ===");
    for (k, v) in &root {
        println!("  {:24} {:10} {}", k, type_name(v), summary(v));
    }

    // The fields the bake actually depends on.
    println!("\n=== sections[] shape ===");
    if let Some(Value::List(sections)) = root.get("sections") {
        println!("section count: {}", sections.len());
        // Pick a section that actually has blocks, not a light-only one.
        let with_blocks = sections.iter().find(|s| {
            matches!(s, Value::Compound(c) if c.contains_key("block_states"))
        });
        match with_blocks {
            Some(s) => walk(s, 0, 5, "section: "),
            None => println!("  !! no section has block_states"),
        }

        println!("\n=== per-section summary ===");
        for s in sections {
            let Value::Compound(c) = s else { continue };
            let y = c.get("Y").map(summary).unwrap_or("?".into());
            let bs = c.get("block_states").map(|b| {
                if let Value::Compound(m) = b {
                    let n = match m.get("palette") {
                        Some(Value::List(p)) => p.len(),
                        _ => 0,
                    };
                    let d = match m.get("data") {
                        Some(Value::LongArray(a)) => format!("{} longs", a.len()),
                        _ => "NO data".into(),
                    };
                    format!("palette {n}, {d}")
                } else {
                    "?".into()
                }
            });
            println!(
                "  Y={y:>4}  blocks: {:32}  sky:{} block:{}",
                bs.unwrap_or_else(|| "(none)".into()),
                c.contains_key("SkyLight"),
                c.contains_key("BlockLight"),
            );
        }
    }

    println!("\n=== biomes container (wiki claims compounds; check!) ===");
    if let Some(Value::List(sections)) = root.get("sections") {
        for s in sections {
            let Value::Compound(c) = s else { continue };
            let Some(Value::Compound(b)) = c.get("biomes") else { continue };
            if let Some(Value::List(p)) = b.get("palette") {
                println!(
                    "  palette entries are {} -- first: {}",
                    p.first().map(type_name).unwrap_or("?"),
                    p.first().map(summary).unwrap_or("?".into())
                );
                break;
            }
        }
    }

    println!("\n=== Heightmaps ===");
    if let Some(Value::Compound(hm)) = root.get("Heightmaps") {
        for (k, v) in hm {
            println!("  {:24} {}", k, summary(v));
        }
    }

    // Decoded, not just described. Which heightmaps a save actually writes and
    // what each one means is the difference between a whole-save survey that can
    // tell water from forest and one that guesses -- and the community wiki has
    // already been wrong once about this file, so it is measured here instead.
    //
    // Values are 9-bit counts of blocks *above* the world floor, so the world y
    // is `value + yPos * 16`.
    println!("\n=== Heightmaps, decoded (y at four sample columns) ===");
    let chunk: mcanvil::chunk::Chunk = fastnbt::from_bytes(&nbt)?;
    let floor = chunk.min_y();
    let mut names: Vec<&String> = chunk.heightmaps.keys().collect();
    names.sort();
    println!("  {:28} {:>6} {:>6} {:>6} {:>6}   {:>5} {:>5}", "", "(0,0)", "(4,4)", "(8,8)", "(12,12)", "min", "max");
    for name in names {
        let packed = &chunk.heightmaps[name];
        let vals = mcanvil::bits::unpack(packed, 9, 256);
        let y = |x: usize, z: usize| vals[z * 16 + x] as i32 + floor;
        let (lo, hi) = vals
            .iter()
            .fold((i32::MAX, i32::MIN), |(lo, hi), &v| {
                let y = v as i32 + floor;
                (lo.min(y), hi.max(y))
            });
        println!(
            "  {name:28} {:>6} {:>6} {:>6} {:>6}   {lo:>5} {hi:>5}",
            y(0, 0),
            y(4, 4),
            y(8, 8),
            y(12, 12),
        );
    }
    println!(
        "\n  A column is under water where OCEAN_FLOOR sits below MOTION_BLOCKING:\n  \
         MOTION_BLOCKING stops at the fluid surface, OCEAN_FLOOR ignores fluids.\n  \
         WORLD_SURFACE also stops at leaves, so it cannot tell an ocean from a canopy."
    );

    Ok(())
}
