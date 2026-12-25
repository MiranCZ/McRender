//! Compile the asset tables and report what came out, so the numbers can be
//! checked against the jar rather than assumed.
//!
//!     cargo run --release -p mcassets --example compile -- [--client-jar 26.4.1.jar]

use anyhow::Result;
use mcassets::{material, Assets};
use std::collections::HashMap;

fn props(pairs: &[(&str, &str)]) -> HashMap<String, String> {
    pairs.iter().map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn tint_name(t: u32) -> &'static str {
    match t {
        material::TINT_NONE => "none",
        material::TINT_GRASS => "grass",
        material::TINT_FOLIAGE => "foliage",
        material::TINT_WATER => "water",
        material::TINT_DRY_FOLIAGE => "dry",
        material::TINT_CONST => "const",
        _ => "?",
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mut client_jar = None;
    while let Some(a) = args.next() {
        if a == "--client-jar" {
            client_jar = args.next();
        }
    }

    let t = std::time::Instant::now();
    let assets = Assets::load(
        std::path::Path::new("assets/generated"),
        mcassets::DEFAULT_VERSION,
        client_jar.as_deref().map(std::path::Path::new),
        0,
    )?;
    eprintln!(":: compiled in {:.2}s", t.elapsed().as_secs_f32());
    assets.report();

    println!("\n--- spot checks ---");
    let checks: &[(&str, &[(&str, &str)])] = &[
        ("minecraft:stone", &[]),
        ("minecraft:grass_block", &[("snowy", "false")]),
        ("minecraft:oak_log", &[("axis", "y")]),
        ("minecraft:oak_log", &[("axis", "x")]),
        ("minecraft:oak_leaves", &[]),
        ("minecraft:spruce_leaves", &[]),
        ("minecraft:azalea_leaves", &[]),
        ("minecraft:short_grass", &[]),
        ("minecraft:snow", &[("layers", "3")]),
        ("minecraft:oak_slab", &[("type", "top")]),
        ("minecraft:oak_stairs", &[("facing", "east"), ("half", "bottom"), ("shape", "straight")]),
        ("minecraft:water", &[]),
        ("minecraft:lava", &[]),
        ("minecraft:cactus", &[]),
        ("minecraft:glass", &[]),
        ("minecraft:glowstone", &[]),
    ];
    let sprite = |s: u16| assets.atlas.meta.get(s as usize).map_or("-", |m| m.name.as_str());
    for (name, p) in checks {
        let id = assets.material_for(name, &props(p));
        let m = &assets.materials[id as usize];
        println!(
            "{:<22}{:<28} id {:>5}  {} element(s)  tint {:<8} alpha {}{}{}",
            name.trim_start_matches("minecraft:"),
            p.iter().map(|(k, v)| format!("{k}={v}")).collect::<Vec<_>>().join(","),
            id,
            m.geom.elem_count,
            tint_name(m.tint_source),
            m.alpha,
            if m.flags & material::FLAG_FULL_CUBE != 0 { "  full-cube" } else { "" },
            if m.rand_turns > 0 { "  random-turn" } else { "" },
        );
        for e in assets.geom.elements_of(&m.geom) {
            let turn = match e.rot {
                Some(r) => format!(" rot {r}"),
                None => String::new(),
            };
            println!("    {:?} -> {:?}{}", e.from, e.to, turn);
            for (d, dir) in mcassets::model::DIRS.iter().enumerate() {
                let Some(f) = assets.geom.face(e.face_base, d) else { continue };
                println!(
                    "      {dir:<6} {:<26} uv {:?}{}{}{}",
                    sprite(f.base),
                    f.uv,
                    if f.uv_rot > 0 { format!(" rot{}", f.uv_rot) } else { String::new() },
                    if f.tinted { " tinted" } else { "" },
                    match f.overlay {
                        0 => String::new(),
                        o => format!("  over {}", sprite(o)),
                    },
                );
            }
        }
    }

    // A block with no elements draws nothing at all, so it is the one outcome
    // worth enumerating rather than counting.
    println!("\n--- blocks that would render as nothing ---");
    let mut invisible: Vec<&str> = assets
        .block_names()
        .filter(|b| assets.materials[assets.material_for(b, &HashMap::new()) as usize].is_empty())
        .collect();
    invisible.sort();
    println!("  {} blocks: {}", invisible.len(), invisible.join(" "));

    println!("\n--- biome tints ---");
    for b in ["plains", "swamp", "dark_forest", "badlands", "jungle", "snowy_plains", "desert"] {
        if let Some(id) = assets.biomes.id(b) {
            let t = assets.biomes.tint(id);
            let hex = |c: [f32; 3]| {
                format!(
                    "#{:02x}{:02x}{:02x}",
                    (c[0] * 255.0) as u8,
                    (c[1] * 255.0) as u8,
                    (c[2] * 255.0) as u8
                )
            };
            println!(
                "  {b:<14} grass {}  foliage {}  water {}",
                hex(t.grass),
                hex(t.foliage),
                hex(t.water)
            );
        }
    }
    Ok(())
}
