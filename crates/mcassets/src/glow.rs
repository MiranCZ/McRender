//! Which texels of a glowing block's art are the part that glows.
//!
//! Vanilla lights a whole block evenly and leaves it at that, and nothing in the
//! assets says that the berries on a cave vine shine and its leaves do not. Taken
//! at its word, every texel of a lantern is a lamp: iron, chain and all, which by
//! day passes for a bright texture and in a dark cave is a white cut-out.
//!
//! The art does say it, in colour. Flames, glass and berries are the brightest
//! things on their sprites by a wide margin, and sculk glows in the one hue
//! nothing else on it has. So a sprite named here gets a second one holding only
//! the light it gives off. One that is not -- lava, glowstone, fire -- glows all
//! over, which for those is right.

use crate::sprite::Sprite;

/// How the glowing texels of a sprite are told from the rest.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Rule {
    /// By brightness: none of a texel below the first value, all of it above the
    /// second. A mid grey is stone or iron however bright, and never counts. What
    /// does not glow keeps [`SPILL`].
    Bright(f32, f32),
    /// The cyan of sculk.
    Cyan,
    /// All of it faintly, and the pale specks in full.
    Lichen,
    /// The dark side of something that glows elsewhere.
    None,
}

/// What the rest of a lamp gives off, standing in for its own light falling on it.
/// The light list has a lamp as a point inside the block, which can light
/// everything around it but not the frame it hangs in.
const SPILL: f32 = 0.002;

fn rule(name: &str) -> Option<Rule> {
    let has = |keys: &[&str]| keys.iter().any(|k| name.contains(k));
    // First match wins, so an exception sits above what it is an exception to.
    Some(match name {
        "sea_lantern" => return None,
        "obsidian" | "glass" | "pumpkin_side" | "pumpkin_top" | "furnace_side" | "furnace_top"
        | "smoker_side" | "smoker_top" | "smoker_bottom" | "blast_furnace_side"
        | "blast_furnace_top" => Rule::None,
        "glow_lichen" => Rule::Lichen,
        "jack_o_lantern" => Rule::Bright(0.90, 0.98),
        "magma" => Rule::Bright(0.50, 0.80),
        // Copper fittings are as bright as the edge of the flame.
        _ if name.contains("copper_lantern") => Rule::Bright(0.80, 0.92),
        _ if has(&["crying_obsidian", "respawn_anchor"]) => Rule::Bright(0.45, 0.85),
        _ if has(&["sculk_sensor", "sculk_catalyst", "sculk_shrieker"]) => Rule::Cyan,
        _ if has(&[
            "lantern", "torch", "furnace_front", "smoker_front", "campfire_log", "redstone_lamp",
            "copper_bulb", "candle", "cave_vines", "sea_pickle", "enchanting_table", "brewing_stand",
        ]) =>
        {
            Rule::Bright(0.65, 0.85)
        }
        _ => return None,
    })
}

fn smoothstep(lo: f32, hi: f32, v: f32) -> f32 {
    let t = ((v - lo) / (hi - lo)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// What share of a texel's own colour it gives off.
fn share(rule: Rule, rgb: [u8; 3]) -> f32 {
    let [r, g, b] = rgb.map(|v| v as f32 / 255.0);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    match rule {
        Rule::Bright(..) if max < 0.9 && max - min < 0.1 => SPILL,
        Rule::Bright(lo, hi) => SPILL + (1.0 - SPILL) * smoothstep(lo, hi, max),
        Rule::Cyan => smoothstep(0.35, 0.6, b - r),
        Rule::Lichen => 0.25 + 0.75 * smoothstep(0.53, 0.66, max),
        Rule::None => 0.0,
    }
}

/// The name a sprite's glow goes by in the atlas.
pub fn name_of(sprite: &str) -> String {
    format!("{sprite}.glow")
}

/// The light a sprite gives off, as a sprite: near black where it gives none. `None`
/// for one that glows all over, or not at all.
pub fn glow_of(s: &Sprite) -> Option<Sprite> {
    let rule = rule(&s.name)?;
    let mut rgba = s.rgba.clone();
    for px in rgba.chunks_exact_mut(4) {
        // The atlas is sRGB and the share is of light, hence the exponent.
        let k = share(rule, [px[0], px[1], px[2]]).powf(1.0 / 2.2);
        px[..3].iter_mut().for_each(|c| *c = (*c as f32 * k).round() as u8);
    }
    Some(Sprite { name: name_of(&s.name), size: s.size, rgba, alpha: s.alpha, frames: s.frames })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lit(sprite: &str, rgb: u32) -> f32 {
        let rgb = [rgb >> 16, rgb >> 8, rgb].map(|v| v as u8);
        share(rule(sprite).expect("has a rule"), rgb)
    }

    /// Colours read off the 26.2 art.
    #[test]
    fn the_light_glows_and_its_fittings_do_not() {
        for (sprite, on, off) in [
            ("cave_vines_lit", 0xeb8931, 0x6c8031),
            ("lantern", 0xf9c966, 0x495065),
            ("soul_lantern", 0x6dedf1, 0x495065),
            ("copper_lantern", 0x99eb99, 0xa75a40),
            ("oxidized_copper_lantern", 0x99eb99, 0x4c9484),
            ("torch", 0xffd800, 0x9f7f50),
            ("furnace_front_on", 0xff8f00, 0xc5c5c5),
            ("jack_o_lantern", 0xfeffa1, 0xe3901d),
            ("sculk_catalyst_side", 0x29dfeb, 0xd1d6b6),
            ("sculk_shrieker_side", 0x29dfeb, 0xbbc39b),
            ("sea_pickle", 0xd8ffd6, 0x6c722a),
        ] {
            assert!(lit(sprite, on) > 0.9, "{sprite} {on:06x}");
            assert!(lit(sprite, off) < 0.1, "{sprite} {off:06x}");
        }
        // Lichen is dim all over, with brighter specks.
        assert!(lit("glow_lichen", 0xaeaf8c) > 0.9);
        assert!((0.2..0.4).contains(&lit("glow_lichen", 0x63756e)));
    }

    #[test]
    fn what_glows_all_over_is_left_alone() {
        for s in ["lava_still", "glowstone", "sea_lantern", "shroomlight", "fire_0", "stone"] {
            assert_eq!(rule(s), None, "{s}");
        }
    }

    #[test]
    fn a_glow_keeps_the_outline_and_darkens_the_rest() {
        let s = Sprite {
            name: "torch".into(),
            size: 2,
            rgba: vec![255, 216, 0, 255, 109, 87, 54, 255, 0, 0, 0, 0, 0, 0, 0, 0],
            alpha: crate::sprite::Alpha::Cutout,
            frames: 1,
        };
        let g = glow_of(&s).unwrap();
        assert_eq!(g.name, "torch.glow");
        assert_eq!(&g.rgba[..4], &[255, 216, 0, 255]);
        assert!(g.rgba[4..7].iter().all(|c| *c < 30), "the stick: {:?}", &g.rgba[4..7]);
        assert_eq!(g.rgba[7], 255, "and still there");
        assert_eq!(g.rgba[11], 0);
    }
}
