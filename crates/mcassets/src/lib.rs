//! Compile the official client jar into the flat tables the renderer consumes.
//!
//! One call does the whole chain: find the user's own client jar, unpack the
//! ~5,300 files that matter, decode every block sprite, pack an atlas, walk every
//! blockstate through its model tree, and emit one material
//! record per distinct rendered state. Nothing downstream ever parses JSON.
//!
//! No Mojang byte is downloaded or redistributed. The jar is the one the player's
//! launcher installed, unpacked into a gitignored cache on this machine.

pub mod atlas;
pub mod biome;
pub mod jar;
pub mod entity;
pub mod geom;
pub mod glow;
pub mod material;
pub mod model;
pub mod sprite;

use anyhow::{Context, Result};
use atlas::{Atlas, MipStrategy};
use biome::Biomes;
use geom::GeomTable;
use material::{Body, Liquid, MaterialRecord};
use model::{BlockstateFile, ModelSet, ResolvedModel, Variant, VariantValue};
use rayon::prelude::*;
use serde::Deserialize;
use std::{
    collections::{BTreeSet, HashMap},
    path::{Path, PathBuf},
};

pub const DEFAULT_VERSION: &str = "26.4.1";

/// Air is material 0, so `id != 0` still means "something is there".
pub const AIR: u16 = 0;

#[derive(Deserialize, Default)]
struct McMeta {
    #[serde(default)]
    animation: Option<Animation>,
    #[serde(default)]
    texture: Option<TextureMeta>,
}

#[derive(Deserialize, Default)]
struct Animation {
    #[serde(default)]
    frames: Vec<serde_json::Value>,
}

#[derive(Deserialize, Default)]
struct TextureMeta {
    mipmap_strategy: Option<String>,
}

/// The variants of one block, plus which properties its keys are built from.
struct BlockEntry {
    /// In the order vanilla writes variant keys, which is alphabetical.
    key_props: Vec<String>,
    /// Value domain of each key property, for multipart blocks only. A queried
    /// value outside its domain collapses to [`model::ANY`], which is the state
    /// that was enumerated for it.
    domains: Vec<BTreeSet<String>>,
    variants: HashMap<String, u16>,
    fallback: u16,
}

pub struct Assets {
    pub version: String,
    pub atlas: Atlas,
    pub biomes: Biomes,
    pub materials: Vec<MaterialRecord>,
    /// Boxes, faces and rotations, shared by index across every material that
    /// arrives at the same geometry.
    pub geom: GeomTable,
    /// Alpha-weighted mean colour of each material's top face, for the map view
    /// and for debug shading. Free: it is the last mip of the atlas cell.
    pub avg_color: Vec<[f32; 3]>,
    blocks: HashMap<String, BlockEntry>,
    /// Water and lava by how many eighths of a block there are, from 1.
    levels: [[u16; 8]; 2],
    /// Per material, the one it becomes with water around it.
    logged: Vec<u16>,
    /// Per material that is larger than its block, what the blocks around it
    /// show of it.
    spills: HashMap<u16, Vec<([i32; 3], u16)>>,
    pub stats: CompileStats,
}

#[derive(Default, Debug)]
pub struct CompileStats {
    pub sprites: usize,
    pub sprites_solid: usize,
    pub sprites_cutout: usize,
    pub sprites_translucent: usize,
    pub animation_strips: usize,
    pub blockstates: usize,
    pub variants: usize,
    pub materials: usize,
    pub multipart: usize,
    pub unresolved_sprites: usize,
    pub elements: usize,
    pub faces: usize,
    pub rotations: usize,
    /// Materials the shader can take its one-read fast path on.
    pub full_cubes: usize,
}

fn parse_key(key: &str) -> Vec<(String, String)> {
    key.split(',')
        .filter(|s| !s.is_empty())
        .filter_map(|kv| kv.split_once('='))
        .map(|(k, v)| (k.to_string(), v.to_string()))
        .collect()
}

impl Assets {
    /// `cache` holds the unpacked tree. `client_jar` names the Minecraft client to
    /// unpack it from; without one the usual launcher folders are searched.
    pub fn load(cache: &Path, version: &str, client_jar: Option<&Path>, frame: u32) -> Result<Self> {
        let ex = jar::ensure_extracted(cache, version, client_jar)?;

        let tex_dir = ex.dir("assets/minecraft/textures/block");
        let mut stats = CompileStats::default();

        // --- sprites ---------------------------------------------------------
        let mut files: Vec<PathBuf> = std::fs::read_dir(&tex_dir)
            .with_context(|| format!("reading {}", tex_dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("png"))
            .collect();
        // Deterministic slot assignment across runs.
        files.sort();

        let mut loaded: Vec<(sprite::Sprite, MipStrategy)> = files
            .par_iter()
            .filter_map(|p| {
                let name = p.file_stem()?.to_str()?.to_string();
                let meta: McMeta = std::fs::read(p.with_extension("png.mcmeta"))
                    .ok()
                    .and_then(|b| serde_json::from_slice(&b).ok())
                    .unwrap_or_default();
                // `frames` remaps the strip, so animation frame N is not
                // necessarily row N of the image: `fire_0` starts at row 16.
                let row = meta
                    .animation
                    .as_ref()
                    .and_then(|a| a.frames.get(frame as usize))
                    .and_then(|v| {
                        v.as_u64().or_else(|| v.get("index").and_then(|i| i.as_u64()))
                    })
                    .map(|v| v as u32)
                    .unwrap_or(frame);
                let strat = match meta
                    .texture
                    .as_ref()
                    .and_then(|t| t.mipmap_strategy.as_deref())
                {
                    Some("dark_cutout") | Some("strict_cutout") => MipStrategy::KeepCoverage,
                    _ => MipStrategy::Mean,
                };
                match sprite::load(p, &name, row) {
                    Ok(s) => Some((s, strat)),
                    Err(e) => {
                        eprintln!("  sprite {name}: {e}");
                        None
                    }
                }
            })
            .collect();

        stats.sprites = loaded.len();
        stats.animation_strips = loaded.iter().filter(|(s, _)| s.frames > 1).count();
        let (s, c, t) = sprite::counts(loaded.iter().map(|(s, _)| s.alpha));
        let glows: Vec<_> =
            loaded.iter().filter_map(|(s, m)| Some((glow::glow_of(s)?, *m))).collect();
        loaded.extend(glows);
        let (drawn, cut) = entity::build(&ex.dir("assets/minecraft/textures/entity"));
        loaded.extend(cut);
        let atlas = Atlas::build(&loaded);
        stats.sprites_solid = s;
        stats.sprites_cutout = c;
        stats.sprites_translucent = t;
        drop(loaded);

        // --- biomes ----------------------------------------------------------
        let biomes = Biomes::load(
            &ex.dir("data/minecraft/worldgen/biome"),
            &ex.dir("assets/minecraft/textures/colormap"),
        )?;

        // --- blockstates -> materials ---------------------------------------
        let models = ModelSet::load(&ex.dir("assets/minecraft/models/block"))?;
        let bs_dir = ex.dir("assets/minecraft/blockstates");

        let mut bs_files: Vec<PathBuf> = std::fs::read_dir(&bs_dir)
            .with_context(|| format!("reading {}", bs_dir.display()))?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("json"))
            .collect();
        bs_files.sort();

        // Parsing and model resolution are the expensive half and are pure, so
        // they run in parallel; interning into the shared table is not.
        type Resolved = (
            String,
            Vec<String>,
            Vec<BTreeSet<String>>,
            Vec<(String, ResolvedModel, MaterialRecord)>,
            bool,
        );
        let resolved: Vec<Resolved> = bs_files
            .par_iter()
            .filter_map(|p| {
                let block = p.file_stem()?.to_str()?.to_string();
                let bytes = std::fs::read(p).ok()?;
                let f: BlockstateFile = match serde_json::from_slice(&bytes) {
                    Ok(f) => f,
                    Err(e) => {
                        eprintln!("  blockstate {block}: {e}");
                        return None;
                    }
                };

                if let Some(s) = drawn.get(&block) {
                    let recs = s
                        .models
                        .iter()
                        .filter(|(_, m)| !m.elements.is_empty())
                        .map(|(k, m)| (k.clone(), m.clone(), material::compile(&block, k, m, &atlas)))
                        .collect::<Vec<_>>();
                    if !recs.is_empty() {
                        return Some((block, s.props.clone(), Vec::new(), recs, false));
                    }
                }

                let multipart = f.variants.is_empty() && !f.multipart.is_empty();
                let (mut key_props, mut domains, mut keys) = if multipart {
                    model::multipart_states(&f.multipart)
                } else {
                    let mut keys: Vec<(String, Vec<Variant>)> = f
                        .variants
                        .iter()
                        .filter_map(|(k, v)| v.first().map(|v| (k.clone(), vec![v.clone()])))
                        .collect();
                    keys.sort_by(|a, b| a.0.cmp(&b.0));
                    let props = keys
                        .first()
                        .map(|(k, _)| parse_key(k).into_iter().map(|(k, _)| k).collect())
                        .unwrap_or_default();
                    (props, Vec::new(), keys)
                };
                if keys.is_empty() {
                    key_props.clear();
                    domains.clear();
                    keys.push((String::new(), Vec::new()));
                }

                let recs = keys
                    .iter()
                    .map(|(k, vs)| {
                        let mut r = models.resolve_all(vs);
                        fluid_override(&block, &mut r);
                        entity_stand_in(&mut r, &atlas);
                        let mut rec = material::compile(&block, k, &r, &atlas);
                        // Vanilla picks between a weighted list of rotations per
                        // position, which is the whole reason a stone floor does
                        // not read as one tile repeated.
                        if f.variants.get(k).is_some_and(VariantValue::rotates_at_random) {
                            rec.rand_turns = material::RAND_TURNS;
                        }
                        (k.clone(), r, rec)
                    })
                    .collect();
                Some((block, key_props, domains, recs, multipart))
            })
            .collect();

        // Interning is serial so the tables come out in the same order every
        // run, which is what makes a render reproducible from its provenance.
        let mut materials: Vec<MaterialRecord> = vec![MaterialRecord::default()];
        let mut geom = GeomTable::default();
        let mut dedup: HashMap<MaterialRecord, u16> = HashMap::new();
        let mut blocks: HashMap<String, BlockEntry> = HashMap::new();
        let mut spills: HashMap<u16, Vec<([i32; 3], u16)>> = HashMap::new();

        for (block, key_props, domains, recs, multipart) in resolved {
            stats.blockstates += 1;
            let reaching = drawn.contains_key(&block);
            if multipart {
                stats.multipart += 1;
            }
            let mut variants = HashMap::new();
            let mut fallback = AIR;
            for (k, model, mut rec) in recs {
                stats.variants += 1;
                let parts = if reaching { model.spills() } else { Vec::new() };
                if !parts.is_empty() {
                    rec.flags |= material::FLAG_SPILLS;
                }
                rec.geom = geom.add(&model.elements, &atlas);
                let id = match dedup.get(&rec) {
                    Some(id) => *id,
                    None => {
                        let id = materials.len() as u16;
                        if model
                            .elements
                            .iter()
                            .flat_map(|e| e.faces.iter().flatten())
                            .any(|f| atlas.slot(&f.sprite).is_none())
                        {
                            stats.unresolved_sprites += 1;
                        }
                        materials.push(rec.clone());
                        dedup.insert(rec, id);
                        id
                    }
                };
                if fallback == AIR {
                    fallback = id;
                }
                if !parts.is_empty() && !spills.contains_key(&id) {
                    let parts = parts.into_iter().map(|(at, m)| {
                        let mut part = material::compile(&block, &k, &m, &atlas);
                        part.flags |= material::FLAG_SPILLS;
                        part.geom = geom.add(&m.elements, &atlas);
                        materials.push(part);
                        (at, (materials.len() - 1) as u16)
                    });
                    let parts = parts.collect();
                    spills.insert(id, parts);
                }
                variants.insert(k, id);
            }
            blocks.insert(block, BlockEntry { key_props, domains, variants, fallback });
        }

        stats.materials = materials.len();
        stats.full_cubes = materials
            .iter()
            .filter(|m| m.flags & material::FLAG_FULL_CUBE != 0)
            .count();
        let (e, f, r) = geom.counts();
        (stats.elements, stats.faces, stats.rotations) = (e, f, r);

        let water = blocks.get("water").map_or(AIR, |b| b.fallback);
        let lava = blocks.get("lava").map_or(AIR, |b| b.fallback);
        let levels = [water, lava].map(|full| {
            std::array::from_fn(|k| {
                if k == 7 || full == AIR {
                    return full;
                }
                materials.push(MaterialRecord { amount: k as u8 + 1, ..materials[full as usize].clone() });
                (materials.len() - 1) as u16
            })
        });
        // The bake stores these ids in 15 bits, and their waterlogged copies
        // apart from them.
        anyhow::ensure!(materials.len() < 1 << 15, "more materials than ids to give them");
        let logged = waterlogged_twins(&mut materials, water);
        anyhow::ensure!(materials.len() <= u16::MAX as usize, "more materials than ids to give them");

        for (id, parts) in spills.clone() {
            spills.insert(logged[id as usize], parts);
        }

        let avg_color = materials.iter().map(|m| mean_color(&atlas, &geom, m)).collect();

        Ok(Self {
            version: version.to_string(),
            atlas,
            biomes,
            materials,
            geom,
            avg_color,
            blocks,
            levels,
            logged,
            spills,
            stats,
        })
    }

    /// Material id for one block state. Unknown blocks resolve to air.
    pub fn material_for(&self, name: &str, props: &HashMap<String, String>) -> u16 {
        let short = model::short_name(name);
        let id = match short {
            "water" | "flowing_water" => self.levels[0][eighths(props) - 1],
            "lava" | "flowing_lava" => self.levels[1][eighths(props) - 1],
            _ => self.dry_material_for(short, props),
        };
        // The blockstate files never mention `waterlogged`, because it changes
        // nothing about the model. The sea plants have no such property either:
        // Java puts water around every one of them.
        let wet = props.get("waterlogged").is_some_and(|v| v == "true")
            || matches!(short, "kelp" | "kelp_plant" | "seagrass" | "tall_seagrass");
        if wet { self.logged[id as usize] } else { id }
    }

    fn dry_material_for(&self, short: &str, props: &HashMap<String, String>) -> u16 {
        // Air has a blockstate and a model like any other block, so it would
        // otherwise resolve to a real material id. Everything downstream treats
        // a nonzero id as occupancy, and the whole sky would become solid.
        if matches!(short, "air" | "cave_air" | "void_air") {
            return AIR;
        }
        let Some(e) = self.blocks.get(short) else { return AIR };
        if e.key_props.is_empty() {
            return e.variants.get("").copied().unwrap_or(e.fallback);
        }
        let key = e
            .key_props
            .iter()
            .enumerate()
            .map(|(i, p)| {
                let v = props.get(p).map(String::as_str).unwrap_or("");
                // A multipart value no predicate tests for was enumerated once,
                // under `ANY`: `north=false` on a fence is one of those.
                let v = match e.domains.get(i) {
                    Some(d) if !d.contains(v) && d.contains(model::ANY) => model::ANY,
                    _ => v,
                };
                format!("{p}={v}")
            })
            .collect::<Vec<_>>()
            .join(",");
        e.variants.get(&key).copied().unwrap_or(e.fallback)
    }

    /// What a block shows in the ones around it: where, and as which material.
    pub fn spills(&self, id: u16) -> &[([i32; 3], u16)] {
        self.spills.get(&id).map_or(&[], Vec::as_slice)
    }

    /// The material `part` of a neighbour makes of a cell holding `here`, if
    /// there is room for it: in air, or in water, which then surrounds it.
    pub fn with_spill(&self, here: u16, part: u16) -> Option<u16> {
        match here {
            AIR => Some(part),
            w if self.levels[0].contains(&w) => Some(self.logged[part as usize]),
            _ => None,
        }
    }

    pub fn block_names(&self) -> impl Iterator<Item = &str> {
        self.blocks.keys().map(String::as_str)
    }

    /// Per-material "a ray that enters cannot leave", for the bake's shell test.
    pub fn occluders(&self) -> Vec<bool> {
        self.materials.iter().map(MaterialRecord::occludes).collect()
    }

    /// How each material fills its cell, for shaping the fluids and for the
    /// bake's asymmetric burial rule: water buries water (a lake's depths stay
    /// droppable) but buries nothing else (the floor has to be there when a
    /// refracted ray arrives).
    pub fn bodies(&self) -> Vec<Body> {
        self.materials.iter().map(MaterialRecord::body).collect()
    }

    /// What each material passes for when it is the top of its column seen from
    /// far off or above: itself, or air for a plant, whose blades would be a
    /// block of height noise each. A plant standing in water is the water's
    /// surface, not a hole down to the bed, and a stream is as much water as the
    /// lake it runs into.
    pub fn from_above(&self) -> Vec<u16> {
        (0..)
            .zip(&self.materials)
            .map(|(id, m)| match m.body() {
                Body { liquid: Some(Liquid::Water), pure: true, .. } => self.levels[0][7],
                Body { liquid: Some(Liquid::Lava), .. } => self.levels[1][7],
                _ if m.flags & material::FLAG_QUADS_ONLY != 0 => m.water,
                _ => id,
            })
            .collect()
    }

    /// Per-material emissive flag, for the bake's light-list scan.
    pub fn emissive_mask(&self) -> Vec<bool> {
        self.materials
            .iter()
            .map(|m| m.flags & material::FLAG_EMISSIVE != 0)
            .collect()
    }

    /// What multiplies a material's tinted faces under a biome, in linear light.
    ///
    /// The one way to get a tint outside the shader. They are written down in
    /// sRGB, as every colour in the game's files is, and multiplying one in
    /// without decoding it leaves whatever it was meant to darken far too pale.
    pub fn tint(&self, m: &MaterialRecord, biome: u16) -> [f32; 3] {
        let t = self.biomes.tint(biome);
        let c = match m.tint_source {
            material::TINT_GRASS => t.grass,
            material::TINT_FOLIAGE => t.foliage,
            material::TINT_DRY_FOLIAGE => t.dry_foliage,
            material::TINT_WATER => t.water,
            _ => return m.linear_const_tint(),
        };
        c.map(|v| srgb_to_linear((v * 255.0 + 0.5) as u8))
    }

    /// RGB power of one emitting voxel: the sprite's mean colour, the constant
    /// tint if the material carries one, and the same emission x 3.0 the shader
    /// applies to a directly-seen hit -- so a glowstone face and the light it
    /// throws are the same radiance seen two ways. Where only part of the art
    /// glows ([`glow`]) the hue is that part's: a berry throws orange light, not
    /// the green of the vine it hangs on. How much stays with the whole sprite,
    /// because vanilla's light levels are per block and a lamp drawn small on its
    /// sprite is no dimmer for it. Biome tint deliberately not
    /// applied: the list is baked once and biomes vary per cell.
    pub fn emitter_power(&self, id: u16) -> [f32; 3] {
        let m = &self.materials[id as usize];
        let c = self.glow_hue(m, self.avg_color[id as usize]);
        let t = m.linear_const_tint();
        let e = m.emission as f32 / 255.0 * 3.0;
        [c[0] * t[0] * e, c[1] * t[1] * e, c[2] * t[2] * e]
    }

    /// `avg` in the hue of the glowing part of a material's faces, just as bright.
    fn glow_hue(&self, m: &MaterialRecord, avg: [f32; 3]) -> [f32; 3] {
        let luma = |c: [f32; 3]| 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let mut sum = [0.0; 3];
        for e in self.geom.elements_of(&m.geom) {
            for f in (0..6).filter(|d| e.declares(*d)).filter_map(|d| self.geom.face(e.face_base, d)) {
                let c = slot_mean(&self.atlas, f.glow.unwrap_or(f.base) as u32);
                (0..3).for_each(|k| sum[k] += c[k]);
            }
        }
        let l = luma(sum);
        if l < 1e-4 {
            return avg;
        }
        sum.map(|v| v / l * luma(avg))
    }

    /// The whole model table as one buffer: fixed-stride material records, then
    /// elements, faces and rotations, every reference already an absolute word
    /// offset. One binding rather than four, and no lookup to follow a record.
    pub fn material_words(&self) -> Vec<u32> {
        let elems = (self.materials.len() * material::WORDS) as u32;
        let faces = elems + self.geom.elements.len() as u32;
        let rots = faces + self.geom.faces.len() as u32;
        let mut out = Vec::with_capacity(rots as usize + self.geom.rotations.len());
        for m in &self.materials {
            out.extend_from_slice(&m.to_words(elems, faces));
        }
        out.extend_from_slice(&self.geom.elements_at(faces, rots));
        out.extend_from_slice(&self.geom.faces);
        out.extend_from_slice(&self.geom.rotations);
        out
    }

    /// Per-biome tints, four `vec4<f32>` per biome: grass, foliage, dry, water.
    pub fn biome_tint_rows(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.biomes.tints.len() * 16);
        for t in &self.biomes.tints {
            for c in [t.grass, t.foliage, t.dry_foliage, t.water] {
                out.extend_from_slice(&[c[0], c[1], c[2], 1.0]);
            }
        }
        out
    }

    pub fn report(&self) {
        let s = &self.stats;
        eprintln!(
            ":: assets {}   {} sprites ({} solid / {} cutout / {} translucent, {} animated)",
            self.version,
            s.sprites,
            s.sprites_solid,
            s.sprites_cutout,
            s.sprites_translucent,
            s.animation_strips
        );
        eprintln!(
            ":: atlas {} page(s) x {} mips = {:.1} MiB   biomes {}",
            self.atlas.layers,
            atlas::MIPS,
            self.atlas.bytes() as f64 / (1024.0 * 1024.0),
            self.biomes.names.len()
        );
        eprintln!(
            ":: {} blockstates -> {} variants -> {} materials  ({} multipart)",
            s.blockstates, s.variants, s.materials, s.multipart
        );
        eprintln!(
            ":: geometry {} elements  {} faces  {} rotations  ({} full cubes, {:.2} MiB)",
            s.elements,
            s.faces,
            s.rotations,
            s.full_cubes,
            (self.geom.words() * 4) as f64 / (1024.0 * 1024.0),
        );
        if s.unresolved_sprites > 0 {
            eprintln!(
                ":: {} materials have a face with no sprite (renders magenta)",
                s.unresolved_sprites
            );
        }
    }
}

/// sRGB -> linear. The renderer works in linear and tonemaps once at the end.
pub fn srgb_to_linear(v: u8) -> f32 {
    let c = v as f32 / 255.0;
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn mean_color(atlas: &Atlas, geom: &GeomTable, m: &MaterialRecord) -> [f32; 3] {
    // The face a map or a light list wants is the one pointing at the sky, then
    // the south one, then any at all: lichen on a north wall draws just the one.
    let slot = [1, 3, 0, 2, 4, 5]
        .into_iter()
        .flat_map(|d| geom.elements_of(&m.geom).map(move |e| geom.face_slot(e.face_base, d)))
        .find(|s| *s != 0)
        .unwrap_or(0);
    slot_mean(atlas, slot as u32)
}

/// The last mip is one texel per cell -- an alpha-weighted mean of the whole
/// sprite, which is the average colour, already computed.
fn slot_mean(atlas: &Atlas, slot: u32) -> [f32; 3] {
    let last = atlas.levels.last().expect("atlas always has mip 0");
    let w = atlas::PAGE >> (atlas::MIPS - 1);
    let cell = atlas::CELL >> (atlas::MIPS - 1);
    let local = slot % atlas::CELLS_PER_PAGE;
    let (cx, cy) = ((local % atlas::CELLS_PER_ROW) * cell, (local / atlas::CELLS_PER_ROW) * cell);
    let layer = (slot / atlas::CELLS_PER_PAGE) as usize;
    let i = layer * (w * w * 4) as usize + ((cy * w + cx) * 4) as usize;
    if i + 3 >= last.len() {
        return [1.0, 0.0, 1.0];
    }
    [
        srgb_to_linear(last[i]),
        srgb_to_linear(last[i + 1]),
        srgb_to_linear(last[i + 2]),
    ]
}

/// Blocks that are a fluid and nothing else.
pub(crate) fn is_fluid(block: &str) -> bool {
    matches!(block, "water" | "flowing_water" | "bubble_column" | "lava" | "flowing_lava")
}

/// How much fluid a `level` stands for. It counts the steps away from a source,
/// and from 8 on the fluid is falling, which fills the block.
fn eighths(props: &HashMap<String, String>) -> usize {
    match props.get("level").and_then(|l| l.parse::<usize>().ok()) {
        Some(l @ 1..=7) => 8 - l,
        _ => 8,
    }
}

/// Append a copy of every material as it is when water fills the rest of its
/// cell, and return where each one's copy went.
///
/// Three kinds need none. Water stands for itself, a block that fills its cell
/// leaves no room for any, and one with nothing to draw -- a barrier, a light --
/// is just water.
fn waterlogged_twins(materials: &mut Vec<MaterialRecord>, water: u16) -> Vec<u16> {
    let dry = materials.len();
    (0..dry)
        .map(|id| {
            let m = &materials[id];
            if id == AIR as usize || m.occludes() || m.body().pure {
                return id as u16;
            }
            if m.is_empty() {
                return water;
            }
            let twin = m.waterlogged(water);
            materials.push(twin);
            (materials.len() - 1) as u16
        })
        .collect()
}

/// Fluids have no geometry in their models -- `water.json` is a particle texture
/// and nothing else, because Java renders fluids from code. Left alone they have
/// no elements at all and every ocean is a hole in the world.
fn fluid_override(block: &str, r: &mut ResolvedModel) {
    let still = match block {
        "water" | "flowing_water" | "bubble_column" => "water_still",
        "lava" | "flowing_lava" => "lava_still",
        _ => return,
    };
    let water = still == "water_still";
    // `water_still.png` is fully opaque art; Java blends it. Nothing in the
    // assets says so, so it is stated here.
    r.elements = vec![model::full_cube(still, water, water)];
}

/// A block that Java draws from code and [`entity`] does not know -- one newer
/// than it, or one whose sheet is missing -- has a model with no elements, and
/// would be a hole in the world. A cube of the particle sprite is the plausible
/// stand-in.
///
/// The atlas lookup is the guard, not a name list: `air` names its particle
/// `minecraft:missingno` and `barrier` names `item/barrier`, neither of which is
/// a block sprite. Falling back on the name alone makes air a solid cube and
/// fills the sky with terrain.
fn entity_stand_in(r: &mut ResolvedModel, atlas: &Atlas) {
    if !r.elements.is_empty() {
        return;
    }
    let Some(p) = r.particle.as_deref().filter(|p| atlas.slot(p).is_some()) else { return };
    r.elements = vec![model::full_cube(p, false, false)];
}

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_model() -> ResolvedModel {
        ResolvedModel::default()
    }

    #[test]
    fn variant_keys_split_into_property_pairs() {
        assert_eq!(
            parse_key("facing=east,half=bottom,shape=straight"),
            vec![
                ("facing".to_string(), "east".to_string()),
                ("half".to_string(), "bottom".to_string()),
                ("shape".to_string(), "straight".to_string())
            ]
        );
        assert!(parse_key("").is_empty());
        assert_eq!(parse_key("axis=y"), vec![("axis".to_string(), "y".to_string())]);
    }

    #[test]
    fn fluids_are_given_the_geometry_their_model_omits() {
        let face = |m: &ResolvedModel, d: usize| m.elements[0].faces[d].clone().unwrap();

        let mut water = empty_model();
        fluid_override("water", &mut water);
        assert!(water.is_full_cube());
        assert_eq!(face(&water, 1).sprite, "water_still");
        assert!(face(&water, 1).tinted, "water takes the biome water colour");

        let mut lava = empty_model();
        fluid_override("lava", &mut lava);
        assert_eq!(face(&lava, 0).sprite, "lava_still");
        assert!(!face(&lava, 0).tinted, "lava is not biome-tinted");

        let mut stone = empty_model();
        stone.elements = vec![model::full_cube("stone", false, false)];
        fluid_override("stone", &mut stone);
        assert_eq!(face(&stone, 0).sprite, "stone", "non-fluids are untouched");
    }

    /// A block whose model draws nothing still has to fill its cell, but only
    /// when the particle names something the atlas actually holds -- air names
    /// one that it does not, and a solid sky is the failure that follows.
    #[test]
    fn entity_drawn_blocks_stand_in_only_behind_a_real_sprite() {
        let mut chest = empty_model();
        chest.particle = Some("oak_planks".into());
        entity_stand_in(&mut chest, &Atlas::default());
        assert!(chest.elements.is_empty(), "an empty atlas holds no sprite to stand in");
    }
}
