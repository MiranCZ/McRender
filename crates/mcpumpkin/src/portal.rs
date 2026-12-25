//! The world-facing callbacks Pumpkin's feature placement asks of its host.
//!
//! Pumpkin's real implementation lives in the server crate and routes through
//! every block's own survival logic. That crate is the whole server, so this is
//! a reduced rule set covering what worldgen actually places through
//! `can_place_at`: vegetation patches, cacti, cane, lily pads and the
//! underwater flora. Answering `true` for everything, as Pumpkin's own benches
//! do, scatters flowers in mid-air: a random patch spreads its attempts three
//! blocks vertically and keeps whichever ones the host lets survive.

use pumpkin_data::{Block, BlockState, BlockStateId, Mirror, Rotation};
use pumpkin_util::math::position::BlockPos;
use pumpkin_world::{
    generation::proto_chunk::GenerationCache,
    world::{BlockAccessor, WorldPortalExt},
};

pub struct Portal;

fn short(block: &Block) -> &'static str {
    block.name.strip_prefix("minecraft:").unwrap_or(block.name)
}

/// Blocks `#minecraft:dirt` names, which is what ordinary plants accept.
fn is_dirt(name: &str) -> bool {
    matches!(
        name,
        "grass_block"
            | "dirt"
            | "coarse_dirt"
            | "podzol"
            | "rooted_dirt"
            | "mycelium"
            | "moss_block"
            | "pale_moss_block"
            | "mud"
            | "muddy_mangrove_roots"
            | "farmland"
    )
}

fn is_sand(name: &str) -> bool {
    matches!(name, "sand" | "red_sand" | "suspicious_sand")
}

fn is_flower(name: &str) -> bool {
    name.ends_with("_tulip")
        || matches!(
            name,
            "dandelion"
                | "poppy"
                | "blue_orchid"
                | "allium"
                | "azure_bluet"
                | "oxeye_daisy"
                | "cornflower"
                | "lily_of_the_valley"
                | "torchflower"
                | "sunflower"
                | "lilac"
                | "rose_bush"
                | "peony"
                | "pitcher_plant"
                | "open_eyeblossom"
                | "closed_eyeblossom"
                | "wildflowers"
                | "pink_petals"
                | "cactus_flower"
        )
}

/// Ground cover that needs dirt underneath, on top of the flowers.
fn needs_dirt(name: &str) -> bool {
    is_flower(name)
        || name.ends_with("_sapling")
        || matches!(
            name,
            "short_grass"
                | "tall_grass"
                | "fern"
                | "large_fern"
                | "sweet_berry_bush"
                | "bush"
                | "firefly_bush"
                | "red_shrub"
                | "leaf_litter"
                | "short_dry_grass"
                | "tall_dry_grass"
                | "pale_hanging_moss"
        )
}

fn underwater(name: &str) -> bool {
    name.contains("coral")
        || matches!(name, "seagrass" | "tall_seagrass" | "kelp" | "kelp_plant" | "sea_pickle")
}

impl WorldPortalExt for Portal {
    fn can_place_at(
        &self,
        block: &Block,
        state: &BlockState,
        acc: &dyn BlockAccessor,
        pos: &BlockPos,
    ) -> bool {
        let name = short(block);
        let below_pos = pos.down();
        let (below_block, below) = acc.get_block_and_state(&below_pos);
        let under = short(below_block);
        let water_here = short(acc.get_block(pos)) == "water";

        if underwater(name) {
            return water_here && (below.is_solid() || name == "kelp_plant" || under == "kelp");
        }
        match name {
            "lily_pad" => return under == "water" && !water_here,
            "cactus" => return is_sand(under) || under == "cactus",
            "dead_bush" => {
                return is_dirt(under) || is_sand(under) || under.ends_with("terracotta");
            }
            "sugar_cane" => {
                if under == "sugar_cane" {
                    return true;
                }
                if !(is_dirt(under) || is_sand(under)) {
                    return false;
                }
                // Cane grows only beside water at its base.
                return [(1, 0), (-1, 0), (0, 1), (0, -1)].iter().any(|&(dx, dz)| {
                    let p = BlockPos::new(below_pos.0.x + dx, below_pos.0.y, below_pos.0.z + dz);
                    short(acc.get_block(&p)) == "water"
                });
            }
            "brown_mushroom" | "red_mushroom" => return below.is_solid(),
            _ => {}
        }
        if water_here {
            return false;
        }
        if needs_dirt(name) {
            return is_dirt(under);
        }
        // Anything else that is not a full block of its own still has to stand
        // on something, which is the whole of what keeps a patch on the ground.
        state.is_solid() || below.is_solid()
    }

    fn mirror(&self, block: &Block, state_id: BlockStateId, mirror: Mirror) -> &'static BlockState {
        block.mirror(state_id, mirror)
    }

    fn rotate(&self, block: &Block, state_id: BlockStateId, rotation: Rotation) -> &'static BlockState {
        block.rotate(state_id, rotation)
    }

    fn spawn_mobs_for_chunk_generation(
        &self,
        _cache: &mut dyn GenerationCache,
        _biome: &'static pumpkin_data::chunk::Biome,
        _chunk_x: i32,
        _chunk_z: i32,
    ) {
    }
}
