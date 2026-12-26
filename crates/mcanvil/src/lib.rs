//! Reading Minecraft Anvil saves into full-fidelity chunk data.
//!
//! Deliberately does not use `fastanvil`'s `Chunk`/`Block`/`Section`/`Biome`
//! convenience types: they drop the entire `Properties` map, explicitly filter
//! out `waterlogged` and `powered`, never deserialize light data, silently map
//! unknown biomes to a zero-climate `Unknown`, and panic on arithmetic overflow
//! in debug builds for any Y inside a light-only section. The library's own
//! documentation recommends writing your own structs, which is what this is.
//!
//! The structs in [`chunk`] were written against a real 26.2 chunk
//! (DataVersion 4903) dumped with `examples/dump_chunk`, not against the wiki --
//! whose chunk-format page is wrong about the biomes palette (it is a list of
//! TAG_String, not compounds with a `Name` key, so wiki-derived structs fail to
//! deserialize every chunk). `tests/real_world.rs` locks that ground truth in.

pub mod bits;
pub mod chunk;
pub mod defaults;
pub mod level;
pub mod paths;
pub mod region;
pub mod write;
