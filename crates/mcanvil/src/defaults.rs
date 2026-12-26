//! The state each block is in when nothing says otherwise.
//!
//! Minecraft 26.4.1 saves a block in its default state as a bare name, so an
//! upright log and a log with no direction at all look the same in the file. The
//! client jar does not say what the defaults are either. This list does: it is
//! what the server itself reports, reduced by `scripts/defaults.py`.

use std::{collections::HashMap, sync::OnceLock};

/// Properties by name, as a save spells them.
pub type Properties = HashMap<String, String>;

fn table() -> &'static HashMap<&'static str, Properties> {
    static TABLE: OnceLock<HashMap<&'static str, Properties>> = OnceLock::new();
    TABLE.get_or_init(|| {
        let property = |p: &str| p.split_once('=').map(|(k, v)| (k.to_string(), v.to_string()));
        include_str!("defaults.txt")
            .lines()
            .filter_map(|line| line.split_once(' '))
            .map(|(block, props)| (block, props.split(',').filter_map(property).collect()))
            .collect()
    })
}

/// The default properties of `minecraft:<block>`, or None for a block that has no
/// properties or that this version does not know.
pub fn of(name: &str) -> Option<&'static Properties> {
    table().get(name.strip_prefix("minecraft:")?)
}

/// Every block with properties, and its default ones.
pub fn all() -> impl Iterator<Item = (&'static str, &'static Properties)> {
    table().iter().map(|(name, props)| (*name, props))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_list_is_read_whole() {
        assert_eq!(all().count(), include_str!("defaults.txt").lines().count());
        assert!(all().all(|(_, props)| !props.is_empty()));
        assert_eq!(of("minecraft:acacia_log").unwrap()["axis"], "y");
        assert_eq!(of("minecraft:sea_pickle").unwrap()["waterlogged"], "true");
        assert_eq!(of("minecraft:oak_stairs").unwrap().len(), 4);
        assert!(of("minecraft:stone").is_none());
        assert!(of("somemod:acacia_log").is_none());
    }
}
