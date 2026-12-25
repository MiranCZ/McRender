//! Keys for the surveys that are too expensive to redo on every run.
//!
//! Two different questions get asked about a save's region files, and they want
//! different answers. *Which world is this?* has to survive a copy and a
//! re-timestamp, so it reads every byte -- that is [`crate::hash_regions`], and
//! it is what an exported image's provenance carries. *Has this world changed
//! since I cached something about it?* only has to be cheap and to move when the
//! world moves, so it stats rather than reads. That one is here.

use mcanvil::paths::{region_dir, region_files, Dimension};
use std::path::Path;

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x100_0000_01b3;

/// FNV-1a, fed in pieces.
///
/// Incremental rather than one-shot because a cache key is built from a dozen
/// scattered values -- geometry, paths, file sizes, timestamps -- and gathering
/// them into one buffer first would allocate for nothing.
#[derive(Clone, Copy, Debug)]
pub struct Fnv(u64);

impl Default for Fnv {
    fn default() -> Self {
        Self(FNV_OFFSET)
    }
}

impl Fnv {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn eat(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(FNV_PRIME);
        }
    }

    pub fn finish(self) -> u64 {
        self.0
    }
}

pub fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = Fnv::new();
    h.eat(bytes);
    h.finish()
}

/// Which region files a save has, and when each was last written.
///
/// `root` is a save directory as [`mcanvil::paths::save_root`] resolves it.
/// Sorted by region coordinate first, because `region_files` returns whatever
/// order the directory yields and a key that depended on that would differ
/// between two runs over an untouched world.
///
/// `None` when the save has no overworld region directory. That is the absence
/// of a key, not a key: folding it into a hash as some placeholder is exactly
/// how one world's cache entry starts being served for another.
pub fn region_identity(root: &Path) -> Option<u64> {
    let dir = region_dir(root, Dimension::Overworld)?;
    let mut files = region_files(&dir).ok()?;
    files.sort_by_key(|(x, z, _)| (*z, *x));

    let mut h = Fnv::new();
    for (_, _, p) in files {
        h.eat(p.to_string_lossy().as_bytes());
        let Ok(m) = std::fs::metadata(&p) else { continue };
        h.eat(&m.len().to_le_bytes());
        if let Ok(d) = m.modified().and_then(|t| {
            t.duration_since(std::time::UNIX_EPOCH).map_err(std::io::Error::other)
        }) {
            h.eat(&d.as_secs().to_le_bytes());
        }
    }
    Some(h.finish())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_save_with_no_regions_has_no_identity() {
        let tmp = std::env::temp_dir().join(format!("mcbake-ident-{}", std::process::id()));
        std::fs::create_dir_all(&tmp).unwrap();
        assert_eq!(region_identity(&tmp), None);
        std::fs::remove_dir_all(&tmp).unwrap();
    }

    /// Touching a region file must move the key, or an edited world keeps being
    /// served its stale horizon.
    #[test]
    fn writing_a_region_file_changes_the_identity() {
        let tmp = std::env::temp_dir().join(format!("mcbake-ident2-{}", std::process::id()));
        let dir = tmp.join("region");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("r.0.0.mca"), [0u8; 16]).unwrap();

        let before = region_identity(&tmp).expect("a region dir exists");
        std::fs::write(dir.join("r.0.0.mca"), [0u8; 32]).unwrap();
        assert_ne!(region_identity(&tmp), Some(before));

        // A second region file is a different world again.
        let two = region_identity(&tmp).unwrap();
        std::fs::write(dir.join("r.1.0.mca"), [0u8; 16]).unwrap();
        assert_ne!(region_identity(&tmp), Some(two));

        std::fs::remove_dir_all(&tmp).unwrap();
    }
}
