//! Palette index unpacking for Anvil `block_states` / `biomes` containers.
//!
//! Since 1.16 entries do not straddle `i64` boundaries: each long holds
//! `floor(64 / bits)` entries and any remaining high bits are padding. Deriving
//! the bit width from the array length instead of the palette length is the
//! classic way to read a section that happens to be self-consistent at the wrong
//! width and get plausible garbage.

/// Bits per entry for a **block** palette: at least 4, else ceil(log2(len)).
pub fn block_bits(palette_len: usize) -> u32 {
    if palette_len <= 1 {
        return 0;
    }
    ceil_log2(palette_len).max(4)
}

/// Bits per entry for a **biome** palette: ceil(log2(len)), with no 4-bit floor.
pub fn biome_bits(palette_len: usize) -> u32 {
    if palette_len <= 1 {
        return 0;
    }
    ceil_log2(palette_len)
}

fn ceil_log2(n: usize) -> u32 {
    debug_assert!(n >= 2);
    (usize::BITS - (n - 1).leading_zeros()).max(1)
}

/// Unpack `count` palette indices.
///
/// `bits == 0` means a single-entry palette that ships **no** `data` array at
/// all -- every entry is index 0. Treating that as "no data, so empty" is how a
/// solid stone section ends up rendering as air.
pub fn unpack(data: &[i64], bits: u32, count: usize) -> Vec<u16> {
    if bits == 0 {
        return vec![0u16; count];
    }
    let per_long = (64 / bits) as usize;
    let mask = (1u64 << bits) - 1;
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let long_idx = i / per_long;
        let Some(&word) = data.get(long_idx) else {
            // Truncated section: report what we have rather than panic. One bad
            // chunk must not kill a 66k-chunk bake.
            out.resize(count, 0);
            break;
        };
        let shift = ((i % per_long) as u32) * bits;
        out.push(((word as u64 >> shift) & mask) as u16);
    }
    out
}

/// The inverse of [`unpack`]. Values must fit in `bits`, which must not be 0.
pub fn pack(values: &[u16], bits: u32) -> Vec<i64> {
    let per_long = (64 / bits) as usize;
    values
        .chunks(per_long)
        .map(|c| {
            c.iter().enumerate().fold(0u64, |w, (i, &v)| {
                debug_assert!((v as u64) < 1 << bits);
                w | (v as u64) << (i as u32 * bits)
            }) as i64
        })
        .collect()
}

/// Longs a well-formed container should contain, for validation.
pub fn expected_longs(bits: u32, count: usize) -> usize {
    if bits == 0 {
        return 0;
    }
    let per_long = (64 / bits) as usize;
    count.div_ceil(per_long)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn block_bit_widths_have_a_floor_of_four() {
        assert_eq!(block_bits(1), 0);
        assert_eq!(block_bits(2), 4);
        assert_eq!(block_bits(16), 4);
        assert_eq!(block_bits(17), 5);
        assert_eq!(block_bits(32), 5);
        assert_eq!(block_bits(33), 6);
        assert_eq!(block_bits(256), 8);
    }

    #[test]
    fn biome_bit_widths_have_no_floor() {
        assert_eq!(biome_bits(1), 0);
        assert_eq!(biome_bits(2), 1);
        assert_eq!(biome_bits(3), 2);
        assert_eq!(biome_bits(4), 2);
        assert_eq!(biome_bits(5), 3);
    }

    #[test]
    fn single_entry_palette_is_all_zeroes_not_empty() {
        // The whole-section-of-stone case: palette len 1, no data array.
        let out = unpack(&[], 0, 4096);
        assert_eq!(out.len(), 4096);
        assert!(out.iter().all(|&v| v == 0));
    }

    #[test]
    fn entries_do_not_straddle_longs() {
        // 5 bits => 12 entries per long, 4 bits of padding at the top.
        let bits = 5;
        let per_long = 64 / bits;
        assert_eq!(per_long, 12);

        let mut word = 0u64;
        for i in 0..per_long {
            word |= ((i as u64) & 0x1f) << (i * bits);
        }
        let out = unpack(&[word as i64], bits, per_long as usize);
        for (i, v) in out.iter().enumerate() {
            assert_eq!(*v as usize, i, "entry {i}");
        }
    }

    #[test]
    fn second_long_starts_a_fresh_entry() {
        let bits = 5;
        let a = 0u64;
        let b = 7u64; // first entry of the second long
        let out = unpack(&[a as i64, b as i64], bits, 13);
        assert_eq!(out[12], 7);
    }

    #[test]
    fn negative_longs_are_read_as_unsigned_bits() {
        // NBT longs are signed; the sign bit is just the top entry's high bit.
        let word = -1i64;
        let out = unpack(&[word], 4, 16);
        assert!(out.iter().all(|&v| v == 15), "got {out:?}");
    }

    #[test]
    fn truncated_data_does_not_panic() {
        let out = unpack(&[0i64], 4, 4096);
        assert_eq!(out.len(), 4096);
    }

    #[test]
    fn packing_is_undone_by_unpacking() {
        for bits in [1, 4, 5, 9, 12] {
            let values: Vec<u16> = (0..300u32).map(|i| (i * 37 % (1 << bits)) as u16).collect();
            let packed = pack(&values, bits);
            assert_eq!(packed.len(), expected_longs(bits, values.len()));
            assert_eq!(unpack(&packed, bits, values.len()), values, "{bits} bits");
        }
    }

    #[test]
    fn expected_long_counts() {
        assert_eq!(expected_longs(4, 4096), 256);
        assert_eq!(expected_longs(5, 4096), 342);
        assert_eq!(expected_longs(0, 4096), 0);
        assert_eq!(expected_longs(3, 64), 4);
    }
}
