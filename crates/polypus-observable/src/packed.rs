//! Integer-keyed measurement counts: one circuit's counts with each outcome
//! packed in a `u64` instead of spelled as a bitstring (issue #429).

use std::collections::HashMap;
use std::fmt;

use crate::ObservableError;

/// The widest outcome a [`PackedKey`] holds: one bit of a `u64` per character.
const MAX_WIDTH: usize = u64::BITS as usize;

/// One measurement outcome: a bitstring of 1 to 64 characters packed in an
/// integer.
///
/// It stands for the bitstring, its width included: `"01"` and `"001"` are two
/// outcomes. Two keys compare as their bitstrings do, also when their widths
/// differ (`"000"` comes before `"01"`), which the plain integers would not.
/// `Display` writes the bitstring back.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PackedKey {
    /// The bitstring from the top bit down, zeros below it. Declared before
    /// `width`, so the derived order is the bitstrings' own: the first character
    /// that differs decides, and of two keys that differ only in how many zeros
    /// end them, the shorter comes first.
    aligned: u64,
    width: u8,
}

impl PackedKey {
    /// `bitstring` packed, or `None` if it is empty, longer than 64 characters
    /// or has a character other than `0` and `1`.
    pub fn parse(bitstring: &str) -> Option<Self> {
        let width = bitstring.len();
        if width == 0 || width > MAX_WIDTH {
            return None;
        }
        Some(Self::aligned(parse_bits(bitstring)?, width))
    }

    /// The key of `bits`, `width` characters wide (1 to 64).
    fn aligned(bits: u64, width: usize) -> Self {
        Self {
            aligned: bits << (MAX_WIDTH - width),
            width: width as u8,
        }
    }
}

impl fmt::Display for PackedKey {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&bitstring(
            self.aligned >> (MAX_WIDTH - usize::from(self.width)),
            usize::from(self.width),
        ))
    }
}

/// The value of `text`, at most 64 characters, read as a binary number, or
/// `None` at a character other than `0` and `1`.
fn parse_bits(text: &str) -> Option<u64> {
    text.bytes().try_fold(0u64, |bits, byte| match byte {
        b'0' => Some(bits << 1),
        b'1' => Some((bits << 1) | 1),
        _ => None,
    })
}

/// `bits` as a bitstring of `width` characters, most significant bit first.
fn bitstring(bits: u64, width: usize) -> String {
    (0..width)
        .rev()
        .map(|i| if (bits >> i) & 1 == 1 { '1' } else { '0' })
        .collect()
}

/// One circuit's measurement counts with integer keys: one width, shared by
/// every outcome, and the `(key, count)` pairs in ascending order of key.
///
/// Bit `i` of a key is the character `width - 1 - i` of its bitstring, so the
/// least significant bit is the right-most character (the crate's bit-ordering
/// convention), and ascending keys are ascending bitstrings. It holds what a
/// `HashMap<String, u64>` of counts holds, without a string per outcome and
/// already in the order the reducers sum in.
///
/// Every value of this type is well formed: the constructors check the width,
/// the keys and the total once, so a reader need not.
///
/// ```
/// use polypus_observable::PackedCounts;
///
/// let counts = PackedCounts::new(3, vec![(0b001, 40), (0b110, 60)])?;
/// assert_eq!(counts.total(), 100);
/// assert_eq!(counts.to_bitstrings()["110"], 60);
/// assert_eq!(PackedCounts::from_bitstrings(&counts.to_bitstrings()), Some(counts));
/// # Ok::<(), polypus_observable::ObservableError>(())
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PackedCounts {
    width: usize,
    /// Strictly ascending by key, every key within `width` bits.
    entries: Vec<(u64, u64)>,
    /// The sum of the counts.
    total: u64,
}

impl PackedCounts {
    /// Counts of outcomes `width` bits wide, from `(key, count)` pairs in
    /// strictly ascending order of key. No pairs at all, and counts of zero,
    /// are accepted, as a map of bitstrings may hold them.
    ///
    /// # Errors
    ///
    /// [`ObservableError::Invalid`] if `width` is not in `1..=64`, a key does
    /// not fit in `width` bits, the keys are not strictly ascending (a repeated
    /// key included), or the total of the counts overflows `u64`.
    pub fn new(width: usize, entries: Vec<(u64, u64)>) -> Result<Self, ObservableError> {
        if width == 0 || width > MAX_WIDTH {
            return Err(ObservableError::Invalid(format!(
                "the width of packed counts must be in 1..={MAX_WIDTH}, got {width}"
            )));
        }
        let mut previous: Option<u64> = None;
        for &(key, _) in &entries {
            if key > u64::MAX >> (MAX_WIDTH - width) {
                return Err(ObservableError::Invalid(format!(
                    "packed counts key {key} does not fit in {width} bit(s)"
                )));
            }
            if let Some(previous) = previous {
                if key <= previous {
                    return Err(ObservableError::Invalid(format!(
                        "packed counts keys must be strictly ascending, got {key} after {previous}"
                    )));
                }
            }
            previous = Some(key);
        }
        let total = checked_total(&entries).ok_or_else(|| {
            ObservableError::Invalid("the total of the counts overflows u64".to_string())
        })?;
        Ok(Self {
            width,
            entries,
            total,
        })
    }

    /// The same counts as `counts`, or `None` when this type cannot hold them:
    /// the map is empty (it has no width), its keys differ in length, are
    /// empty or longer than 64 characters or have one other than `0` and `1`,
    /// or its total overflows `u64`.
    pub fn from_bitstrings(counts: &HashMap<String, u64>) -> Option<Self> {
        let width = counts.keys().next()?.len();
        if width == 0 || width > MAX_WIDTH {
            return None;
        }
        let mut entries = Vec::with_capacity(counts.len());
        for (key, &count) in counts {
            if key.len() != width {
                return None;
            }
            entries.push((parse_bits(key)?, count));
        }
        // Distinct bitstrings of one width are distinct integers, so sorting is
        // all that `new` would still ask for.
        entries.sort_unstable_by_key(|&(key, _)| key);
        let total = checked_total(&entries)?;
        Some(Self {
            width,
            entries,
            total,
        })
    }

    /// The same counts as a map from bitstring to count.
    pub fn to_bitstrings(&self) -> HashMap<String, u64> {
        self.entries
            .iter()
            .map(|&(key, count)| (bitstring(key, self.width), count))
            .collect()
    }

    /// The width of every outcome, in bits (1 to 64).
    pub fn width(&self) -> usize {
        self.width
    }

    /// The `(key, count)` pairs, in strictly ascending order of key.
    pub fn entries(&self) -> &[(u64, u64)] {
        &self.entries
    }

    /// The outcomes with their counts, in the same order as
    /// [`entries`](Self::entries), as keys that can be compared with those of
    /// counts of another width.
    pub fn outcomes(&self) -> impl Iterator<Item = (PackedKey, u64)> + '_ {
        self.entries
            .iter()
            .map(|&(key, count)| (PackedKey::aligned(key, self.width), count))
    }

    /// The sum of the counts.
    pub fn total(&self) -> u64 {
        self.total
    }

    /// Whether there is no outcome at all.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The count-weighted mean of `value` over the outcomes, for an observable
    /// over `num_vars` variables: `0.0` without outcomes, or when the counts
    /// sum to zero.
    ///
    /// The sum runs in ascending order of key, the order in which the reducers
    /// sum a map of bitstrings, with the same operations, so both forms of the
    /// same counts give the same `f64`.
    ///
    /// # Errors
    ///
    /// [`ObservableError::BitWidthMismatch`] if there are outcomes and they are
    /// narrower than `num_vars`; `value` is then not called.
    pub(crate) fn weighted_mean(
        &self,
        num_vars: usize,
        value: impl Fn(u64) -> f64,
    ) -> Result<f64, ObservableError> {
        if !self.is_empty() && self.width < num_vars {
            return Err(ObservableError::BitWidthMismatch {
                num_vars,
                key_len: self.width,
            });
        }
        if self.total == 0 {
            return Ok(0.0);
        }
        let mut num = 0.0f64;
        for &(key, count) in &self.entries {
            num += value(key) * count as f64;
        }
        Ok(num / self.total as f64)
    }
}

/// The sum of the counts, or `None` if it overflows.
fn checked_total(entries: &[(u64, u64)]) -> Option<u64> {
    entries
        .iter()
        .try_fold(0u64, |total, &(_, count)| total.checked_add(count))
}

/// What the observables' own tests of the two forms share.
#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::CostObservable;

    /// Checks that `obs` gives the same bits for the same counts, keyed `width`
    /// bits wide, through `expectation_packed`, through `expectation_batch`,
    /// which packs them, and through `text`, its reading of bitstrings.
    pub(crate) fn assert_every_form_agrees(
        obs: &dyn CostObservable,
        width: usize,
        text: impl Fn(&HashMap<String, u64>) -> Result<f64, ObservableError>,
    ) {
        // Keys spread over the whole width, with counts that are no powers of
        // two, so that a different order of the sum changes its last bits.
        let batch: Vec<HashMap<String, u64>> = (1..60u64)
            .map(|candidate| {
                (0..40u64)
                    .map(|k| {
                        let spread = (k * candidate + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        (bitstring(spread >> (64 - width), width), 3 + 7 * k)
                    })
                    .collect()
            })
            .collect();
        let packed: Vec<PackedCounts> = batch
            .iter()
            .map(|counts| PackedCounts::from_bitstrings(counts).expect("well-formed counts"))
            .collect();

        let bits = |values: Vec<f64>| values.into_iter().map(f64::to_bits).collect::<Vec<_>>();
        let reference = bits(batch.iter().map(|c| text(c).unwrap()).collect());
        assert_eq!(
            bits(obs.expectation_packed(&packed).unwrap()),
            reference,
            "packed, width {width}"
        );
        assert_eq!(
            bits(obs.expectation_batch(&batch).unwrap()),
            reference,
            "converted, width {width}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts(pairs: &[(&str, u64)]) -> HashMap<String, u64> {
        pairs.iter().map(|&(k, n)| (k.to_string(), n)).collect()
    }

    fn message(result: Result<PackedCounts, ObservableError>) -> String {
        match result {
            Err(ObservableError::Invalid(message)) => message,
            other => panic!("expected ObservableError::Invalid, got {other:?}"),
        }
    }

    #[test]
    fn the_constructor_rejects_each_malformed_input() {
        for (width, text) in [(0, "got 0"), (65, "got 65")] {
            assert_eq!(
                message(PackedCounts::new(width, vec![])),
                format!("the width of packed counts must be in 1..=64, {text}")
            );
        }
        assert_eq!(
            message(PackedCounts::new(2, vec![(1, 1), (4, 1)])),
            "packed counts key 4 does not fit in 2 bit(s)"
        );
        assert_eq!(
            message(PackedCounts::new(2, vec![(2, 1), (1, 1)])),
            "packed counts keys must be strictly ascending, got 1 after 2"
        );
        assert_eq!(
            message(PackedCounts::new(2, vec![(0, 1), (0, 1)])),
            "packed counts keys must be strictly ascending, got 0 after 0"
        );
        assert_eq!(
            message(PackedCounts::new(1, vec![(0, u64::MAX), (1, 1)])),
            "the total of the counts overflows u64"
        );
    }

    #[test]
    fn the_constructor_accepts_the_extremes() {
        // The largest key of the narrowest and of the widest register, and the
        // largest total.
        let narrow = PackedCounts::new(1, vec![(0, u64::MAX - 1), (1, 1)]).unwrap();
        assert_eq!(narrow.total(), u64::MAX);
        let wide = PackedCounts::new(64, vec![(0, 2), (u64::MAX, 3)]).unwrap();
        assert_eq!(
            wide.to_bitstrings(),
            counts(&[(&"0".repeat(64), 2), (&"1".repeat(64), 3)])
        );
        // No outcomes, and outcomes never seen, are counts too.
        let empty = PackedCounts::new(3, vec![]).unwrap();
        assert!(empty.is_empty());
        assert_eq!((empty.width(), empty.total()), (3, 0));
        let zero = PackedCounts::new(2, vec![(1, 0)]).unwrap();
        assert!(!zero.is_empty());
        assert_eq!(zero.to_bitstrings(), counts(&[("01", 0)]));
    }

    #[test]
    fn bitstrings_pack_to_hand_checked_keys_and_back() {
        let text = counts(&[("110", 7), ("001", 5), ("000", 0)]);
        let packed = PackedCounts::from_bitstrings(&text).unwrap();
        assert_eq!(packed.width(), 3);
        assert_eq!(packed.entries(), [(0b000, 0), (0b001, 5), (0b110, 7)]);
        assert_eq!(packed.total(), 12);
        assert_eq!(packed.to_bitstrings(), text);
        // What the conversion builds is what the constructor accepts.
        assert_eq!(
            PackedCounts::new(3, vec![(0, 0), (1, 5), (6, 7)]).unwrap(),
            packed
        );
    }

    #[test]
    fn the_narrowest_and_widest_bitstrings_round_trip() {
        let one = counts(&[("0", 1), ("1", 2)]);
        assert_eq!(
            PackedCounts::from_bitstrings(&one).unwrap().to_bitstrings(),
            one
        );
        let top = format!("1{}", "0".repeat(63));
        let bottom = format!("{}1", "0".repeat(63));
        let wide = counts(&[(&top, 4), (&bottom, 6)]);
        let packed = PackedCounts::from_bitstrings(&wide).unwrap();
        assert_eq!(packed.entries(), [(1, 6), (1 << 63, 4)]);
        assert_eq!(packed.to_bitstrings(), wide);
    }

    #[test]
    fn bitstrings_that_do_not_pack_are_none() {
        let cases = [
            ("no outcomes", counts(&[])),
            ("an empty key", counts(&[("", 3)])),
            ("mixed widths", counts(&[("01", 1), ("001", 1)])),
            ("65 bits", counts(&[(&"0".repeat(65), 1)])),
            ("a character that is not a bit", counts(&[("x101", 1)])),
            ("a space-separated register", counts(&[("01 1", 1)])),
            ("a total above u64", counts(&[("0", u64::MAX), ("1", 1)])),
        ];
        for (what, text) in cases {
            assert_eq!(PackedCounts::from_bitstrings(&text), None, "{what}");
        }
    }

    #[test]
    fn keys_order_and_print_as_their_bitstrings() {
        let mut texts: Vec<String> = (1..=4usize)
            .flat_map(|width| (0..1u64 << width).map(move |bits| format!("{bits:0width$b}")))
            .collect();
        texts.push("1".repeat(64));
        texts.push("0".repeat(64));
        let mut keys: Vec<PackedKey> = texts
            .iter()
            .map(|text| PackedKey::parse(text).unwrap())
            .collect();
        texts.sort_unstable();
        keys.sort_unstable();
        assert_eq!(
            keys.iter().map(PackedKey::to_string).collect::<Vec<_>>(),
            texts
        );
        // The order of the integers would be 0 < 1, the other way round.
        assert!(PackedKey::parse("000") < PackedKey::parse("01"));
        assert_ne!(PackedKey::parse("01"), PackedKey::parse("001"));
    }

    #[test]
    fn keys_reject_what_is_not_a_packable_bitstring() {
        let wide = "0".repeat(65);
        for text in ["", "2", "0x1", "01 1", "\u{661}", wide.as_str()] {
            assert_eq!(PackedKey::parse(text), None, "{text:?}");
        }
    }

    #[test]
    fn outcomes_are_the_entries_as_comparable_keys() {
        let packed = PackedCounts::new(3, vec![(1, 4), (6, 9)]).unwrap();
        let outcomes: Vec<(PackedKey, u64)> = packed.outcomes().collect();
        assert_eq!(
            outcomes,
            [
                (PackedKey::parse("001").unwrap(), 4),
                (PackedKey::parse("110").unwrap(), 9)
            ]
        );
    }
}
