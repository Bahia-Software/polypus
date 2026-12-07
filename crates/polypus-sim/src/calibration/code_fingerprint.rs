// The fingerprint of the simulator's sources that qualifies every calibration
// cache key (issue #593), so a cached threshold measured with other kernels is
// never reused.
//
// One definition, two users: `build.rs` brings this file in with `include!` to
// compute the fingerprint at build time and hands it to the crate as the
// `POLYPUS_SIM_CODE_FINGERPRINT` environment variable, and the crate's tests
// compile it as `calibration::code_fingerprint` to check that value against the
// sources it was built from. Because of the `include!`, this file holds plain
// items only: no inner attributes or `//!` docs, no `use`, no tests.

/// 64-bit FNV-1a of `bytes`. Not cryptographic: it only has to change when the
/// sources change, and nobody gains anything by forging a collision.
pub(crate) fn fnv1a_64(bytes: &[u8]) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    bytes.iter().fold(OFFSET_BASIS, |hash, &byte| {
        (hash ^ u64::from(byte)).wrapping_mul(PRIME)
    })
}

/// Append `field` to `stream`, preceded by its length as eight little-endian
/// bytes, so the fields are self-delimiting: moving bytes from one field to the
/// next changes the stream.
fn push_field(stream: &mut Vec<u8>, field: &[u8]) {
    // A `usize` fits in a `u64` on every target Rust supports; the saturation
    // only keeps the conversion total.
    let len = u64::try_from(field.len()).unwrap_or(u64::MAX);
    stream.extend_from_slice(&len.to_le_bytes());
    stream.extend_from_slice(field);
}

/// The fingerprint of `files` (each a path relative to the crate root and the
/// file's contents, in the order given) built at `opt_level` (cargo's
/// `OPT_LEVEL`: `"0"`, `"3"`, `"s"`, ...), as 16 lowercase hex digits.
///
/// Each file contributes its path and its contents, both length-prefixed, and
/// the optimisation level comes last, so changing a byte of any file, renaming
/// one, moving bytes from one file to the next, or changing the optimisation
/// level all give a different fingerprint.
pub(crate) fn code_fingerprint(files: &[(&str, &[u8])], opt_level: &str) -> String {
    let mut stream = Vec::new();
    for &(path, contents) in files {
        push_field(&mut stream, path.as_bytes());
        push_field(&mut stream, contents);
    }
    push_field(&mut stream, opt_level.as_bytes());
    format!("{:016x}", fnv1a_64(&stream))
}
