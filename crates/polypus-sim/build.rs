// Fingerprints the simulator's sources for the calibration cache (issue #593).
//
// A calibrated gate-parallel threshold is a measurement of *these* kernels at
// *this* optimisation level: once the kernels change, a cached value can be
// wrong, and nothing else would ever replace it. So the cache key carries a
// fingerprint of the sources the threshold depends on (see `cache_key` in
// `src/calibration.rs`), computed here, at build time, and handed to the crate
// as `POLYPUS_SIM_CODE_FINGERPRINT`. An upgrade that changes these sources, or
// a rebuild with other kernels or at another optimisation level, then
// recalibrates on the first native run instead of reusing a stale entry.
// `POLYPUS_SIM_BUILD_OPT_LEVEL` is exported too, so a test can recompute the
// fingerprint from the same inputs.
//
// No build dependencies and no `unsafe`: `std` only.

use std::path::Path;

include!("src/calibration/code_fingerprint.rs");

/// The sources a calibrated threshold depends on, relative to the crate root,
/// in the order they are hashed: the calibration probe itself and the kernels
/// and dispatch it times.
const FINGERPRINTED: [&str; 3] = ["src/calibration.rs", "src/kernels.rs", "src/statevector.rs"];

/// The file holding the fingerprint function, shared with the crate.
const FINGERPRINT_FN: &str = "src/calibration/code_fingerprint.rs";

fn main() {
    let manifest_dir = std::env::var("CARGO_MANIFEST_DIR")
        .expect("cargo sets CARGO_MANIFEST_DIR for build scripts");
    let opt_level = std::env::var("OPT_LEVEL").expect("cargo sets OPT_LEVEL for build scripts");
    let root = Path::new(&manifest_dir);

    let contents: Vec<Vec<u8>> = FINGERPRINTED
        .iter()
        .map(|path| {
            std::fs::read(root.join(path)).unwrap_or_else(|e| {
                panic!("cannot read {path} to fingerprint the simulator for the calibration cache: {e}")
            })
        })
        .collect();
    let files: Vec<(&str, &[u8])> = FINGERPRINTED
        .iter()
        .zip(&contents)
        .map(|(path, bytes)| (*path, bytes.as_slice()))
        .collect();

    println!(
        "cargo:rustc-env=POLYPUS_SIM_CODE_FINGERPRINT={}",
        code_fingerprint(&files, &opt_level)
    );
    println!("cargo:rustc-env=POLYPUS_SIM_BUILD_OPT_LEVEL={opt_level}");
    for path in FINGERPRINTED {
        println!("cargo:rerun-if-changed={path}");
    }
    println!("cargo:rerun-if-changed={FINGERPRINT_FN}");
    println!("cargo:rerun-if-changed=build.rs");
}
