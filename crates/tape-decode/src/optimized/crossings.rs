//! Level crossings of a run of samples.

/// Sample pairs one call of `level_crossings` covers at most.
pub(crate) const CROSSING_PAIRS: usize = 64;

/// The falls and rises through `level` among the pairs of consecutive
/// `samples` (at most `CROSSING_PAIRS + 1` of them), as masks with bit `i`
/// set where `samples[i] >= level > samples[i + 1]`, respectively
/// `samples[i] < level <= samples[i + 1]`.
pub(crate) fn level_crossings(samples: &[f32], level: f32) -> (u64, u64) {
    assert!(samples.len() <= CROSSING_PAIRS + 1);
    #[cfg(nightly_portable_simd)]
    if let (Some(firsts), Some(seconds)) = (
        samples.first_chunk::<CROSSING_PAIRS>(),
        samples.get(1..).and_then(|rest| rest.first_chunk::<CROSSING_PAIRS>()),
    ) {
        use std::simd::cmp::SimdPartialOrd;
        use std::simd::Simd;
        let level = Simd::splat(level);
        let firsts = Simd::from_array(*firsts);
        let seconds = Simd::from_array(*seconds);
        let falls = firsts.simd_ge(level) & seconds.simd_lt(level);
        let rises = firsts.simd_lt(level) & seconds.simd_ge(level);
        return (falls.to_bitmask(), rises.to_bitmask());
    }
    let mut falls = 0;
    let mut rises = 0;
    for (i, pair) in samples.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        falls |= u64::from(a >= level && b < level) << i;
        rises |= u64::from(a < level && b >= level) << i;
    }
    (falls, rises)
}
