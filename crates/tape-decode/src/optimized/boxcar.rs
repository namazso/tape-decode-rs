/// Mean of the `window` (odd) samples centred on each sample, with the ends
/// zero-padded. The sums run in f64 so their rounding stays far below the
/// resolution of the f32 output. They are formed one tap at a time over a
/// group of outputs held in registers, which vectorizes, instead of as a
/// running sum whose add and subtract per sample form a serial chain.
pub(crate) fn boxcar_same(data: &[f32], window: usize) -> Vec<f32> {
    let mut out = Vec::new();
    boxcar_same_into(data, window, &mut out);
    out
}

/// `boxcar_same` into `out`, replacing its contents.
pub(crate) fn boxcar_same_into(data: &[f32], window: usize, out: &mut Vec<f32>) {
    debug_assert!(window % 2 == 1);
    const GROUP: usize = 8;
    let n = data.len();
    let half = window / 2;
    let scale = 1.0 / window as f64;
    let mean_at = |i: usize| -> f32 {
        let lo = i.saturating_sub(half);
        let hi = (i + half + 1).min(n);
        (data[lo..hi].iter().map(|&v| f64::from(v)).sum::<f64>() * scale) as f32
    };
    // An interior output on its own, summed as the groups below sum theirs.
    let interior_mean = |i: usize| -> f32 {
        let taps = &data[i - half..=i + half];
        (taps.iter().fold(0.0, |sum, &v| sum + f64::from(v)) * scale) as f32
    };
    // Outputs whose whole window lies inside the data.
    let interior = half..n.saturating_sub(half);

    out.clear();
    out.reserve(n);
    out.extend((0..interior.start.min(n)).map(mean_at));
    if interior.start < interior.end {
        // Each group of outputs reads the `GROUP + window - 1` samples its
        // windows cover.
        let groups = data[..interior.end + half].windows(GROUP + window - 1).step_by(GROUP);
        let whole = (interior.end - interior.start) / GROUP;
        for span in groups.take(whole) {
            let mut sums = [0.0f64; GROUP];
            for taps in span.windows(GROUP) {
                for (sum, &value) in sums.iter_mut().zip(taps) {
                    *sum += f64::from(value);
                }
            }
            out.extend(sums.map(|sum| (sum * scale) as f32));
        }
        out.extend((interior.start + whole * GROUP..interior.end).map(interior_mean));
    }
    out.extend((interior.end.max(interior.start)..n).map(mean_at));
}
