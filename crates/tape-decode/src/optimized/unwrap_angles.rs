use rustfft::num_complex::Complex32;

// https://mazzo.li/posts/vectorized-atan2.html
#[inline(always)]
fn atan_approx(x: f32) -> f32 {
    const A1: f32 = 0.99997726f32;
    const A3: f32 = -0.33262347f32;
    const A5: f32 = 0.19354346f32;
    const A7: f32 = -0.11643287f32;
    const A9: f32 = 0.05265332f32;
    const A11: f32 = -0.011_721_2_f32;

    let x_sq = x * x;
    x * (A1 + x_sq * (A3 + x_sq * (A5 + x_sq * (A7 + x_sq * (A9 + x_sq * A11)))))
}

#[inline(always)]
fn atan2_fast(y: f32, x: f32) -> f32 {
    use std::f32::consts::FRAC_PI_2;
    use std::f32::consts::PI;

    let x = x + f32::MIN_POSITIVE.copysign(x);
    let swap = x.abs() < y.abs();
    let atan_input = if swap { x } else { y } / if swap { y } else { x };
    let mut res = atan_approx(atan_input);
    let tmp = if atan_input >= 0.0f32 {
        FRAC_PI_2
    } else {
        -FRAC_PI_2
    };
    res = if swap { tmp - res } else { res };
    match (x >= 0f32, y >= 0f32) {
        (true, _) => res,
        (false, true) => PI + res,
        (false, false) => -PI + res,
    }
}

/// The phase step from angle `a` to angle `b`, wrapped to `[0, 2π)`, as a
/// frequency in units of `freq`, less `offset`.
#[inline(always)]
fn angle_step(a: f32, b: f32, freq: f32, offset: f32) -> f32 {
    use std::f32::consts::TAU;

    let diff = b - a;
    let diff = diff - (diff / TAU).floor() * TAU;
    // `offset` recenters the instantaneous-frequency output (e.g. by the
    // carrier's 0-IRE frequency) so the demod sits near zero instead of on a
    // multi-MHz DC pedestal; it folds into the existing per-sample math with no
    // extra pass.
    (diff * freq / TAU) - offset
}

#[inline(always)]
fn angle(sample: Complex32) -> f32 {
    atan2_fast(sample.im, sample.re)
}

/// The instantaneous frequency of `input` into `output[1..]`: each step is
/// the wrapped difference of neighbouring sample angles. The angles of a
/// chunk are taken once into a stack window that carries the chunk's last
/// angle over as the next chunk's first, so both passes are plain lane-wise
/// loops.
#[inline(never)]
pub(crate) fn unwrap_angles(
    input_slice: &[Complex32],
    output_slice: &mut [f32],
    freq: f32,
    offset: f32,
) {
    const CHUNK: usize = 64;
    let len = input_slice.len();
    assert_ne!(len, 0);
    assert_eq!(output_slice.len(), len);

    let mut angles = [0.0f32; CHUNK + 1];
    angles[0] = angle(input_slice[0]);
    for (currs, outs) in input_slice[1..]
        .chunks(CHUNK)
        .zip(output_slice[1..].chunks_mut(CHUNK))
    {
        let count = currs.len();
        for (angle_out, &sample) in angles[1..=count].iter_mut().zip(currs) {
            *angle_out = angle(sample);
        }
        for ((out, &a), &b) in outs
            .iter_mut()
            .zip(&angles[..count])
            .zip(&angles[1..=count])
        {
            *out = angle_step(a, b, freq, offset);
        }
        angles[0] = angles[count];
    }
}
