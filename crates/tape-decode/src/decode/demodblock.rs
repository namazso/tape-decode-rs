use std::cell::RefCell;

use super::*;

/// Block-sized working memory of `decode_video_block`, kept per thread so the
/// per-block chain neither allocates nor faults in fresh pages: the FFT
/// scratch, the RF and work spectra (`n/2 + 1` bins), the analytic signal and
/// the real-valued stage buffers.
#[derive(Default)]
struct BlockBuffers {
    real_fft_scratch: Vec<Complex32>,
    complex_fft_scratch: Vec<Complex32>,
    rf_spectrum: Vec<Complex32>,
    spectrum_a: Vec<Complex32>,
    spectrum_b: Vec<Complex32>,
    spectrum_c: Vec<Complex32>,
    analytic: Vec<Complex32>,
    raw_env: Vec<f32>,
    demod: Vec<f32>,
    real_a: Vec<f32>,
    real_b: Vec<f32>,
    real_c: Vec<f32>,
}

impl BlockBuffers {
    /// Size every buffer for `spec`'s block transforms. The contents are
    /// scratch: each stage writes a buffer whole before reading it.
    fn fit(&mut self, spec: &DecoderSpec) -> &mut Self {
        let n = BLOCKSIZE;
        let half_bins = n / 2 + 1;
        let real_scratch = spec
            .fft_block_r2c_f32
            .get_scratch_len()
            .max(spec.fft_block_c2r_f32.get_scratch_len());
        let complex_scratch = spec.fft_block_inverse_f32.get_inplace_scratch_len();
        let zero = Complex32::new(0.0, 0.0);
        self.real_fft_scratch.resize(real_scratch, zero);
        self.complex_fft_scratch.resize(complex_scratch, zero);
        for spectrum in [
            &mut self.rf_spectrum,
            &mut self.spectrum_a,
            &mut self.spectrum_b,
            &mut self.spectrum_c,
        ] {
            spectrum.resize(half_bins, zero);
        }
        self.analytic.resize(n, zero);
        for real in [
            &mut self.raw_env,
            &mut self.demod,
            &mut self.real_a,
            &mut self.real_b,
            &mut self.real_c,
        ] {
            real.resize(n, 0.0);
        }
        self
    }
}

thread_local! {
    static BLOCK_BUFFERS: RefCell<BlockBuffers> = RefCell::new(BlockBuffers::default());
}

/// Forward FFT of the real `input` to its `n/2 + 1` unique bins. The r2c
/// transform uses `input` as scratch, so it is left undefined.
fn rfft_into(
    input: &mut [f32],
    spectrum: &mut [Complex32],
    r2c: &dyn RealToComplex<f32>,
    scratch: &mut [Complex32],
) {
    r2c.process_with_scratch(input, spectrum, scratch)
        .expect("r2c forward FFT failed");
}

/// Inverse FFT of the `n/2 + 1` unique bins to `n` real samples, without the
/// `1/n` scale, which the caller applies as it consumes the output. The c2r
/// transform uses `spectrum` as scratch, so it is left undefined.
fn irfft_unscaled_into(
    spectrum: &mut [Complex32],
    output: &mut [f32],
    c2r: &dyn ComplexToReal<f32>,
    scratch: &mut [Complex32],
) {
    let n = output.len();
    // The c2r transform rebuilds the signal from the unique bins directly
    // (half-length inner FFT) instead of mirroring out the full Hermitian
    // spectrum and running a full-length complex inverse. It rejects residual
    // imaginary parts on the DC/Nyquist bins, which the filters can leave
    // behind and which carry no signal.
    spectrum[0].im = 0.0;
    spectrum[n / 2].im = 0.0;
    c2r.process_with_scratch(spectrum, output, scratch)
        .expect("c2r inverse FFT failed");
}

/// `irfft_unscaled_into` with the `1/n` scale applied.
fn irfft_into(
    spectrum: &mut [Complex32],
    output: &mut [f32],
    c2r: &dyn ComplexToReal<f32>,
    scratch: &mut [Complex32],
) {
    irfft_unscaled_into(spectrum, output, c2r, scratch);
    let inv_scale = 1.0 / output.len() as f32;
    for sample in output {
        *sample *= inv_scale;
    }
}

/// `values` rolled left by `shift`, read over `range`, as at most two slices.
fn rolled_left_range(values: &[f32], shift: usize, range: Range<usize>) -> (&[f32], &[f32]) {
    let len = values.len();
    let start = (range.start + shift) % len;
    let count = range.len();
    if start + count <= len {
        (&values[start..start + count], &[])
    } else {
        (&values[start..], &values[..start + count - len])
    }
}

/// The instantaneous frequency of `input`, recentered by `offset` (the 0-IRE
/// carrier frequency `sys_ire0`) so the signal sits near zero rather than on a
/// multi-MHz pedestal. The first sample is the only slot `unwrap_angles` leaves
/// untouched, so it is seeded with the same `-offset` the rest receive (its
/// baseline value was 0) to keep the whole buffer consistently centered.
fn unwrap_hilbert(input: &[Complex32], output: &mut [f32], freq: f64, offset: f32) {
    output[0] = -offset;
    unwrap_angles(input, output, freq as f32, offset);
}

fn slice_max(values: &[f32]) -> f32 {
    let mut max = values[0];
    for &value in &values[1..] {
        if value > max {
            max = value;
        }
    }
    max
}

fn replace_spikes(
    demod: &mut [f32],
    demod_diffed: &[f32],
    max_value: f32,
    replace_start: usize,
    replace_end: usize,
) {
    let to_fix: Vec<usize> = demod
        .iter()
        .enumerate()
        .filter_map(|(i, &sample)| (sample > max_value).then_some(i))
        .collect();

    for i in to_fix {
        let start = i.saturating_sub(replace_start);
        let end = (i + replace_end).min(demod_diffed.len() - 1);
        if slice_max(&demod_diffed[start..end]) < slice_max(&demod[start..end]) {
            demod[start..end].copy_from_slice(&demod_diffed[start..end]);
        }
    }
}

/// Subtract the amplitude-dependent share of the high-passed video `hf_part`
/// from `out_video`. `hilbert` is the Hilbert transform of `hf_part`.
fn sub_deemphasis(spec: &DecoderSpec, out_video: &mut [f32], hf_part: &[f32], hilbert: &[f32]) {
    let deviation = spec.video_sub_deemphasis_deviation / 2.0;

    let static_gain = spec
        .decoder_nonlinear_static_factor
        .filter(|&value| value != 0.0);

    // Get the instantaneous amplitude of the signal using the hilbert transform
    // and divide by the formats specified deviation so we get a amplitude compared to the specifications references.
    let inv_deviation = 1.0 / deviation;
    let amplitude: Vec<f32> = hf_part
        .iter()
        .zip(hilbert)
        .map(|(&hf, &hilbert)| hf.mul_add(hf, hilbert * hilbert).sqrt() * inv_deviation)
        .collect();

    // Clip the value after filtering to make sure we don't go negative.
    let mut amplitude = sosfiltfilt_f32(&spec.video_nl_amplitude_lpf, &amplitude);
    // Hoist the per-spec tuning out of the loop so the body is loop-invariant
    // arithmetic the compiler can unswitch and vectorize; a multiply by 1.0 is
    // an exact identity, so the optional scales fold into unconditional muls.
    let scaling_1 = spec.decoder_nonlinear_scaling_1.unwrap_or(1.0);
    let exp_scaling = spec.decoder_nonlinear_exp_scaling;
    let scaling_2 = spec.decoder_nonlinear_scaling_2.unwrap_or(1.0);
    let logistic = spec
        .decoder_nonlinear_logistic
        .filter(|&(_, rate)| rate > 0.0);
    for sample in &mut amplitude {
        // The nonlinear chain runs in f32; its inputs (the analytic amplitude
        // and the amplitude-LPF output) are already f32-precision.
        let mut value = *sample;
        if value < 0.0 {
            value = 0.0;
        }
        value *= scaling_1;
        // Scale the amplitude by a exponential factore (typically less than 1 so it ends up being a root function of sorts)
        value = powf_fast_nonneg(value, exp_scaling);
        value *= scaling_2;
        if let Some((mid, rate)) = logistic {
            value *= 1.0 / (1.0 + exp_fast(-rate * (value - mid)));
        }
        *sample = value;
    }

    // Scale the band-pass filtered signal by one minus the resulting referenc
    // e.g this means it get scaled more at lower amplitudes.
    // Folding the optional static gain into an unconditional multiply (0.0 when
    // absent) keeps the loop free of per-sample branches, so it vectorizes.
    let static_gain = static_gain.unwrap_or(0.0);
    for ((video, &hf), &amp) in out_video.iter_mut().zip(hf_part).zip(&amplitude) {
        let scaled_hf = hf * (1.0 - amp);
        // And subtract it from the output signal.
        *video = *video - scaled_hf - hf * static_gain;
    }
}

#[inline(always)]
fn multiply_spectrum_sample(sample: Complex32, filter: Complex32) -> Complex32 {
    let sample_re = sample.re;
    let sample_im = sample.im;
    let filter_re = filter.re;
    let filter_im = filter.im;
    Complex32::new(
        sample_re.mul_add(filter_re, -(sample_im * filter_im)),
        sample_re.mul_add(filter_im, sample_im * filter_re),
    )
}

/// `output = spectrum * gain` for a real per-bin gain.
fn spectrum_times_real(output: &mut [Complex32], spectrum: &[Complex32], gain: &[f32]) {
    assert!(gain.len() >= spectrum.len(), "length mismatch");
    for ((out, &sample), &gain) in output.iter_mut().zip(spectrum).zip(gain) {
        *out = Complex32::new(sample.re * gain, sample.im * gain);
    }
}

/// `output = spectrum * filter` for a complex per-bin filter.
fn spectrum_times_filter(output: &mut [Complex32], spectrum: &[Complex32], filter: &[Complex32]) {
    assert_eq!(filter.len(), spectrum.len(), "length mismatch");
    for ((out, &sample), &gain) in output.iter_mut().zip(spectrum).zip(filter) {
        *out = multiply_spectrum_sample(sample, gain);
    }
}

/// Analytic-signal spectrum from the `n/2 + 1` unique bins: keep DC and
/// Nyquist, double the interior bins, zero the negative frequencies.
fn analytic_spectrum_into(half: &[Complex32], spectrum: &mut [Complex32]) {
    let half_bins = half.len();
    let (positive, negative) = spectrum.split_at_mut(half_bins);
    positive[0] = half[0];
    for (out, &bin) in positive[1..half_bins - 1]
        .iter_mut()
        .zip(&half[1..half_bins - 1])
    {
        *out = bin * 2.0;
    }
    positive[half_bins - 1] = half[half_bins - 1];
    negative.fill(Complex32::new(0.0, 0.0));
}

/// The analytic signal of the RF spectrum `rf_spectrum` into `analytic`, and
/// its rectified real part `|Re|`, rolled by 4 samples, into `raw_env`.
fn analytic_signal(
    spec: &DecoderSpec,
    rf_spectrum: &[Complex32],
    analytic: &mut [Complex32],
    raw_env: &mut [f32],
    scratch: &mut [Complex32],
) {
    analytic_spectrum_into(rf_spectrum, analytic);
    spec.fft_block_inverse_f32
        .process_with_scratch(analytic, scratch);
    let n = analytic.len();
    let inv_scale = 1.0 / n as f32;
    let (env_head, env_tail) = raw_env.split_at_mut(4);
    let (analytic_head, analytic_tail) = analytic.split_at_mut(n - 4);
    for (sample, env) in analytic_head.iter_mut().zip(env_tail) {
        *sample *= inv_scale;
        *env = sample.re.abs();
    }
    for (sample, env) in analytic_tail.iter_mut().zip(env_head) {
        *sample *= inv_scale;
        *env = sample.re.abs();
    }
}

fn max_excluding_edges(values: &[f32], edge: usize) -> f32 {
    if values.len() <= edge * 2 {
        return f32::NEG_INFINITY;
    }
    values[edge..values.len() - edge]
        .iter()
        .fold(f32::NEG_INFINITY, |acc, &value| acc.max(value))
}

fn ediff1d_complex_to_begin_zero(values: &[Complex32]) -> Vec<Complex32> {
    let mut out = Vec::with_capacity(values.len());
    out.push(Complex32::new(0.0, 0.0));
    for pair in values.windows(2) {
        out.push(pair[1] - pair[0]);
    }
    out
}

pub(crate) fn decode_video_block(rawdata: &[f32], spec: &DecoderSpec, out: BlockOutput) {
    BLOCK_BUFFERS
        .with_borrow_mut(|buffers| decode_video_block_with(rawdata, spec, out, buffers.fit(spec)));
}

fn decode_video_block_with(
    rawdata: &[f32],
    spec: &DecoderSpec,
    out: BlockOutput,
    buffers: &mut BlockBuffers,
) {
    assert_eq!(rawdata.len(), BLOCKSIZE, "a block is decoded whole");
    let usable = spec.usable_blocksize();
    assert!(
        [&out.demod, &out.demod_05, &out.envelope]
            .iter()
            .all(|channel| channel.len() == usable)
            && out
                .demod_burst
                .as_ref()
                .is_none_or(|channel| channel.len() == usable),
        "a block's output channels hold its usable samples"
    );
    let n = BLOCKSIZE;
    let inv_scale = 1.0 / n as f32;
    let kept = BLOCKCUT..n - BLOCKCUT_END;
    let r2c = spec.fft_block_r2c_f32.as_ref();
    let c2r = spec.fft_block_c2r_f32.as_ref();
    let BlockBuffers {
        real_fft_scratch: scratch,
        complex_fft_scratch,
        rf_spectrum,
        spectrum_a,
        spectrum_b,
        spectrum_c,
        analytic,
        raw_env,
        demod,
        real_a,
        real_b,
        real_c,
    } = buffers;

    // The whole RF conditioning chain works on the unique half spectrum; the
    // full (Hermitian) spectrum is only spelled out where the analytic signal
    // needs its one-sided complex inverse.
    real_a.copy_from_slice(rawdata);
    rfft_into(real_a, rf_spectrum, r2c, scratch);

    // The color-under burst channel is the raw RF through the zero-phase
    // burst chain, a real gain on the spectrum just taken, applied before the
    // RF filters below rewrite that spectrum in place.
    if let Some(gain) = &spec.chroma_burst_block_fft_gain {
        spectrum_times_real(spectrum_a, rf_spectrum, gain);
        irfft_unscaled_into(spectrum_a, real_a, c2r, scratch);
        // Scaled and rolled by the chroma offset in one copy.
        let shift = spec.chroma_offset().rem_euclid(n as isize) as usize;
        let (head, tail) = real_b.split_at_mut(shift);
        let (from_tail, from_head) = real_a.split_at(n - shift);
        for (dst, &src) in head.iter_mut().zip(from_head) {
            *dst = src * inv_scale;
        }
        for (dst, &src) in tail.iter_mut().zip(from_tail) {
            *dst = src * inv_scale;
        }
        let mean = sum_algebraic(real_b) / n as f32;
        let demod_burst = out
            .demod_burst
            .expect("a block output for the burst channel with chroma processing");
        for (dst, &sample) in demod_burst.iter_mut().zip(&real_b[kept.clone()]) {
            *dst = sample - mean;
        }
    }

    match &spec.video_notch_filter {
        Some(video_notch_f) => {
            for ((sample, &notch), &rf) in rf_spectrum
                .iter_mut()
                .zip(video_notch_f)
                .zip(&spec.video_rf_filter)
            {
                *sample = Complex32::new(sample.re * notch * rf, sample.im * notch * rf);
            }
        }
        None => {
            for (sample, &rf) in rf_spectrum.iter_mut().zip(&spec.video_rf_filter) {
                *sample = Complex32::new(sample.re * rf, sample.im * rf);
            }
        }
    }

    // Analytic signal (zeroed negative frequencies) and its rectified real
    // part, the raw envelope.
    analytic_signal(spec, rf_spectrum, analytic, raw_env, complex_fft_scratch);

    // `env` is a block-sized buffer that feeds the envelope output channel, the
    // mean below, and the high-boost gain.
    let env = sosfiltfilt_f32(&spec.video_env_post_filter, raw_env);
    let env_mean = sum_algebraic(&env) / env.len() as f32;
    let env_all_nonzero = env.iter().all(|&value| value != 0.0);

    if env_all_nonzero {
        if let Some(high_boost_value) = spec.video_high_boost_value {
            let rf_top = spec
                .video_rf_top_fft_gain
                .as_ref()
                .expect("the high boost band is built with its gain");
            // The zero-phase band extraction is a real spectrum gain, applied
            // to the RF spectrum already in hand; only the per-sample envelope
            // gain below needs the time domain.
            spectrum_times_real(spectrum_a, rf_spectrum, rf_top);
            irfft_into(spectrum_a, real_a, c2r, scratch);
            // The per-sample gain numerator is constant across the block, so
            // fold it into a single scale and only divide by the envelope level
            // per sample.
            let gain_numerator = env_mean * 0.9 * high_boost_value;
            for (sample, &level) in real_a.iter_mut().zip(&env) {
                *sample *= gain_numerator / level;
            }
            rfft_into(real_a, spectrum_a, r2c, scratch);
            for (sample, &boost) in rf_spectrum.iter_mut().zip(spectrum_a.iter()) {
                *sample += boost;
            }
            // The high boost rewrote the RF spectrum; recompute the analytic
            // signal.
            analytic_signal(spec, rf_spectrum, analytic, raw_env, complex_fft_scratch);
        }
    } else {
        tracing::warn!("RF signal is weak. Is your deck tracking properly?");
    }

    // The demod is recentered by `sys_ire0` (the 0-IRE carrier frequency) so the
    // whole block-level luma chain runs near zero instead of on a ~4 MHz DC
    // pedestal; the offset is added back to the stored luma channels at the end.
    // This keeps the IIR/FFT filtering well-conditioned (the pedestal would
    // otherwise dominate the small high-frequency detail the filters extract).
    let ire0 = spec.sys_ire0;
    unwrap_hilbert(analytic, demod, spec.freq_hz(), ire0);

    // The diff-demod spike check compares against an absolute-Hz threshold;
    // shift it into the recentered domain by the same `ire0`.
    let diff_demod_check_value = iretohz(ire0, spec.sys_hz_ire, 100.0) * 2.0 - ire0;
    if !spec.video_disable_diff_demod && max_excluding_edges(demod, 20) > diff_demod_check_value {
        let hilbert_diffed = ediff1d_complex_to_begin_zero(analytic);
        unwrap_hilbert(&hilbert_diffed, real_a, spec.freq_hz(), ire0);
        replace_spikes(demod, real_a, diff_demod_check_value, 8, 30);
    }

    // The video-EQ and chroma-trap stages are only active for a few formats.
    // The EQ (sharpness) adds back a zero-phase highpass of the demod, which is
    // a real |H|^2 spectrum gain folded into one r2c/c2r round trip; the edge
    // ringing this trades against the time-domain cascade lands in the
    // BLOCKCUT margins, which are discarded.
    if let Some(fft_gain) = spec.video_eq_fft_gain.as_ref() {
        rfft_into(demod, spectrum_a, r2c, scratch);
        for (sample, &gain) in spectrum_a.iter_mut().zip(fft_gain) {
            *sample = Complex32::new(sample.re * gain, sample.im * gain);
        }
        irfft_into(spectrum_a, demod, c2r, scratch);
    }

    if let Some(chroma_trap) = &spec.video_chroma_trap {
        *demod = chroma_trap.work(demod);
    }

    // The raw-tbc export emits the demod itself, so it transforms a copy; the
    // common path lets the transform consume the demod buffer.
    let demod_fft = &mut *rf_spectrum;
    if spec.rf_export_raw_tbc {
        real_a.copy_from_slice(demod);
        rfft_into(real_a, demod_fft, r2c, scratch);
    } else {
        rfft_into(demod, demod_fft, r2c, scratch);
    }
    let out_video_fft = spectrum_a;
    spectrum_times_filter(out_video_fft, demod_fft, &spec.video_filter);

    // The nonlinear and sub-deemphasis stages share the high-passed video: its
    // spectrum is taken before the out_video inverse consumes out_video_fft.
    let hf_part = real_b;
    let need_hf = spec.video_nldeemp_enabled || spec.video_subdeemp_enabled;
    if need_hf {
        let highpass = spec
            .video_nl_high_pass_f
            .as_ref()
            .expect("the nonlinear high-pass is built with the nonlinear deemphasis");
        let high_pass_fft = &mut *spectrum_b;
        spectrum_times_filter(high_pass_fft, out_video_fft, highpass);
        if spec.video_subdeemp_enabled {
            // The analytic signal's real part is the high-passed signal itself
            // and its imaginary part the Hilbert transform, the inverse of the
            // spectrum rotated by -i on the interior bins (DC and Nyquist carry
            // none), so both come out of the half-spectrum c2r transform
            // instead of a full-length complex inverse of the one-sided
            // spectrum.
            let hilbert_fft = &mut *spectrum_c;
            for (out, bin) in hilbert_fft.iter_mut().zip(high_pass_fft.iter()) {
                *out = Complex32::new(bin.im, -bin.re);
            }
            hilbert_fft[0] = Complex32::new(0.0, 0.0);
            hilbert_fft[n / 2] = Complex32::new(0.0, 0.0);
            irfft_into(hilbert_fft, real_c, c2r, scratch);
        }
        irfft_into(high_pass_fft, hf_part, c2r, scratch);
    }

    let out_video = real_a;
    irfft_into(out_video_fft, out_video, c2r, scratch);

    if spec.video_nldeemp_enabled {
        // Clamped and subtracted in one pass, so `hf_part` is read once.
        for (sample, &hf) in out_video.iter_mut().zip(hf_part.iter()) {
            *sample -= hf.clamp(
                spec.decoder_nonlinear_highpass_limit_l,
                spec.decoder_nonlinear_highpass_limit_h,
            );
        }
    }

    if spec.video_subdeemp_enabled {
        sub_deemphasis(spec, out_video, hf_part, real_c);
    }

    if let Some(sos) = spec.video_fsc_notch.as_ref() {
        *out_video = sosfiltfilt_f32(sos, out_video);
    }

    let out_video05_fft = spectrum_b;
    spectrum_times_filter(out_video05_fft, demod_fft, &spec.video05_filter);
    let out_video05 = real_c;
    irfft_unscaled_into(out_video05_fft, out_video05, c2r, scratch);

    // For the raw-tbc export path the demodulated signal is emitted directly;
    // otherwise the filtered video is used.
    let output_video: &[f32] = if spec.rf_export_raw_tbc {
        demod
    } else {
        out_video
    };
    // The luma channels carry the recentered demod; restore the absolute-Hz
    // pedestal here, as they leave the block, so the rest of the pipeline
    // (levels, scaling, output) is unchanged. The envelope is amplitude data and
    // was never recentered. The half-rate video is delayed by its filter, so
    // it is read rolled back by that offset, and still needs its `1/n` scale.
    for (dst, &v) in out.demod.iter_mut().zip(&output_video[kept.clone()]) {
        *dst = v + ire0;
    }
    let (head, tail) = rolled_left_range(
        out_video05,
        DecoderSpec::VIDEO05_FILTER_OFFSET,
        kept.clone(),
    );
    for (dst, &v) in out.demod_05.iter_mut().zip(head.iter().chain(tail)) {
        *dst = v * inv_scale + ire0;
    }
    out.envelope.copy_from_slice(&env[kept]);
}
