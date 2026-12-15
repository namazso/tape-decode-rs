//! Decoding of one mono FLAC frame straight to normalized `f32` samples.
//!
//! The reader hands over whole frames and only those whose CRC-16 matched,
//! so the decode checks just that a frame is one it can decode (one
//! channel at the stream's bit depth, subframes of known types) and that
//! its subframe ends where the frame does.
//!
//! Each sample is restored from its residual as soon as the residual is
//! decoded: the bit reader and the predictor are two serial dependency
//! chains, and one loop over both lets the core run them side by side.

use anyhow::{bail, ensure, Context as _, Result};

/// Decodes the frames of a mono stream to `f32` samples normalized to
/// ~[-1, 1].
pub struct FrameDecoder {
    bits: u32,
    scale: f32,
}

impl FrameDecoder {
    /// A decoder for a stream of `bits` (1 to 32) bits per sample.
    pub fn new(bits: u32) -> Self {
        assert!(
            (1..=32).contains(&bits),
            "FLAC bit depth {bits} out of range"
        );
        Self {
            bits,
            scale: 1.0 / ((1u64 << (bits - 1)) as f32),
        }
    }

    /// Decode `frame`, from its sync code through its CRC-16, into `out`,
    /// which holds as many samples as the frame.
    pub fn decode(&self, frame: &[u8], out: &mut [f32]) -> Result<()> {
        let (block_len, header_len) = read_header(frame, self.bits)?;
        ensure!(
            block_len == out.len(),
            "FLAC frame of {block_len} samples where {} were expected",
            out.len()
        );
        let mut reader = BitReader::new(frame, header_len);
        read_subframe(&mut reader, self.bits, self.scale, out)?;
        // The subframe is padded to a byte boundary, then the CRC-16 ends
        // the frame.
        ensure!(
            reader.consumed_bits().div_ceil(8) == frame.len() - 2,
            "FLAC subframe does not end where its frame does"
        );
        Ok(())
    }
}

/// Parse the frame header. Returns the samples in the frame and the bytes
/// the header takes.
fn read_header(frame: &[u8], bits: u32) -> Result<(usize, usize)> {
    let byte = |pos: usize| {
        frame
            .get(pos)
            .copied()
            .context("truncated FLAC frame header")
    };
    ensure!(
        byte(0)? == 0xFF && byte(1)? & 0xFE == 0xF8,
        "FLAC frame does not start with a sync code"
    );
    let codes = byte(2)?;
    let format = byte(3)?;
    ensure!(
        format >> 4 == 0,
        "only mono FLAC is supported, found a frame with channel assignment {}",
        format >> 4
    );
    let frame_bits = match (format >> 1) & 7 {
        0 => bits,
        1 => 8,
        2 => 12,
        4 => 16,
        5 => 20,
        6 => 24,
        7 => 32,
        code => bail!("FLAC frame has reserved bit depth code {code}"),
    };
    ensure!(
        frame_bits == bits,
        "FLAC frame of {frame_bits} bits per sample in a {bits}-bit stream"
    );
    // The frame or sample number, UTF-8 coded.
    let mut pos = 4 + match byte(4)?.leading_ones() {
        0 => 1,
        len @ 2..=7 => len as usize,
        _ => bail!("FLAC frame header has an invalid frame number"),
    };
    let block_len = match codes >> 4 {
        0 => bail!("FLAC frame header has reserved block size code 0"),
        1 => 192,
        code @ 2..=5 => 576 << (code - 2),
        6 => {
            pos += 1;
            usize::from(byte(pos - 1)?) + 1
        }
        7 => {
            pos += 2;
            usize::from(u16::from_be_bytes([byte(pos - 2)?, byte(pos - 1)?])) + 1
        }
        code => 256 << (code - 8),
    };
    pos += match codes & 0xF {
        12 => 1,
        13 | 14 => 2,
        15 => bail!("FLAC frame header has invalid sample rate code 15"),
        _ => 0,
    };
    // The CRC-8 ends the header; the CRC-16 ends the frame.
    pos += 1;
    ensure!(pos + 2 <= frame.len(), "truncated FLAC frame");
    Ok((block_len, pos))
}

/// Decode a subframe of `bits` bits per sample into `out`, scaling its
/// samples by `scale`.
fn read_subframe(reader: &mut BitReader, bits: u32, scale: f32, out: &mut [f32]) -> Result<()> {
    let header = reader.read(8);
    ensure!(header & 0x80 == 0, "FLAC subframe padding bit is set");
    let wasted = if header & 1 == 1 {
        reader.read_unary()? + 1
    } else {
        0
    };
    ensure!(
        wasted < bits,
        "FLAC subframe wastes {wasted} of its {bits} bits per sample"
    );
    let bits = bits - wasted;
    // Wasted bits shift the samples left, a power of two the scale takes.
    let scale = scale * (1u64 << wasted) as f32;
    match (header >> 1) & 0x3F {
        0 => {
            let value = sign_extend(reader.read(bits), bits);
            out.fill(value as f32 * scale);
        }
        1 => {
            for sample in out {
                *sample = sign_extend(reader.read(bits), bits) as f32 * scale;
            }
        }
        kind @ 8..=12 => {
            let coefs: &[i64] = match kind - 8 {
                0 => &[],
                1 => &[1],
                2 => &[2, -1],
                3 => &[3, -3, 1],
                _ => &[4, -6, 4, -1],
            };
            let warmup = read_warmup(reader, bits, coefs.len(), scale, out)?;
            restore(reader, coefs, 0, &warmup, scale, out)?;
        }
        kind @ 32..=63 => {
            let order = kind as usize - 31;
            let warmup = read_warmup(reader, bits, order, scale, out)?;
            let precision = reader.read(4) + 1;
            ensure!(
                precision <= 15,
                "FLAC LPC coefficient precision is the reserved value"
            );
            let shift = sign_extend(reader.read(5), 5);
            ensure!(
                shift >= 0,
                "FLAC LPC with a negative shift is not supported"
            );
            let mut coefs = [0; 32];
            for coef in &mut coefs[..order] {
                *coef = i64::from(sign_extend(reader.read(precision), precision));
            }
            restore(reader, &coefs[..order], shift as u32, &warmup, scale, out)?;
        }
        kind => bail!("FLAC subframe has reserved type {kind}"),
    }
    Ok(())
}

/// Sign-extend the low `bits` (at most 32) bits of `value`.
fn sign_extend(value: u32, bits: u32) -> i32 {
    // A shift by 32 is one by 0, which leaves a 0- or 32-bit value as it is.
    let shift = (32 - bits) % 32;
    ((value << shift) as i32) >> shift
}

/// Read the `order` verbatim samples that start a predicted subframe into
/// `out` and return them, the latest first.
fn read_warmup(
    reader: &mut BitReader,
    bits: u32,
    order: usize,
    scale: f32,
    out: &mut [f32],
) -> Result<[i64; 32]> {
    ensure!(order <= out.len(), "FLAC predictor longer than its block");
    let mut warmup = [0; 32];
    for (i, sample) in out[..order].iter_mut().enumerate() {
        let value = sign_extend(reader.read(bits), bits);
        *sample = value as f32 * scale;
        warmup[order - 1 - i] = i64::from(value);
    }
    Ok(warmup)
}

/// Decode the residual after the warmup and restore the rest of `out`
/// with the predictor `coefs` (the first for the latest sample).
fn restore(
    reader: &mut BitReader,
    coefs: &[i64],
    shift: u32,
    warmup: &[i64; 32],
    scale: f32,
    out: &mut [f32],
) -> Result<()> {
    macro_rules! by_order {
        ($($n:literal)*) => {
            match coefs.len() {
                $($n => read_residual::<$n>(reader, coefs, shift, warmup, scale, out),)*
                // Longer predictors are rare: two padded with zero
                // coefficients serve them all.
                13..=16 => read_residual::<16>(reader, coefs, shift, warmup, scale, out),
                _ => read_residual::<32>(reader, coefs, shift, warmup, scale, out),
            }
        };
    }
    by_order!(0 1 2 3 4 5 6 7 8 9 10 11 12)
}

/// A linear predictor of order `N` and its history, held in registers.
#[derive(Clone, Copy)]
struct Predictor<const N: usize> {
    coefs: [i64; N],
    shift: u32,
    /// `history[j]` is the sample `j + 1` before the next.
    history: [i64; N],
    /// The prediction for the next sample before its term for the latest
    /// sample, summed ahead so that only that term waits on the latest.
    partial: i64,
}

impl<const N: usize> Predictor<N> {
    /// The predictor `coefs` (at most `N`, padded with zeros) after the
    /// samples `warmup`, the latest first.
    fn new(coefs: &[i64], shift: u32, warmup: &[i64; 32]) -> Self {
        let mut padded = [0; N];
        padded[..coefs.len()].copy_from_slice(coefs);
        let history: [i64; N] = warmup[..N].try_into().expect("N is at most 32");
        let partial = (1..N).map(|j| padded[j] * history[j]).sum();
        Self {
            coefs: padded,
            shift,
            history,
            partial,
        }
    }

    /// The next sample, from its residual.
    #[inline(always)]
    fn restore(&mut self, residual: i32) -> i64 {
        if N == 0 {
            return i64::from(residual);
        }
        // Wrapping arithmetic: a valid stream never overflows, and a
        // damaged one that passed its CRC must not panic.
        let sum = self
            .partial
            .wrapping_add(self.coefs[0].wrapping_mul(self.history[0]));
        let sample = i64::from(residual).wrapping_add(sum >> self.shift);
        let mut partial = 0i64;
        for j in 1..N {
            partial = partial.wrapping_add(self.coefs[j].wrapping_mul(self.history[j - 1]));
        }
        self.partial = partial;
        for j in (1..N).rev() {
            self.history[j] = self.history[j - 1];
        }
        self.history[0] = sample;
        sample
    }
}

/// Decode the residual after the warmup and restore the rest of `out`
/// with a predictor of order `N` (at least that of `coefs`).
fn read_residual<const N: usize>(
    reader: &mut BitReader,
    coefs: &[i64],
    shift: u32,
    warmup: &[i64; 32],
    scale: f32,
    out: &mut [f32],
) -> Result<()> {
    let order = coefs.len();
    let mut predictor = Predictor::<N>::new(coefs, shift, warmup);
    let param_bits = match reader.read(2) {
        0 => 4,
        1 => 5,
        _ => bail!("FLAC residual has a reserved coding method"),
    };
    let partition_order = reader.read(4);
    let partition_len = out.len() >> partition_order;
    ensure!(
        partition_len << partition_order == out.len() && order <= partition_len,
        "FLAC residual partitions do not fit the block"
    );
    let escape = (1 << param_bits) - 1;
    let mut start = order;
    for end in (partition_len..=out.len()).step_by(partition_len) {
        let partition = &mut out[start..end];
        let param = reader.read(param_bits);
        if param == escape {
            let bits = reader.read(5);
            for sample in partition {
                let residual = sign_extend(reader.read(bits), bits);
                *sample = predictor.restore(residual) as f32 * scale;
            }
        } else {
            reader.read_rice(param, &mut predictor, scale, partition)?;
        }
        start = end;
    }
    Ok(())
}

/// An MSB-first bit reader over a frame, refilled eight bytes at a time.
/// Reads past the frame see zero bits; the caller checks where reading
/// ended.
#[derive(Clone, Copy)]
struct BitReader<'a> {
    data: &'a [u8],
    /// The next byte not yet in `bits`.
    pos: usize,
    /// The next `len` bits, from the top. Bits below them are zero or the
    /// bytes that follow.
    bits: u64,
    /// Valid bits in `bits`, at most 63.
    len: u32,
}

impl<'a> BitReader<'a> {
    fn new(data: &'a [u8], pos: usize) -> Self {
        Self {
            data,
            pos,
            bits: 0,
            len: 0,
        }
    }

    /// Bits read so far, from the start of the data.
    fn consumed_bits(&self) -> usize {
        self.pos * 8 - self.len as usize
    }

    /// Fill `bits` to at least 56 valid bits.
    #[inline(always)]
    fn refill(&mut self) {
        if let Some(bytes) = self.data.get(self.pos..self.pos + 8) {
            let word = u64::from_be_bytes(bytes.try_into().expect("eight bytes"));
            self.bits |= word >> self.len;
            self.pos += (63 - self.len as usize) >> 3;
            self.len |= 56;
        } else {
            self.refill_tail();
        }
    }

    #[cold]
    fn refill_tail(&mut self) {
        while self.len <= 55 {
            let byte = self.data.get(self.pos).copied().unwrap_or(0);
            self.bits |= u64::from(byte) << (56 - self.len);
            self.pos += 1;
            self.len += 8;
        }
    }

    #[inline(always)]
    fn consume(&mut self, count: u32) {
        self.bits <<= count;
        self.len -= count;
    }

    /// Read `count` (at most 32) bits.
    #[inline(always)]
    fn read(&mut self, count: u32) -> u32 {
        self.refill();
        let value = (self.bits >> 1 >> (63 - count)) as u32;
        self.consume(count);
        value
    }

    /// Read a unary code: the zeros before the next one bit.
    fn read_unary(&mut self) -> Result<u32> {
        let mut zeros = 0;
        loop {
            self.refill();
            let lead = self.bits.leading_zeros();
            if lead < self.len {
                self.consume(lead + 1);
                return Ok(zeros + lead);
            }
            zeros += self.len;
            self.consume(self.len);
            ensure!(
                self.pos <= self.data.len() + 8,
                "FLAC unary code runs past its frame"
            );
        }
    }

    /// Read Rice-coded residuals of parameter `param` (at most 30) and
    /// restore `out` from them with `predictor`.
    fn read_rice<const N: usize>(
        &mut self,
        param: u32,
        predictor: &mut Predictor<N>,
        scale: f32,
        out: &mut [f32],
    ) -> Result<()> {
        // Local copies stay in registers across the loop.
        let mut reader = *self;
        let mut local = *predictor;
        reader.read_rice_local(param, &mut local, scale, out)?;
        *self = reader;
        *predictor = local;
        Ok(())
    }

    #[inline(always)]
    fn read_rice_local<const N: usize>(
        &mut self,
        param: u32,
        predictor: &mut Predictor<N>,
        scale: f32,
        out: &mut [f32],
    ) -> Result<()> {
        // Refill once for a group of codes that almost always fits: the
        // load then issues a group ahead, and the branch that leaves the
        // group follows the predictable count rather than the data.
        let group = (56 / (param + 8)).clamp(1, 4) as usize;
        for group in out.chunks_mut(group) {
            self.refill();
            for sample in group {
                let quotient = self.bits.leading_zeros();
                let code_len = quotient + 1 + param;
                let folded = if code_len <= self.len {
                    // The stop bit followed by the remainder.
                    let tail = (self.bits >> (64 - code_len)) as u32;
                    self.consume(code_len);
                    (quotient << param) | (tail ^ (1 << param))
                } else {
                    let quotient = self.read_unary()?;
                    (quotient << param) | self.read(param)
                };
                let residual = (folded >> 1) as i32 ^ -((folded & 1) as i32);
                *sample = predictor.restore(residual) as f32 * scale;
            }
        }
        Ok(())
    }
}
