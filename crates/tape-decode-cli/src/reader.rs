use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

use anyhow::{bail, Context as _, Result};

use crate::readahead::ReadAhead;

/// Input encoding. The integer formats are centered and normalized to about
/// [-1, 1] (`U8` by 127.5, `S16LE` by 32768), `F32LE` is passed through
/// verbatim; `Flac` is decoded by [`crate::flac`].
#[derive(Clone, Copy, Debug)]
pub enum SampleFormat {
    U8,
    S8,
    S16LE,
    U16LE,
    F32LE,
    Flac,
}

/// How one on-disk sample is sized and widened to `f32`. Implemented by a
/// zero-sized marker per [`SampleFormat`] so the per-sample widening loop is
/// monomorphized into [`Source`] with no runtime branch on the format.
trait SampleEncoding: Send {
    /// Bytes occupied by one sample on disk.
    const BYTES: usize;
    /// Widen `bytes` (exactly `out.len() * BYTES` long) into `out`.
    fn widen(bytes: &[u8], out: &mut [f32]);
}

/// One unsigned byte per sample, centered and normalized to ~[-1, 1].
struct U8Sample;
impl SampleEncoding for U8Sample {
    const BYTES: usize = 1;
    fn widen(bytes: &[u8], out: &mut [f32]) {
        const MID: f32 = 127.5;
        const INV: f32 = 1.0 / 127.5;
        for (dst, &byte) in out.iter_mut().zip(bytes) {
            *dst = (f32::from(byte) - MID) * INV;
        }
    }
}

/// One signed byte per sample, normalized to ~[-1, 1].
struct S8Sample;
impl SampleEncoding for S8Sample {
    const BYTES: usize = 1;
    fn widen(bytes: &[u8], out: &mut [f32]) {
        const INV: f32 = 1.0 / 128.0;
        for (dst, &byte) in out.iter_mut().zip(bytes) {
            *dst = f32::from(byte as i8) * INV;
        }
    }
}

/// One little-endian `i16` per sample, normalized to ~[-1, 1].
struct S16Sample;
impl SampleEncoding for S16Sample {
    const BYTES: usize = 2;
    fn widen(bytes: &[u8], out: &mut [f32]) {
        const INV: f32 = 1.0 / 32768.0;
        for (dst, word) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            *dst = f32::from(i16::from_le_bytes([word[0], word[1]])) * INV;
        }
    }
}

/// One little-endian `u16` per sample, centered and normalized to ~[-1, 1].
struct U16Sample;
impl SampleEncoding for U16Sample {
    const BYTES: usize = 2;
    fn widen(bytes: &[u8], out: &mut [f32]) {
        const MID: f32 = 32767.5;
        const INV: f32 = 1.0 / 32767.5;
        for (dst, word) in out.iter_mut().zip(bytes.chunks_exact(2)) {
            *dst = (f32::from(u16::from_le_bytes([word[0], word[1]])) - MID) * INV;
        }
    }
}

/// One little-endian `f32` per sample, passed through verbatim.
struct F32Sample;
impl SampleEncoding for F32Sample {
    const BYTES: usize = 4;
    fn widen(bytes: &[u8], out: &mut [f32]) {
        for (dst, word) in out.iter_mut().zip(bytes.chunks_exact(4)) {
            *dst = f32::from_le_bytes([word[0], word[1], word[2], word[3]]);
        }
    }
}

/// Bytes a raw input reads at a time: big sequential reads.
const RAW_READ_BYTES: usize = 8 << 20;

/// Streams raw input as `f32` samples. Templated over the [`SampleEncoding`]
/// (width and widening) so the widening loop is monomorphized; seeking is
/// direct on a file and by reading forward on a pipe.
struct Source<F: SampleEncoding> {
    input: ReadAhead,
    // Reusable byte scratch so a read does not allocate per call.
    bytes: Vec<u8>,
    spares: SpareBuffers,
    _format: PhantomData<F>,
}

impl<F: SampleEncoding> SampleSource for Source<F> {
    fn read_chunk(&mut self) -> Result<Vec<f32>> {
        self.bytes.resize(RAW_READ_BYTES, 0);
        let filled = read_full(&mut self.input, &mut self.bytes)?;
        let mut samples = self.spares.take(filled / F::BYTES);
        F::widen(&self.bytes[..samples.len() * F::BYTES], &mut samples);
        Ok(samples)
    }

    fn spares(&self) -> &SpareBuffers {
        &self.spares
    }

    fn is_seekable(&self) -> bool {
        self.input.is_seekable()
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        let target = sample
            .checked_mul(F::BYTES as u64)
            .context("seek offset is too large for input sample width")?;
        if self.input.is_seekable() {
            // Seekable files reposition directly, in either direction.
            self.input
                .seek(SeekFrom::Start(target))
                .context("failed to seek input")?;
        } else {
            // A forward-only pipe reaches a forward target by reading and
            // discarding; one that ends first is at its end, which the next
            // read reports. A backward target is an error.
            let pos = self.input.position();
            if target < pos {
                bail!("cannot seek backward on a non-seekable input (stdin)");
            }
            io::copy(&mut (&mut self.input).take(target - pos), &mut io::sink())
                .context("failed to read input")?;
        }
        Ok(())
    }
}

/// Fill `buf` from `input`, short only at the end of input; returns the
/// bytes read.
pub(crate) fn read_full(input: &mut impl Read, buf: &mut [u8]) -> io::Result<usize> {
    let mut filled = 0;
    while filled < buf.len() {
        match input.read(&mut buf[filled..]) {
            Ok(0) => break,
            Ok(read) => filled += read,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
            Err(error) => return Err(error),
        }
    }
    Ok(filled)
}

/// Streams the input as `f32` samples and seeks by sample index, hiding the
/// on-disk [`SampleFormat`] and whether the source is a seekable file or a
/// forward-only pipe.
pub trait SampleSource: Send {
    /// The next samples, in a buffer of their own that the caller keeps;
    /// empty at the end of input. A trailing partial sample at EOF is
    /// dropped. Sequential-only, valid on pipes.
    fn read_chunk(&mut self) -> Result<Vec<f32>>;
    /// Where the buffers `read_chunk` returned go back once read.
    fn spares(&self) -> &SpareBuffers;
    /// Whether the input can be repositioned backward (a regular file rather
    /// than a pipe).
    fn is_seekable(&self) -> bool;
    /// Seek to absolute sample `sample`. An input that ends before it is left
    /// at its end, which the next `read_chunk` reports.
    fn seek_samples(&mut self, sample: u64) -> Result<()>;
}

/// Open `input` as a sample source in the given `format`: a regular,
/// seekable file, or a forward-only pipe such as standard input. Raw
/// formats are widened directly; `Flac` is decoded by [`crate::flac`].
pub fn open_source(file: File, format: SampleFormat) -> Result<Box<dyn SampleSource>> {
    let input = ReadAhead::new(file);
    match format {
        SampleFormat::U8 => raw::<U8Sample>(input),
        SampleFormat::S8 => raw::<S8Sample>(input),
        SampleFormat::S16LE => raw::<S16Sample>(input),
        SampleFormat::U16LE => raw::<U16Sample>(input),
        SampleFormat::F32LE => raw::<F32Sample>(input),
        SampleFormat::Flac => crate::flac::open(input),
    }
}

/// `input` as a raw stream of fixed-width samples.
fn raw<F: SampleEncoding + 'static>(input: ReadAhead) -> Result<Box<dyn SampleSource>> {
    Ok(Box::new(Source::<F> {
        input,
        bytes: Vec::new(),
        spares: SpareBuffers::default(),
        _format: PhantomData,
    }))
}

/// Sample buffers handed back once read, for the source to fill again: a
/// fresh buffer's pages would be faulted in and zeroed anew.
#[derive(Clone, Default)]
pub struct SpareBuffers(Arc<Mutex<Vec<Vec<f32>>>>);

/// Spare buffers kept; more are freed. Enough to bridge the reads between
/// the drops of a decode's consumed input.
const SPARE_BUFFERS: usize = 64;

impl SpareBuffers {
    /// Keep `buffer` to fill again.
    pub fn give(&self, buffer: Vec<f32>) {
        let mut spares = self.0.lock().unwrap();
        if spares.len() < SPARE_BUFFERS {
            spares.push(buffer);
        }
    }

    /// A buffer of `len` samples to fill, of unspecified contents.
    pub fn take(&self, len: usize) -> Vec<f32> {
        let mut buffer = self.0.lock().unwrap().pop().unwrap_or_default();
        // A buffer of the same length, the usual case, is not written.
        buffer.truncate(len);
        buffer.resize(len, 0.0);
        buffer
    }
}

/// Wraps a boxed [`SampleSource`], forwarding reads and seeks to it. The concrete
/// stream and sample format are baked into the boxed source by [`open_source`],
/// so this layer is format- and transport-agnostic.
pub struct DecodeReader {
    source: Box<dyn SampleSource>,
}

impl DecodeReader {
    pub fn new(source: Box<dyn SampleSource>) -> Self {
        Self { source }
    }

    pub fn read_chunk(&mut self) -> Result<Vec<f32>> {
        self.source.read_chunk().context("failed to read input")
    }

    pub fn spares(&self) -> SpareBuffers {
        self.source.spares().clone()
    }

    pub fn is_seekable(&self) -> bool {
        self.source.is_seekable()
    }

    pub fn seek_samples(&mut self, sample: u64) -> Result<()> {
        self.source.seek_samples(sample)
    }
}
