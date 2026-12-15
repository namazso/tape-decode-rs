//! FLAC input. symphonia reads the container and splits it into frames;
//! [`frame`] decodes them to `f32` samples behind the same [`SampleSource`]
//! interface as the raw formats, handing each job's buffer on as a chunk. Signed integer FLAC samples are normalized
//! to ~[-1, 1], so a 16-bit FLAC reads identically to the equivalent raw
//! `s16` capture. File-backed input seeks via symphonia's binary search;
//! stdin can only skip forward by decoding.
//!
//! FLAC frames decode independently, so the packets are read in order and
//! decoded in batches by a few threads, ahead of the reads that take their
//! samples.

use std::collections::VecDeque;
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::thread;

use anyhow::{bail, Context as _, Result};
use symphonia_bundle_flac::FlacReader;
use symphonia_core::codecs::CodecParameters;
use symphonia_core::errors::{Error, SeekErrorKind};
use symphonia_core::formats::{FormatOptions, FormatReader, SeekMode, SeekTo};
use symphonia_core::packet::Packet;
use symphonia_core::io::MediaSourceStream;
use symphonia_core::units::Timestamp;

use crate::readahead::ReadAhead;
use crate::reader::{SampleSource, SpareBuffers};

mod frame;

use frame::FrameDecoder;

/// Decode `source` (a seekable file or a forward-only pipe) as a FLAC sample
/// source.
pub fn open(source: ReadAhead) -> Result<Box<dyn SampleSource>> {
    Ok(Box::new(FlacSource::new(source)?))
}

/// Packets decoded as one job: enough that handing a job to a thread costs
/// little against decoding it.
const PACKETS_PER_JOB: usize = 64;
/// Jobs handed to each decode thread ahead of the reads.
const JOBS_IN_FLIGHT_PER_THREAD: usize = 2;

/// Threads decoding packets: a few on any machine, more where there are
/// cores to decode the input as fast as many threads consume it.
fn decode_threads() -> usize {
    thread::available_parallelism().map_or(3, |cores| (cores.get() / 3).clamp(2, 8))
}

/// Consecutive packets to decode, and where their samples go.
type DecodeJob = (Vec<Packet>, SyncSender<Decoded>);
/// The samples of a job's packets up to the first that failed to decode, and
/// that failure.
type Decoded = (Vec<f32>, Result<()>);

/// A decode thread's loop: decode each packet to normalized `f32` samples,
/// until the source drops its job sender.
fn decode_packets(decoder: FrameDecoder, jobs: Receiver<DecodeJob>, spares: &SpareBuffers) {
    for (packets, result) in jobs {
        let len = packets.iter().map(|packet| packet.dur.get() as usize).sum();
        let mut samples = spares.take(len);
        let mut decoded_len = 0;
        let mut decoded = Ok(());
        for packet in &packets {
            let end = decoded_len + packet.dur.get() as usize;
            decoded = decoder.decode(&packet.data, &mut samples[decoded_len..end]);
            if decoded.is_err() {
                break;
            }
            decoded_len = end;
        }
        samples.truncate(decoded_len);
        // A source that seeked away no longer wants the samples.
        let _ = result.send((samples, decoded.context("FLAC decode error")));
    }
}

struct FlacSource {
    reader: FlacReader<'static>,
    track_id: u32,
    spares: SpareBuffers,
    /// Job queues of the decode threads, taken in turn.
    decoders: Vec<SyncSender<DecodeJob>>,
    next_decoder: usize,
    /// The samples of the jobs being decoded, in stream order.
    in_flight: VecDeque<Receiver<Decoded>>,
    /// The decode failure to report once the samples before it are read.
    failure: Option<anyhow::Error>,
    /// Set once the reader has no more packets.
    packets_ended: bool,
    /// Whether the source supports real seeking (a regular file); pipes can only
    /// skip forward by decoding.
    seekable: bool,
    /// Samples in the stream, when its header states them.
    num_frames: Option<u64>,
    /// Decoded samples of the current job not yet returned.
    pending: Vec<f32>,
    pending_pos: usize,
    /// Absolute index of the next sample `read` will return.
    position: u64,
    eof: bool,
}

impl FlacSource {
    fn new(source: ReadAhead) -> Result<Self> {
        let seekable = source.is_seekable();
        let mss = MediaSourceStream::new(Box::new(source), Default::default());
        let reader =
            FlacReader::try_new(mss, FormatOptions::default()).context("failed to read FLAC")?;

        let (track_id, num_frames, params) = {
            let track = reader.tracks().first().context("FLAC has no tracks")?;
            let params = track
                .codec_params
                .as_ref()
                .and_then(CodecParameters::audio)
                .context("FLAC track is not audio")?
                .clone();
            (track.id, track.num_frames, params)
        };

        let bits = params
            .bits_per_sample
            .context("FLAC stream info missing bits per sample")?;
        if !(1..=32).contains(&bits) {
            bail!("unsupported FLAC bit depth: {bits}");
        }
        let channels = params.channels.as_ref().map_or(1, |c| c.count());
        if channels != 1 {
            bail!("only mono FLAC input is supported, found {channels} channels");
        }

        let spares = SpareBuffers::default();
        let decoders = (0..decode_threads())
            .map(|_| {
                let (jobs_tx, jobs) = sync_channel(JOBS_IN_FLIGHT_PER_THREAD);
                let spares = spares.clone();
                thread::spawn(move || decode_packets(FrameDecoder::new(bits), jobs, &spares));
                jobs_tx
            })
            .collect();

        Ok(Self {
            reader,
            track_id,
            spares,
            decoders,
            next_decoder: 0,
            in_flight: VecDeque::new(),
            packets_ended: false,
            failure: None,
            seekable,
            num_frames,
            pending: Vec::new(),
            pending_pos: 0,
            position: 0,
            eof: false,
        })
    }

    /// Hand jobs to the decode threads until each has its share in flight or
    /// the packets end.
    fn dispatch(&mut self) -> Result<()> {
        let in_flight = JOBS_IN_FLIGHT_PER_THREAD * self.decoders.len();
        while !self.packets_ended && self.in_flight.len() < in_flight {
            let mut packets = Vec::with_capacity(PACKETS_PER_JOB);
            while packets.len() < PACKETS_PER_JOB {
                let Some(packet) = self.reader.next_packet().context("FLAC read error")? else {
                    self.packets_ended = true;
                    break;
                };
                if packet.track_id == self.track_id {
                    packets.push(packet);
                }
            }
            if packets.is_empty() {
                break;
            }
            let (result_tx, result) = sync_channel(1);
            self.decoders[self.next_decoder]
                .send((packets, result_tx))
                .expect("the FLAC decode threads live as long as the source");
            self.next_decoder = (self.next_decoder + 1) % self.decoders.len();
            self.in_flight.push_back(result);
        }
        Ok(())
    }

    /// Take the next decoded job into `pending`. Returns false at end of
    /// input.
    fn decode_next(&mut self) -> Result<bool> {
        loop {
            if let Some(failure) = self.failure.take() {
                return Err(failure);
            }
            self.dispatch()?;
            let Some(result) = self.in_flight.pop_front() else {
                self.eof = true;
                return Ok(false);
            };
            let (samples, outcome) = result
                .recv()
                .expect("a FLAC decode thread answers every job");
            self.failure = outcome.err();
            self.pending = samples;
            if self.pending.is_empty() {
                continue;
            }
            self.pending_pos = 0;
            return Ok(true);
        }
    }

    /// Ensure `pending` has unconsumed samples, decoding if needed. False at EOF.
    fn fill(&mut self) -> Result<bool> {
        if self.pending_pos < self.pending.len() {
            return Ok(true);
        }
        if self.eof {
            return Ok(false);
        }
        self.decode_next()
    }

    /// Drop samples until `position` reaches `target` (forward only), or the
    /// input ends first.
    fn skip_to(&mut self, target: u64) -> Result<()> {
        while self.position < target {
            if !self.fill()? {
                break;
            }
            let avail = self.pending.len() - self.pending_pos;
            let n = avail.min((target - self.position) as usize);
            self.pending_pos += n;
            self.position += n as u64;
        }
        Ok(())
    }
}

impl SampleSource for FlacSource {
    fn read_chunk(&mut self) -> Result<Vec<f32>> {
        if !self.fill()? {
            return Ok(Vec::new());
        }
        let mut samples = std::mem::take(&mut self.pending);
        // Only the job a seek lands in starts part way.
        samples.drain(..self.pending_pos);
        self.pending_pos = 0;
        self.position += samples.len() as u64;
        Ok(samples)
    }

    fn spares(&self) -> &SpareBuffers {
        &self.spares
    }

    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn seek_samples(&mut self, sample: u64) -> Result<()> {
        if self.seekable {
            // FLAC frames carry no state, so only the packets read ahead go.
            self.in_flight.clear();
            self.packets_ended = false;
            self.failure = None;
            self.pending.clear();
            self.pending_pos = 0;
            // A stream of stated length ends at or before a sample past it.
            if self.num_frames.is_some_and(|num_frames| sample >= num_frames) {
                self.eof = true;
                return Ok(());
            }
            // Jump to the packet containing `sample` via symphonia's binary
            // search, then drop the handful of samples up to it.
            let ts = Timestamp::try_from(sample).context("seek offset too large")?;
            let seek = SeekTo::Timestamp {
                ts,
                track_id: self.track_id,
            };
            match self.reader.seek(SeekMode::Coarse, seek) {
                // The search lands past the sample only where the stream is
                // damaged, with no way back to it.
                Ok(seeked) if seeked.actual_ts > ts => bail!(
                    "FLAC seek to sample {sample} landed on sample {}: the stream is damaged before it",
                    seeked.actual_ts.get()
                ),
                Ok(seeked) => {
                    self.eof = false;
                    self.position = seeked.actual_ts.get() as u64;
                }
                // The stream ends before the sample, whether its header
                // states a length past it or none: the input is at its end.
                Err(Error::SeekError(SeekErrorKind::OutOfRange)) => {
                    self.eof = true;
                    return Ok(());
                }
                Err(Error::IoError(error))
                    if error.kind() == std::io::ErrorKind::UnexpectedEof =>
                {
                    self.eof = true;
                    return Ok(());
                }
                Err(error) => return Err(error).context("FLAC seek failed"),
            }
        } else if sample < self.position {
            bail!("cannot seek backward on a non-seekable FLAC input (stdin)");
        }
        self.skip_to(sample)
    }
}
