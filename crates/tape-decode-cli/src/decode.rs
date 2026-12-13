use std::any::Any;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, bail, Result};
use tape_decode::{
    Decoder, DecoderMetadata, DecoderSpec, LumaOutput, RawBlock, WriteableField, BLOCKSIZE,
};

use crate::reader::{DecodeReader, SpareBuffers};
use crate::writer::DecodeWriter;

/// Stream `reader` from its current position (the stream start) through
/// `decoder`, handing every batch of decoded fields to `sink` until the input
/// ends or `sink` returns false.
fn decode_serial(
    reader: &mut DecodeReader,
    decoder: &mut Decoder,
    spec: &DecoderSpec,
    mut sink: impl FnMut(&[WriteableField], Option<&DecoderMetadata>) -> Result<bool>,
) -> Result<()> {
    // Feed the decoder at least a chunk at a time over a sliding window
    // starting at absolute sample `base` (0, since reading begins at the
    // stream start). A chunk exceeds one field's span, so each refill makes
    // progress. `decode` reports the offset before which input is no longer
    // needed; we drop that prefix, or seek forward past it when
    // `start_offset` lands beyond the window.
    let chunk = spec.readlen() + 4 * BLOCKSIZE;
    let spares = reader.spares();
    let mut window: Vec<f32> = Vec::new();
    let mut base: u64 = 0;
    let mut read_pos: u64 = 0;

    loop {
        let mut final_chunk = false;
        let mut read = 0;
        while read < chunk {
            let samples = reader.read_chunk()?;
            if samples.is_empty() {
                final_chunk = true;
                break;
            }
            window.extend_from_slice(&samples);
            read += samples.len();
            spares.give(samples);
        }
        read_pos += read as u64;

        let (consumed, fields) = decoder.decode(&window, base, final_chunk);
        if !sink(&fields, decoder.metadata().as_ref())? || final_chunk {
            return Ok(());
        }
        if consumed > read_pos {
            // The decoder skipped past everything buffered (an --offset, a
            // stretch without sync): move the input forward and start a fresh
            // window there; an input that ends first reports it on the next
            // read.
            reader.seek_samples(consumed)?;
            read_pos = consumed;
            window.clear();
        } else {
            window.drain(..(consumed - base) as usize);
        }
        base = consumed;
    }
}

/// Decode the whole input serially. Like the multithreaded path, the input is
/// streamed once from the stream start and the decoder skips past everything
/// before `start_offset` itself (so this works on non-seekable inputs such as
/// pipes); `start_offset` is taken directly rather than inferred from the
/// reader's position.
pub fn decode_all(
    reader: &mut DecodeReader,
    writer: &mut DecodeWriter,
    spec: Arc<DecoderSpec>,
    start_offset: u64,
) -> Result<()> {
    let mut decoder = Decoder::new(Arc::clone(&spec), start_offset);
    let mut fields_written = 0usize;
    decode_serial(reader, &mut decoder, &spec, |fields, metadata| {
        for field in fields {
            writer.write_writeable(field, metadata)?;
        }
        fields_written += fields.len();
        Ok(true)
    })?;

    if fields_written != 0 {
        tracing::info!("Completed: saving JSON and exiting.");
    } else {
        tracing::info!("Completed without handling any frames.");
    }

    writer.close(decoder.metadata())?;
    Ok(())
}

/// Calibration pass for the ME-SECAM carrier servo: decode up to `max_fields`
/// fields from `start_offset`, discarding the pictures, and report the
/// conversion LO trim the servo converged to (`None` without a usable carrier
/// measurement). The reader is left where the pass stopped; the caller rewinds
/// it before the real decode.
pub fn calibrate_secam_lo_trim(
    reader: &mut DecodeReader,
    spec: Arc<DecoderSpec>,
    start_offset: u64,
    max_fields: usize,
) -> Result<Option<f64>> {
    let mut decoder = Decoder::new(Arc::clone(&spec), start_offset);
    let mut decoded = 0usize;
    decode_serial(reader, &mut decoder, &spec, |fields, _| {
        decoded += fields.len();
        Ok(decoded < max_fields)
    })?;
    Ok(decoder.secam_lo_trim())
}

// ============================================================================
// Multithreaded decoding
// ============================================================================
//
// Decoding is inherently serial: each field's levels and phase are built up from
// the fields before it. To parallelize we run several decoders concurrently,
// each seeked `distance_size` fields apart, and stitch their outputs back into a
// single stream. A decoder that starts mid-file produces a garbage first field
// while it locks on, then converges onto exactly the output a single serial
// decode would have produced for that part of the file. We exploit that by
// having the earlier ("authoritative") decoder overlap into the next decoder's
// region and, once `overlap_count` consecutive fields agree, hand off to the
// later decoder — which has already decoded ahead in parallel.
//
// Determinism: segment boundaries are fixed (`seg * distance_size` fields), each
// decoder is deterministic, and every stitch decision (earlier decoder wins,
// first `overlap_count`-in-a-row match stitches) is independent of thread timing.
// So the output depends only on the parameters and input, never on scheduling.

/// Multithreading parameters. See the `--mt-*` CLI flags.
pub struct MtParams {
    /// Number of concurrent decoder threads. Must be >= 1 here (the `== 0` case
    /// is handled by the serial [`decode_all`]).
    pub threads: usize,
    /// Fields of distance between each thread's start offset, and the width of
    /// the overlap window searched for a stitch.
    pub distance_size: u64,
    /// Number of consecutive matching fields required to stitch.
    pub overlap_count: usize,
    /// Per-field MSRE threshold below which two fields are considered equal.
    pub threshold: f64,
    /// Fraction of the largest per-sample squared deviations discarded before.
    pub trim_fraction: f64,
}

// --- Field comparison --------------------------------------------------------

use crate::fields_match::{f32_msre, wrapped_u16_msre};

fn luma_matches(a: &LumaOutput, b: &LumaOutput, mt: &MtParams) -> bool {
    match (a, b) {
        (LumaOutput::Encoded(x), LumaOutput::Encoded(y)) => {
            x.len() == y.len() && wrapped_u16_msre(x, y, mt.trim_fraction) < mt.threshold
        }
        (LumaOutput::Raw(x), LumaOutput::Raw(y)) => {
            x.len() == y.len() && f32_msre(x, y, mt.trim_fraction) < mt.threshold
        }
        // Different output kinds can never be stitched together.
        _ => false,
    }
}

/// Whether two fields are equal enough to stitch. With `compare_chroma` off
/// only the luma decides: chroma whose carrier phase continues across fields
/// (see [`DecoderSpec::chroma_phase_continuous`]) never agrees between two
/// decoders, so a stitch there accepts one carrier phase step in the output.
fn fields_match(
    a: &WriteableField,
    b: &WriteableField,
    mt: &MtParams,
    compare_chroma: bool,
) -> bool {
    if a.info.is_first_field != b.info.is_first_field {
        return false;
    }
    if a.info.sync_conf != b.info.sync_conf {
        return false;
    }
    if !luma_matches(a.luma(), b.luma(), mt) {
        return false;
    }
    if !compare_chroma {
        return true;
    }
    match (a.chroma(), b.chroma()) {
        (Some(x), Some(y)) => {
            x.len() == y.len() && wrapped_u16_msre(x, y, mt.trim_fraction) < mt.threshold
        }
        (None, None) => true,
        _ => false,
    }
}

// --- Shared sequential input ------------------------------------------------
//
// Every reader shares one view of the input through `Tape`. A dedicated
// forerunner thread owns the source and is the only thing that reads it: it
// seeks to the first sample any reader needs, then streams the input
// forward, once, as chunks of shared samples, staying ahead of the furthest
// sample any reader has asked for. Readers are pure consumers: they take the
// lock, copy out or share the samples they need, and, if those samples are
// not buffered yet, park on a condvar until the forerunner delivers them.
// The forerunner reads with no lock held, so the read never blocks the
// readers, and takes the lock only to append the chunk it just read. Every
// reader publishes the first sample it still needs, and the forerunner drops
// the chunks before the least of those (and before the start of a segment
// still to be spawned) as it appends, so the buffered span follows the
// slowest live reader whatever the orchestrator is waiting on. Because the
// source is only ever read forward, this works on non-seekable inputs such
// as pipes.

/// How far ahead of the furthest requested sample the forerunner keeps the
/// buffer filled, so readers find their input already buffered. The buffered
/// span stays bounded because reader demand is bounded (see `refill`).
const TAPE_READ_AHEAD: u64 = 8 << 20;

pub(crate) struct Tape {
    /// Buffered input and its bookkeeping. A plain mutex (rather than an
    /// `RwLock`) suffices now that the read happens off-lock in the
    /// forerunner: every critical section here is a short copy or append.
    state: Mutex<BufState>,
    /// Signalled when the forerunner extends the frontier or reaches EOF; waited
    /// on by readers blocked for samples not yet buffered.
    data_ready: Condvar,
    /// Signalled when a reader raises `demand` (or on shutdown); waited on by the
    /// forerunner once it has read far enough ahead of demand.
    more_demand: Condvar,
    /// The forerunner's join handle, taken and joined by `shutdown`.
    forerunner: Mutex<Option<JoinHandle<()>>>,
    /// Where the chunks no reader holds go back to the source once dropped.
    spares: SpareBuffers,
}

/// Consecutive input samples from absolute sample `start`, as the source
/// read them, shared by every reader that takes a block within them.
struct Chunk {
    start: u64,
    samples: Arc<Vec<f32>>,
}

impl Chunk {
    fn end(&self) -> u64 {
        self.start + self.samples.len() as u64
    }
}

struct BufState {
    /// Buffered input samples covering `[start, end)`, in consecutive chunks.
    chunks: VecDeque<Chunk>,
    /// Absolute offset of the first buffered sample.
    start: u64,
    /// Absolute offset past the last buffered sample: the frontier.
    end: u64,
    /// Set once the source has reported end of input or failed.
    eof: bool,
    /// Total input length in samples, known once the source reported EOF.
    len: Option<u64>,
    /// The input error that ended the stream, rendered with its cause chain
    /// so every reader whose read runs into it can report it.
    error: Option<String>,
    /// Tells the forerunner to stop reading and exit. Raised under the lock,
    /// like every stop flag a waiter on the tape's condvars checks: the waiter
    /// checks it with the lock held and parks releasing the lock atomically,
    /// so it either sees the flag before parking or is parked when the notify
    /// that follows the raise arrives.
    stop: bool,
    /// The progress of the live readers: the first sample each still needs,
    /// which only ever advances, and which each reads at or beyond. A counter
    /// whose handles are all dropped belongs to a reader that has finished
    /// (a worker thread holds one until it exits).
    readers: Vec<Weak<AtomicU64>>,
    /// The first sample a reader still to be started will need, while one is
    /// expected: the buffer is kept from there for it.
    reserve: Option<u64>,
    /// Highest absolute offset any reader has requested. The forerunner reads up
    /// to `demand + TAPE_READ_AHEAD`. Reading ahead of actual demand (rather than
    /// to a fixed cap) means it can never park while a reader still waits for
    /// input it chose not to read, so there is no risk of deadlock.
    demand: u64,
}

impl BufState {
    /// The index of the chunk holding absolute sample `at`, which is buffered.
    fn chunk_index(&self, at: u64) -> usize {
        self.chunks.partition_point(|chunk| chunk.end() <= at)
    }

    /// Append the samples `[from, from + want)`, truncated at the frontier,
    /// to `dst`. Returns the count appended.
    fn append_to(&self, from: u64, want: usize, dst: &mut Vec<f32>) -> usize {
        assert!(
            from >= self.start,
            "read at sample {from} behind the buffered start {}: the drop threshold passed a reader's input",
            self.start
        );
        let to = from.saturating_add(want as u64).min(self.end);
        let mut at = from;
        for chunk in self.chunks.range(self.chunk_index(from)..) {
            if at >= to {
                break;
            }
            let lo = (at - chunk.start) as usize;
            let hi = (to.min(chunk.end()) - chunk.start) as usize;
            dst.extend_from_slice(&chunk.samples[lo..hi]);
            at = chunk.start + hi as u64;
        }
        (to.max(from) - from) as usize
    }

    /// The `BLOCKSIZE` samples from `from`, which are buffered: shared when
    /// they lie within one chunk, copied otherwise.
    fn block(&self, from: u64) -> RawBlock {
        let chunk = &self.chunks[self.chunk_index(from)];
        let offset = (from - chunk.start) as usize;
        if offset + BLOCKSIZE <= chunk.samples.len() {
            return RawBlock::shared(Arc::clone(&chunk.samples), offset);
        }
        let mut samples = Vec::with_capacity(BLOCKSIZE);
        self.append_to(from, BLOCKSIZE, &mut samples);
        RawBlock::owned(samples)
    }
}

impl Tape {
    /// Build the tape and spawn its forerunner thread, which owns `source` for
    /// the rest of the decode. `reserve` is the first sample the first reader
    /// will need: the forerunner starts reading there. The returned handle
    /// must be passed to [`Tape::shutdown`] once decoding finishes so the
    /// thread is joined.
    pub(crate) fn new(source: DecodeReader, reserve: u64) -> Arc<Self> {
        let tape = Arc::new(Self {
            state: Mutex::new(BufState {
                chunks: VecDeque::new(),
                start: reserve,
                end: reserve,
                eof: false,
                len: None,
                error: None,
                stop: false,
                readers: Vec::new(),
                reserve: Some(reserve),
                demand: 0,
            }),
            data_ready: Condvar::new(),
            more_demand: Condvar::new(),
            forerunner: Mutex::new(None),
            spares: source.spares(),
        });
        let runner = Arc::clone(&tape);
        let handle = thread::spawn(move || runner.forerun(source, reserve));
        *tape.forerunner.lock().unwrap() = Some(handle);
        tape
    }

    /// Total input length in samples, or `None` until the source hits EOF.
    fn known_len(&self) -> Option<u64> {
        self.state.lock().unwrap().len
    }

    /// The input error that ended the stream, if one did.
    pub(crate) fn failure(&self) -> Option<anyhow::Error> {
        let state = self.state.lock().unwrap();
        state.error.as_ref().map(|message| anyhow!("{message}"))
    }

    /// Register a reader by its progress counter, before it reads: the tape
    /// keeps every sample from the counter on for as long as a handle to it
    /// exists.
    pub(crate) fn add_reader(&self, progress: &Arc<AtomicU64>) {
        self.state
            .lock()
            .unwrap()
            .readers
            .push(Arc::downgrade(progress));
    }

    /// Set the first sample a reader still to be started will need, or that
    /// none is expected, and drop what that releases.
    pub(crate) fn set_reserve(&self, reserve: Option<u64>) {
        let mut state = self.state.lock().unwrap();
        state.reserve = reserve;
        self.drop_prefix(&mut state);
    }

    /// Drop the buffered chunks no reader will ask for: those ending before
    /// the least progress of the live readers and before the reserve.
    /// Readers that have finished are forgotten here.
    fn drop_prefix(&self, state: &mut BufState) {
        state.readers.retain(|reader| reader.strong_count() != 0);
        let floor = state
            .readers
            .iter()
            .filter_map(Weak::upgrade)
            .map(|progress| progress.load(Ordering::Relaxed))
            .chain(state.reserve)
            .min();
        let Some(floor) = floor else {
            return;
        };
        while state.chunks.front().is_some_and(|chunk| chunk.end() <= floor) {
            let chunk = state.chunks.pop_front().expect("checked to exist");
            // A chunk a block still holds is freed with the block.
            if let Ok(samples) = Arc::try_unwrap(chunk.samples) {
                self.spares.give(samples);
            }
        }
        state.start = state.chunks.front().map_or(state.end, |chunk| chunk.start);
    }

    /// Wait until the samples `[from, from + want)` are buffered or the input
    /// ends, then take them with `take`, which is given the lock and whether
    /// the input ends before `from + want`. `None` if `stop` was raised, or
    /// for a reader that is not registered, once the samples are dropped; a
    /// request reaching past an input error fails with that error.
    fn wait_for<T>(
        &self,
        from: u64,
        want: usize,
        stop: &AtomicBool,
        unregistered: bool,
        take: impl FnOnce(&BufState, bool) -> T,
    ) -> Result<Option<T>> {
        let target = from + want as u64;
        let mut state = self.state.lock().unwrap();
        loop {
            if stop.load(Ordering::Relaxed) || (unregistered && from < state.start) {
                return Ok(None);
            }
            if state.end >= target {
                return Ok(Some(take(&state, false)));
            }
            if state.eof {
                if let Some(message) = &state.error {
                    bail!("{message}");
                }
                return Ok(Some(take(&state, true)));
            }
            // Not buffered yet: raise the forerunner's read target to cover us,
            // then wait for it to deliver. Because it always reads ahead of
            // `demand`, raising it can never leave us blocked on skipped input.
            if target > state.demand {
                state.demand = target;
                self.more_demand.notify_one();
            }
            state = self.data_ready.wait(state).unwrap();
        }
    }

    /// Append the samples `[from, from + want)` to `dst`, blocking until the
    /// forerunner has buffered them (or end of input is reached). Returns the
    /// number of samples appended and whether end of input was reached (fewer
    /// than `want` were available), or `None` if `stop` was raised; a request
    /// reaching past an input error fails with that error. `from` is at or
    /// after the reader's registered progress, which the buffer is kept from.
    pub(crate) fn read_into(
        &self,
        from: u64,
        want: usize,
        dst: &mut Vec<f32>,
        stop: &AtomicBool,
    ) -> Result<Option<(usize, bool)>> {
        self.wait_for(from, want, stop, false, |state, ended| {
            (state.append_to(from, want, dst), ended)
        })
    }

    /// The `BLOCKSIZE` samples from `from`, waiting until they are buffered;
    /// `None` when the input ends short of them or fails, once `stop` is
    /// raised, or once the samples are dropped (the reader need not be
    /// registered).
    pub(crate) fn block(&self, from: u64, stop: &AtomicBool) -> Option<RawBlock> {
        self.wait_for(from, BLOCKSIZE, stop, true, |state, ended| {
            (!ended).then(|| state.block(from))
        })
        .ok()
        .flatten()
        .flatten()
    }

    /// The forerunner thread body: own the source, seek it to `first` (the
    /// first sample any reader needs), and stream it forward into the shared
    /// buffer, keeping the frontier `TAPE_READ_AHEAD` ahead of the furthest
    /// requested sample. The reads run with no lock held; the lock is taken
    /// only to append a chunk (or mark EOF) and wake waiting readers.
    fn forerun(&self, mut source: DecodeReader, first: u64) {
        let mut read = source.seek_samples(first).map(|()| None::<Vec<f32>>);
        loop {
            let mut state = self.state.lock().unwrap();
            self.drop_prefix(&mut state);
            match read {
                Ok(None) => {}
                Ok(Some(samples)) if samples.is_empty() => {
                    state.eof = true;
                    state.len = Some(state.end);
                }
                Ok(Some(samples)) => {
                    let start = state.end;
                    state.end += samples.len() as u64;
                    state.chunks.push_back(Chunk {
                        start,
                        samples: Arc::new(samples),
                    });
                }
                // Ends the stream like EOF so waiters wake; `wait_for` fails
                // the requests that reach past it.
                Err(error) => {
                    state.error = Some(format!("{error:#}"));
                    state.eof = true;
                }
            }
            self.data_ready.notify_all();
            // Park until demand runs ahead of the frontier, or stop.
            loop {
                if state.stop || state.eof {
                    return;
                }
                if state.end < state.demand.saturating_add(TAPE_READ_AHEAD) {
                    break;
                }
                state = self.more_demand.wait(state).unwrap();
            }
            drop(state);
            read = source.read_chunk().map(Some);
        }
    }

    /// Wake every reader waiting for input to see its stop flag, raised
    /// before this call.
    pub(crate) fn wake_readers(&self) {
        let _state = self.state.lock().unwrap();
        self.data_ready.notify_all();
    }

    /// Stop the forerunner thread and join it. Must be called once decoding is
    /// finished (the readers, which hold their own `Arc<Tape>`, are joined
    /// first), so the thread releases its reference and the tape can be
    /// dropped.
    pub(crate) fn shutdown(&self) {
        {
            let mut state = self.state.lock().unwrap();
            state.stop = true;
            self.more_demand.notify_all();
        }
        let handle = self.forerunner.lock().unwrap().take();
        if let Some(handle) = handle {
            let _ = handle.join();
        }
    }
}

/// The first absolute sample offset a decoder started at `start_offset` will
/// read. A decode call with an empty window does no work and leaves the decoder
/// untouched, but reports exactly this offset — the point a serial decode would
/// skip its input to. Used to start each worker's window without reading or
/// seeking earlier input, and to tell the tape how much it may drop.
pub(crate) fn first_needed_offset(spec: &Arc<DecoderSpec>, start_offset: u64) -> u64 {
    let mut probe = Decoder::new(Arc::clone(spec), start_offset);
    probe.decode(&[], 0, false).0
}

// --- Worker thread ----------------------------------------------------------

/// How far a worker may decode: it starts no decode step whose first needed
/// sample lies past the horizon, so a worker only decodes the fields the
/// stitch can use instead of running ahead into work thrown away when the
/// next worker takes over. The orchestrator raises it when it needs more.
struct Horizon {
    limit: Mutex<u64>,
    raised: Condvar,
}

impl Horizon {
    fn new(limit: u64) -> Self {
        Self {
            limit: Mutex::new(limit),
            raised: Condvar::new(),
        }
    }

    fn raise(&self, limit: u64) {
        let mut current = self.limit.lock().unwrap();
        if limit > *current {
            *current = limit;
            self.raised.notify_all();
        }
    }

    /// Wake the worker to see its stop flag, raised before this call.
    fn wake(&self) {
        let _limit = self.limit.lock().unwrap();
        self.raised.notify_all();
    }

    /// Block until `position` is within the horizon; false if `stop` was
    /// raised first.
    fn wait_for(&self, position: u64, stop: &AtomicBool) -> bool {
        let mut limit = self.limit.lock().unwrap();
        loop {
            if stop.load(Ordering::Relaxed) {
                return false;
            }
            if position <= *limit {
                return true;
            }
            limit = self.raised.wait(limit).unwrap();
        }
    }
}

enum WorkerMsg {
    Field(WriteableField),
    /// Sent once, as soon as the decoder has locked on far enough to report it, so
    /// the orchestrator can write metadata into the JSON while decoding continues.
    Meta(DecoderMetadata),
    /// Sent once on natural end-of-input: the decoder's final metadata, or an
    /// error if the decode failed. Stopped workers send nothing.
    Done(Result<Option<DecoderMetadata>>),
}

/// Decode forward from `start_offset` to end-of-input, sending each field over
/// `tx`. Input comes from the shared `tape`, read once and only forward, so this
/// works on non-seekable inputs. `start_needed` is the first sample the decoder
/// reads (see [`first_needed_offset`]); feeding the window from there reproduces
/// the single-threaded byte stream without touching earlier input. Returns the
/// final metadata; `Ok(None)` if asked to stop early.
fn decode_segment(
    spec: &Arc<DecoderSpec>,
    tape: &Tape,
    start_offset: u64,
    start_needed: u64,
    tx: &SyncSender<WorkerMsg>,
    stop: &AtomicBool,
    consumed_pos: &AtomicU64,
    horizon: &Horizon,
) -> Result<Option<DecoderMetadata>> {
    let mut decoder = Decoder::new(Arc::clone(spec), start_offset);
    let chunk = spec.readlen() + 4 * BLOCKSIZE;
    let mut window: Vec<f32> = Vec::new();
    let mut base: u64 = start_needed;
    let mut meta_sent = false;

    loop {
        if !horizon.wait_for(base, stop) {
            return Ok(None);
        }
        let frontier = base + window.len() as u64;
        let Some((_, final_chunk)) = tape.read_into(frontier, chunk, &mut window, stop)? else {
            return Ok(None);
        };

        let (consumed, fields) = decoder.decode(&window, base, final_chunk);
        if !meta_sent {
            if let Some(metadata) = decoder.metadata() {
                if tx.send(WorkerMsg::Meta(metadata)).is_err() {
                    return Ok(None);
                }
                meta_sent = true;
            }
        }
        for field in fields {
            if stop.load(Ordering::Relaxed) {
                return Ok(None);
            }
            if tx.send(WorkerMsg::Field(field)).is_err() {
                // The orchestrator dropped our receiver: it no longer wants us.
                return Ok(None);
            }
        }

        if final_chunk {
            break;
        }
        if consumed > base + window.len() as u64 {
            // The decoder skipped past everything buffered; resume at `consumed`.
            window.clear();
        } else {
            window.drain(..(consumed - base) as usize);
        }
        base = consumed;
        // Publish how far this decoder has advanced; the tape drops the input
        // before the slowest live decoder's progress.
        consumed_pos.store(base, Ordering::Relaxed);
    }

    Ok(decoder.metadata())
}

/// The error for a worker thread's panic payload, carrying its message.
pub(crate) fn panic_error(payload: Box<dyn Any + Send>) -> anyhow::Error {
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload");
    anyhow!("decoder thread panicked: {message}")
}

/// Orchestrator-side handle for one worker thread, with a small look-ahead
/// buffer so fields can be peeked (for `file_loc` alignment) before being taken.
struct Worker {
    rx: Receiver<WorkerMsg>,
    stop: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
    buf: VecDeque<WriteableField>,
    finished: bool,
    produced_any: bool,
    outcome: Option<Result<Option<DecoderMetadata>>>,
    /// This worker's decoder metadata, once it has reported it (see
    /// [`WorkerMsg::Meta`]); used to keep the JSON sidecar's metadata populated.
    metadata: Option<DecoderMetadata>,
    /// The decoder's current `consumed` offset (the first sample it still needs),
    /// published each decode step and registered with the tape, which keeps
    /// its input from the least such offset of the live workers; the
    /// orchestrator reads it to throttle the look-ahead.
    consumed: Arc<AtomicU64>,
    /// Shared tape, kept so [`Worker::shutdown`] can wake the worker if it is
    /// parked waiting for samples that will never come.
    tape: Arc<Tape>,
    /// How far the worker may decode.
    horizon: Arc<Horizon>,
    /// How far past its progress the horizon is raised when the orchestrator
    /// runs out of the worker's fields.
    horizon_step: u64,
}

impl Worker {
    fn spawn(
        spec: &Arc<DecoderSpec>,
        tape: &Arc<Tape>,
        start_offset: u64,
        start_needed: u64,
        capacity: usize,
        horizon: u64,
        horizon_step: u64,
    ) -> Self {
        let (tx, rx) = sync_channel(capacity);
        let stop = Arc::new(AtomicBool::new(false));
        let consumed = Arc::new(AtomicU64::new(start_needed));
        tape.add_reader(&consumed);
        let spec = Arc::clone(spec);
        let worker_tape = Arc::clone(tape);
        let tape = Arc::clone(tape);
        let worker_stop = Arc::clone(&stop);
        let worker_consumed = Arc::clone(&consumed);
        let horizon = Arc::new(Horizon::new(horizon));
        let worker_horizon = Arc::clone(&horizon);
        let handle = thread::spawn(move || {
            let outcome = decode_segment(
                &spec,
                &tape,
                start_offset,
                start_needed,
                &tx,
                &worker_stop,
                &worker_consumed,
                &worker_horizon,
            );
            // If we were stopped, the receiver is gone and the result is moot.
            if !worker_stop.load(Ordering::Relaxed) {
                let _ = tx.send(WorkerMsg::Done(outcome));
            }
        });
        Self {
            rx,
            stop,
            handle: Some(handle),
            buf: VecDeque::new(),
            finished: false,
            produced_any: false,
            outcome: None,
            metadata: None,
            consumed,
            tape: worker_tape,
            horizon,
            horizon_step,
        }
    }

    /// Ensure at least one field is buffered, blocking on the worker if needed.
    /// Returns false once the worker has finished with nothing more to give.
    fn fill(&mut self) -> bool {
        if !self.buf.is_empty() {
            return true;
        }
        if self.finished {
            return false;
        }
        self.horizon
            .raise(self.consumed.load(Ordering::Relaxed) + self.horizon_step);
        loop {
            match self.rx.recv() {
                Ok(WorkerMsg::Field(field)) => {
                    self.produced_any = true;
                    self.buf.push_back(field);
                    return true;
                }
                // Metadata arrives out of band; record it and keep waiting for the
                // field this call promised to buffer.
                Ok(WorkerMsg::Meta(metadata)) => {
                    self.metadata = Some(metadata);
                }
                Ok(WorkerMsg::Done(result)) => {
                    self.outcome = Some(result);
                    self.finished = true;
                    return false;
                }
                // Only a panic closes the channel without a Done: a stopped
                // worker is never polled, and every other exit sends one.
                Err(_) => {
                    let handle = self
                        .handle
                        .take()
                        .expect("the worker thread is joined once");
                    let payload = handle.join().expect_err(
                        "a worker that is not stopped sends its outcome before exiting",
                    );
                    self.outcome = Some(Err(panic_error(payload)));
                    self.finished = true;
                    return false;
                }
            }
        }
    }

    fn peek(&mut self) -> Option<&WriteableField> {
        if self.fill() {
            self.buf.front()
        } else {
            None
        }
    }

    fn pop(&mut self) -> Option<WriteableField> {
        if self.fill() {
            self.buf.pop_front()
        } else {
            None
        }
    }

    /// Signal the worker to stop without waiting for it: dropping the
    /// receiver also unblocks a worker parked on a full channel. The returned
    /// handle joins it.
    fn retire(mut self) -> RetiredWorker {
        // Raised under the tape lock and followed by the wake-up, so a worker
        // checking the flag before parking in the tape sees it, and one already
        // parked is woken (see `BufState::stop`).
        {
            let _state = self.tape.state.lock().unwrap();
            self.stop.store(true, Ordering::Relaxed);
            self.tape.data_ready.notify_all();
        }
        self.horizon.wake();
        RetiredWorker {
            handle: self.handle.take(),
            outcome: self.outcome.take(),
        }
    }
}

/// A worker told to stop, still finishing the field in hand.
struct RetiredWorker {
    handle: Option<JoinHandle<()>>,
    outcome: Option<Result<Option<DecoderMetadata>>>,
}

impl RetiredWorker {
    fn is_finished(&self) -> bool {
        self.handle.as_ref().is_none_or(JoinHandle::is_finished)
    }

    /// Join the worker. A panic, or a failed outcome nothing absorbed, is the
    /// error.
    fn join(self) -> Result<()> {
        if let Some(handle) = self.handle {
            handle.join().map_err(panic_error)?;
        }
        match self.outcome {
            Some(Err(error)) => Err(error),
            _ => Ok(()),
        }
    }
}

// --- Orchestrator -----------------------------------------------------------

/// Fields past the overlap count a worker decodes into the next segment
/// ahead of being asked: the next worker's lock-on field, the decoder's
/// one-field predecode lag, and slack.
const HORIZON_MARGIN_FIELDS: usize = 4;

/// Stitches the output of several [`Worker`]s into a single in-order field
/// stream written through `writer`.
struct MtOrchestrator<'a> {
    writer: &'a mut DecodeWriter,
    spec: Arc<DecoderSpec>,
    /// Shared single-pass view of the input, streamed once to all workers.
    tape: Arc<Tape>,
    mt: MtParams,
    /// Absolute sample offset where decoding begins (`--offset`).
    global_base: u64,
    /// Samples per field, for translating field distances into seek offsets.
    spf: u64,
    capacity: usize,
    /// Active workers keyed by segment index.
    pool: HashMap<u64, Worker>,
    /// Workers told to stop and not yet joined: joining one right away would
    /// hold up the output until it finished the field it was decoding.
    retired: Vec<RetiredWorker>,
    /// Lowest segment index not yet assigned to a worker.
    next_unassigned: u64,
    /// The first sample `next_unassigned`'s worker will read (see
    /// [`first_needed_offset`]), published to the tape as its reserve while
    /// that segment may still be spawned.
    next_unassigned_needed: u64,
    /// Fields committed to the output so far (the running global sequence count).
    committed: usize,
    /// Decoder metadata to embed in the JSON sidecar while decoding runs, taken
    /// from the first worker to report it (it is the same for every worker). The
    /// final, authoritative metadata is written from `final_metadata` at close.
    metadata: Option<DecoderMetadata>,
    final_metadata: Option<DecoderMetadata>,
}

impl<'a> MtOrchestrator<'a> {
    /// Absolute start sample offset of a segment.
    fn seg_start(&self, seg: u64) -> u64 {
        self.global_base
            + seg
                .saturating_mul(self.mt.distance_size)
                .saturating_mul(self.spf)
    }

    /// Keep up to `threads` workers decoding ahead, spawning the lowest
    /// unassigned segments. The input length is unknown until the source hits
    /// EOF; once known, segments past it are skipped (a worker started past EOF
    /// would simply produce nothing, so this is only an optimization).
    ///
    /// Speculative workers beyond `next_seg` are throttled: one is spawned only
    /// while its start stays within a budget ahead of the slowest live
    /// decoder. This stops the look-ahead cohort from lapping a pinned
    /// authoritative thread when stitches keep failing, which would otherwise
    /// let the buffered span grow without bound. The current and next
    /// segments are always spawnable, so stitching can always make progress.
    ///
    /// The tape's reserve follows: the first sample the next unassigned
    /// segment's worker will read while one may still be spawned, none once
    /// the known input length ends before it.
    fn refill(&mut self, next_seg: u64) -> Result<()> {
        // One full cohort of segments ahead of the slowest decoder.
        let budget = (self.mt.threads as u64)
            .saturating_mul(self.mt.distance_size)
            .saturating_mul(self.spf);
        let past_input = |orchestrator: &Self, seg: u64| {
            orchestrator
                .tape
                .known_len()
                .is_some_and(|len| orchestrator.seg_start(seg) >= len)
        };
        while self.pool.len() < self.mt.threads {
            let seg = self.next_unassigned;
            if past_input(self, seg) {
                break;
            }
            if seg > next_seg
                && self
                    .slowest_progress()
                    .is_some_and(|progress| self.seg_start(seg) > progress.saturating_add(budget))
            {
                break;
            }
            let worker = Worker::spawn(
                &self.spec,
                &self.tape,
                self.seg_start(seg),
                self.next_unassigned_needed,
                self.capacity,
                // Its own segment, then into the next one as far as a stitch
                // normally takes.
                self.seg_start(seg + 1)
                    + (self.mt.overlap_count + HORIZON_MARGIN_FIELDS) as u64 * self.spf,
                self.mt.distance_size * self.spf,
            );
            self.pool.insert(seg, worker);
            self.next_unassigned += 1;
            self.next_unassigned_needed =
                first_needed_offset(&self.spec, self.seg_start(self.next_unassigned));
        }
        let reserve =
            (!past_input(self, self.next_unassigned)).then_some(self.next_unassigned_needed);
        self.tape.set_reserve(reserve);
        Ok(())
    }

    /// The first sample the slowest live decoder still needs.
    fn slowest_progress(&self) -> Option<u64> {
        self.pool
            .values()
            .map(|worker| worker.consumed.load(Ordering::Relaxed))
            .min()
    }

    /// Take a finished worker's outcome: surface a decode error, or capture the
    /// metadata of the decoder that reached this part of the file.
    fn absorb_outcome(&mut self, seg: u64) -> Result<()> {
        let outcome = self.pool.get_mut(&seg).and_then(|w| w.outcome.take());
        match outcome {
            Some(Ok(Some(metadata))) => self.final_metadata = Some(metadata),
            Some(Ok(None)) | None => {}
            Some(Err(error)) => return Err(error),
        }
        Ok(())
    }

    /// Renumber a field's sequence-derived metadata against its global position
    /// and write it out.
    fn commit(&mut self, mut field: WriteableField) -> Result<()> {
        field.set_sequence_position(self.committed + 1);
        if self.metadata.is_none() {
            self.metadata = self
                .pool
                .values()
                .find_map(|worker| worker.metadata.clone());
        }
        self.writer
            .write_writeable(&field, self.metadata.as_ref())?;
        self.committed += 1;
        Ok(())
    }

    fn shutdown_worker(&mut self, seg: u64) -> Result<()> {
        if let Some(worker) = self.pool.remove(&seg) {
            self.retired.push(worker.retire());
        }
        let (finished, running) = std::mem::take(&mut self.retired)
            .into_iter()
            .partition::<Vec<_>, _>(RetiredWorker::is_finished);
        self.retired = running;
        finished.into_iter().try_for_each(RetiredWorker::join)
    }

    /// Advance `next`'s buffer to the field aligned with `file_loc` and report
    /// whether it matches `current_field`. The aligned field is consumed so
    /// the later decoder, if it takes over, resumes immediately after it.
    fn compare_with_next(&mut self, next_seg: u64, current_field: &WriteableField) -> bool {
        let tol = self.spf / 2;
        let file_loc = current_field.info.file_loc;
        let aligned = {
            let Some(worker) = self.pool.get_mut(&next_seg) else {
                return false;
            };
            // Drop any of `next`'s fields that fall before this one (extra fields
            // it produced while still locking on).
            while worker
                .peek()
                .is_some_and(|g| g.info.file_loc + tol < file_loc)
            {
                worker.pop();
            }
            match worker.peek() {
                Some(g) if g.info.file_loc.abs_diff(file_loc) <= tol => worker.pop().unwrap(),
                // `next` has no field at this location yet (or is finished).
                _ => return false,
            }
        };
        fields_match(
            current_field,
            &aligned,
            &self.mt,
            !self.spec.chroma_phase_continuous(),
        )
    }

    /// Run the decode, always tearing down workers before returning (even on
    /// error), and writing the output only on success.
    fn run(&mut self) -> Result<()> {
        let result = self.decode_loop();
        // Tear down every still-running worker regardless of outcome; a
        // failure found there fails a decode that otherwise succeeded.
        let mut teardown = Ok(());
        let pool = std::mem::take(&mut self.pool).into_values().map(Worker::retire);
        for worker in pool.collect::<Vec<_>>() {
            teardown = teardown.and(worker.join());
        }
        for worker in std::mem::take(&mut self.retired) {
            teardown = teardown.and(worker.join());
        }
        result?;
        teardown?;
        self.write_output()
    }

    /// The stitching loop. Commits fields in order, leaving `final_metadata` set
    /// to the metadata of whichever decoder reached end of input.
    fn decode_loop(&mut self) -> Result<()> {
        let mut current_seg = 0u64;
        let mut next_seg = 1u64;
        self.refill(next_seg)?;
        if !self.pool.contains_key(&current_seg) {
            // Nothing decodable (input shorter than the start offset).
            return Ok(());
        }

        loop {
            let region_start = self.seg_start(next_seg);
            let region_end = self.seg_start(next_seg + 1);

            // No further segment will be spawned (the next one lies past the
            // input, or the pool has no room for it until the current decoder
            // finishes): the current decoder is the final authority; drain it
            // to end of input, with the tape following it alone.
            if !self.pool.contains_key(&next_seg) {
                self.tape.set_reserve(None);
                while let Some(field) = self.pool.get_mut(&current_seg).unwrap().pop() {
                    self.commit(field)?;
                }
                self.absorb_outcome(current_seg)?;
                return Ok(());
            }

            // Phase 1: commit the current decoder's fields up to the next
            // decoder's region.
            loop {
                let reached = match self.pool.get_mut(&current_seg).unwrap().peek() {
                    Some(field) => field.info.file_loc >= region_start,
                    // Current reached end of input before the next region; it is
                    // the final authority.
                    None => {
                        self.absorb_outcome(current_seg)?;
                        return Ok(());
                    }
                };
                if reached {
                    break;
                }
                let field = self.pool.get_mut(&current_seg).unwrap().pop().unwrap();
                self.commit(field)?;
            }

            // Phase 2: in the overlap window, commit the current decoder's fields
            // while comparing against the next decoder, until `overlap_count`
            // consecutive fields match (stitch) or the window is exhausted.
            let mut run = 0usize;
            let mut stitched = false;
            loop {
                let in_window = match self.pool.get_mut(&current_seg).unwrap().peek() {
                    Some(field) => field.info.file_loc < region_end,
                    None => {
                        self.absorb_outcome(current_seg)?;
                        return Ok(());
                    }
                };
                if !in_window {
                    break;
                }
                let field = self.pool.get_mut(&current_seg).unwrap().pop().unwrap();
                let matched = self.compare_with_next(next_seg, &field);
                self.commit(field)?;
                if matched {
                    run += 1;
                    if run >= self.mt.overlap_count {
                        stitched = true;
                        break;
                    }
                } else {
                    run = 0;
                }
            }

            if stitched {
                // The next decoder, already past the matched fields, takes over.
                self.shutdown_worker(current_seg)?;
                current_seg = next_seg;
                next_seg += 1;
            } else {
                // The whole overlap disagreed: the earlier decoder stays
                // authoritative and the later decoder's work is thrown away.
                let produced = self.pool.get(&next_seg).is_some_and(|w| w.produced_any);
                let start = self.seg_start(next_seg);
                self.shutdown_worker(next_seg)?;
                if produced {
                    tracing::warn!(
                        segment_start_sample = start,
                        "Discarded a thread's work: no {}-field match found within {} overlapping fields; the earlier thread remains authoritative",
                        self.mt.overlap_count,
                        self.mt.distance_size,
                    );
                }
                next_seg += 1;
            }
            self.refill(next_seg)?;
        }
    }

    fn write_output(&mut self) -> Result<()> {
        if self.committed != 0 {
            tracing::info!("Completed: saving JSON and exiting.");
        } else {
            tracing::info!("Completed without handling any frames.");
        }
        self.writer.close(self.final_metadata.take())?;
        Ok(())
    }
}

/// Multithreaded counterpart to [`decode_all`]. Requires `mt.threads >= 1`;
/// `mt.threads == 0` is handled by the serial path. `start_offset` is the
/// absolute sample where decoding begins (`--offset`, 0 by default).
///
/// The input is streamed once, forward, by the [`Tape`]'s forerunner thread;
/// the workers never read, reopen, seek, or stat it, so this runs on
/// non-seekable inputs such as pipes. The decoders themselves skip past the
/// input before `start_offset`, so reading still begins at the stream's start.
pub fn decode_all_mt(
    reader: DecodeReader,
    writer: &mut DecodeWriter,
    spec: Arc<DecoderSpec>,
    mt: MtParams,
    start_offset: u64,
) -> Result<()> {
    let next_unassigned_needed = first_needed_offset(&spec, start_offset);
    let tape = Tape::new(reader, next_unassigned_needed);
    let spf = spec.samples_per_field();
    // A worker only needs to bank its own segment plus the handful of fields it
    // overlaps into the next segment to hand off (a one-field warm-up plus
    // `overlap_count` matches). Anything decoded beyond that is thrown away when
    // the worker is stitched out, so the buffer is kept tight to avoid wasted
    // decode work; a small margin keeps the hand-off from stalling on a live
    // decode. The cap bounds memory when --mt-distance-size is large; correctness
    // is unaffected, as workers stream further fields on demand. It also caps how
    // far ahead a worker reads the shared tape, bounding the tape's buffered span.
    const HANDOFF_MARGIN: usize = 3;
    const MAX_BUFFERED_FIELDS: usize = 256;
    let capacity = (mt.distance_size as usize)
        .saturating_add(mt.overlap_count)
        .saturating_add(HANDOFF_MARGIN)
        .clamp(4, MAX_BUFFERED_FIELDS);

    let mut orchestrator = MtOrchestrator {
        writer,
        spec,
        tape: Arc::clone(&tape),
        mt,
        global_base: start_offset,
        spf,
        capacity,
        pool: HashMap::new(),
        retired: Vec::new(),
        next_unassigned: 0,
        next_unassigned_needed,
        committed: 0,
        metadata: None,
        final_metadata: None,
    };
    // Tear down the forerunner thread whether the decode succeeded or failed
    // (the orchestrator has already joined every worker by the time it returns).
    let result = orchestrator.run();
    tape.shutdown();
    result
}
