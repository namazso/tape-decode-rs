//! The input shared by the multithreaded decode's threads.
//!
//! A dedicated forerunner thread owns the source and is the only thing that
//! reads it: it seeks to the first sample the decode needs, then streams the
//! input forward, once, as chunks of shared samples, staying ahead of the
//! furthest sample any thread has asked for. The threads taking blocks are
//! pure consumers: they take the lock, share or copy out the samples of a
//! block, and, if those samples are not buffered yet, park on a condvar until
//! the forerunner delivers them. The forerunner reads with no lock held, so
//! the read never blocks the consumers, and takes the lock only to append the
//! chunk it just read. The decoder publishes the first sample it still needs,
//! and the forerunner drops the chunks before it as it appends. Because the
//! source is only ever read forward, this works on non-seekable inputs such
//! as pipes.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::anyhow;
use tape_decode::{RawBlock, BLOCKSIZE};

use crate::reader::{DecodeReader, SpareBuffers};

/// How far ahead of the furthest requested sample the forerunner keeps the
/// buffer filled, so blocks are found already buffered.
const TAPE_READ_AHEAD: u64 = 8 << 20;

pub(crate) struct Tape {
    /// Buffered input and its bookkeeping. Every critical section here is a
    /// short share, copy or append; the read happens off-lock in the
    /// forerunner.
    state: Mutex<BufState>,
    /// Signalled when the forerunner extends the frontier or reaches EOF;
    /// waited on by threads blocked for samples not yet buffered.
    data_ready: Condvar,
    /// Signalled when a request raises `demand` (or on shutdown); waited on
    /// by the forerunner once it has read far enough ahead of demand.
    more_demand: Condvar,
    /// The forerunner's join handle, taken and joined by `shutdown`.
    forerunner: Mutex<Option<JoinHandle<()>>>,
    /// The first sample the decoder still needs, which only ever advances:
    /// the buffer is kept from there.
    progress: AtomicU64,
    /// Where the chunks no block holds go back to the source once dropped.
    spares: SpareBuffers,
}

/// Consecutive input samples from absolute sample `start`, as the source
/// read them, shared by every block within them.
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
    /// The input error that ended the stream, rendered with its cause chain.
    error: Option<String>,
    /// Tells the forerunner to stop reading and exit. Raised under the lock,
    /// like every stop flag a waiter on the tape's condvars checks: the waiter
    /// checks it with the lock held and parks releasing the lock atomically,
    /// so it either sees the flag before parking or is parked when the notify
    /// that follows the raise arrives.
    stop: bool,
    /// Highest absolute offset any request has reached. The forerunner reads
    /// up to `demand + TAPE_READ_AHEAD`. Reading ahead of actual demand
    /// (rather than to a fixed cap) means it can never park while a request
    /// still waits for input it chose not to read, so there is no deadlock.
    demand: u64,
}

impl BufState {
    /// The index of the chunk holding absolute sample `at`, which is buffered.
    fn chunk_index(&self, at: u64) -> usize {
        self.chunks.partition_point(|chunk| chunk.end() <= at)
    }

    /// The `BLOCKSIZE` samples from `from`, which are buffered: shared when
    /// they lie within one chunk, copied otherwise.
    fn block(&self, from: u64) -> RawBlock {
        let first = self.chunk_index(from);
        let chunk = &self.chunks[first];
        let offset = (from - chunk.start) as usize;
        if offset + BLOCKSIZE <= chunk.samples.len() {
            return RawBlock::shared(Arc::clone(&chunk.samples), offset);
        }
        let to = from + BLOCKSIZE as u64;
        let mut samples = Vec::with_capacity(BLOCKSIZE);
        let mut at = from;
        for chunk in self.chunks.range(first..) {
            if at >= to {
                break;
            }
            let lo = (at - chunk.start) as usize;
            let hi = (to.min(chunk.end()) - chunk.start) as usize;
            samples.extend_from_slice(&chunk.samples[lo..hi]);
            at = chunk.start + hi as u64;
        }
        RawBlock::owned(samples)
    }
}

impl Tape {
    /// Build the tape and spawn its forerunner thread, which owns `source` for
    /// the rest of the decode. `first` is the first sample the decoder will
    /// need: the forerunner starts reading there. [`Tape::shutdown`] must be
    /// called once decoding finishes so the thread is joined.
    pub(crate) fn new(source: DecodeReader, first: u64) -> Arc<Self> {
        let tape = Arc::new(Self {
            state: Mutex::new(BufState {
                chunks: VecDeque::new(),
                start: first,
                end: first,
                eof: false,
                error: None,
                stop: false,
                demand: 0,
            }),
            data_ready: Condvar::new(),
            more_demand: Condvar::new(),
            forerunner: Mutex::new(None),
            progress: AtomicU64::new(first),
            spares: source.spares(),
        });
        let runner = Arc::clone(&tape);
        let handle = thread::spawn(move || runner.forerun(source, first));
        *tape.forerunner.lock().unwrap() = Some(handle);
        tape
    }

    /// The input error that ended the stream, if one did.
    pub(crate) fn failure(&self) -> Option<anyhow::Error> {
        let state = self.state.lock().unwrap();
        state.error.as_ref().map(|message| anyhow!("{message}"))
    }

    /// The decoder no longer needs the samples before `start`; they are
    /// dropped as the forerunner next appends.
    pub(crate) fn release(&self, start: u64) {
        self.progress.fetch_max(start, Ordering::Relaxed);
    }

    /// Drop the buffered chunks that end before the decoder's progress.
    fn drop_prefix(&self, state: &mut BufState) {
        let floor = self.progress.load(Ordering::Relaxed);
        while state.chunks.front().is_some_and(|chunk| chunk.end() <= floor) {
            let chunk = state.chunks.pop_front().expect("checked to exist");
            // A chunk a block still holds is freed with the block.
            if let Ok(samples) = Arc::try_unwrap(chunk.samples) {
                self.spares.give(samples);
            }
        }
        state.start = state.chunks.front().map_or(state.end, |chunk| chunk.start);
    }

    /// The `BLOCKSIZE` samples from `from`, waiting until they are buffered;
    /// `None` when the input ends short of them or fails, once `stop` is
    /// raised, or once the samples are dropped.
    pub(crate) fn block(&self, from: u64, stop: &AtomicBool) -> Option<RawBlock> {
        let target = from + BLOCKSIZE as u64;
        let mut state = self.state.lock().unwrap();
        loop {
            if stop.load(Ordering::Relaxed) || from < state.start {
                return None;
            }
            if state.end >= target {
                return Some(state.block(from));
            }
            if state.eof {
                return None;
            }
            // Not buffered yet: raise the forerunner's read target to cover
            // this block, then wait for it to deliver. Because it always reads
            // ahead of `demand`, raising it can never leave a request blocked
            // on skipped input.
            if target > state.demand {
                state.demand = target;
                self.more_demand.notify_one();
            }
            state = self.data_ready.wait(state).unwrap();
        }
    }

    /// The forerunner thread body: own the source, seek it to `first` (the
    /// first sample the decoder needs), and stream it forward into the shared
    /// buffer, keeping the frontier `TAPE_READ_AHEAD` ahead of the furthest
    /// requested sample. The reads run with no lock held; the lock is taken
    /// only to append a chunk (or mark EOF) and wake waiting threads.
    fn forerun(&self, mut source: DecodeReader, first: u64) {
        let mut read = source.seek_samples(first).map(|()| None::<Vec<f32>>);
        loop {
            let mut state = self.state.lock().unwrap();
            self.drop_prefix(&mut state);
            match read {
                Ok(None) => {}
                Ok(Some(samples)) if samples.is_empty() => state.eof = true,
                Ok(Some(samples)) => {
                    let start = state.end;
                    state.end += samples.len() as u64;
                    state.chunks.push_back(Chunk {
                        start,
                        samples: Arc::new(samples),
                    });
                }
                // Ends the stream like EOF so waiters wake; `failure` reports
                // it once the blocks run out.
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

    /// Wake every thread waiting for input to see its stop flag, raised
    /// before this call.
    pub(crate) fn wake_readers(&self) {
        let _state = self.state.lock().unwrap();
        self.data_ready.notify_all();
    }

    /// Stop the forerunner thread and join it. Must be called once decoding is
    /// finished, so the thread releases its reference and the tape can be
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
