//! Multithreaded decoding as a pipeline whose output is the serial decode's.
//!
//! Locating fields is serial: where a field starts follows from the one
//! before it. Everything around that runs in parallel. Threads demodulate
//! the input blocks ahead of the decoder and gather the fields it is
//! predicted to read ([`DemodBlocks`]); one thread locates the fields
//! ([`Decoder::locate`]); a pool measures each field's bursts
//! ([`LocatedField::measure`]); one thread locks the bursts and orders and
//! numbers the fields ([`FieldOrder::order`]); the pool renders each field's
//! picture ([`FieldRender::render`]); and the calling thread writes them in
//! order. Under a chroma carrier whose phase continues from field to field
//! (ME-SECAM, see [`DecoderSpec::chroma_phase_continuous`]) the pool renders
//! all but the chroma upconversion, the fields' carrier steps are chained in
//! order under the pool's lock ([`ConversionLoState::advance`]), and the
//! pool then finishes each field's chroma with its carrier. The input is
//! read once, forward, through the shared [`Tape`], from which the blocks are
//! taken without a copy where they lie within one chunk of it.

use std::any::Any;
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, Sender, SyncSender};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use anyhow::{anyhow, Result};
use tape_decode::{
    expected_track_phase, BlockInput, CarrierStep, ChromaCarrier, ConversionLoState, Decoder,
    DecoderMetadata, DecoderSpec, DemodBlocks, FieldJob, FieldOrder, FieldRender,
    FieldSequencer, LocatedField, MeasuredField, PendingChroma, RawBlock, UnwrittenField,
    WriteableField,
};

use crate::reader::DecodeReader;
use crate::tape::Tape;
use crate::writer::DecodeWriter;

/// Fields demodulated ahead of the decoder.
const DEMOD_AHEAD_FIELDS: usize = 5;
/// Located fields queued to measure: measuring goes first, so a few keep the
/// pool from waiting on the locating thread.
const MEASURE_QUEUE: usize = 4;

/// What the ordering thread hands the writer, in output order.
enum Sequenced {
    /// The rendered field with this index comes next.
    Render(usize),
    Duplicate { first_field: bool, seq_no: usize },
    Metadata(DecoderMetadata),
    /// The decode ended: the final metadata, or the error that ended it.
    Done(Result<Option<DecoderMetadata>>),
}

/// What reaches the ordering thread: the measured fields by their index in
/// input order, out of order, and the end of the located fields.
enum Measured {
    Field(usize, Box<MeasuredField>),
    /// The locating thread ended after this many fields, or with an error.
    End(Result<usize>),
}

enum Job {
    Measure(usize, Box<LocatedField>),
    Render(usize, Box<FieldRender>),
    /// Under a phase-continuous chroma carrier: render the field with this
    /// render index but for its chroma upconversion, as the carrier step
    /// with this chain index.
    RenderPicture { chain: usize, render: usize, field: Box<FieldRender> },
    /// Under a phase-continuous chroma carrier: the carrier step with this
    /// chain index of a field not written.
    StepUnwritten { chain: usize, field: Box<UnwrittenField> },
    /// Finish the chroma of the field with this render index, with its
    /// carrier if it has one.
    FinishChroma(usize, Box<PendingChroma>, Option<ChromaCarrier>),
}

/// The phase-continuous chroma carrier, advanced by the fields' steps in
/// their order as the pool takes them.
struct CarrierChain {
    lo: ConversionLoState,
    /// The chain index of the next step.
    next: usize,
    /// Steps taken ahead of `next`, with the field to finish, if written.
    waiting: BTreeMap<usize, (CarrierStep, Option<(usize, Box<PendingChroma>)>)>,
}

/// Where the ordering thread is: the index of the next field it orders and
/// the chroma track phase that field starts from, for the pool to measure
/// each field's bursts from the phase it is expected to start from.
struct OrderPosition(AtomicU64);

impl OrderPosition {
    fn set(&self, next: usize, track_phase: i64) {
        self.0.store(((next as u64) << 1) | track_phase as u64, Ordering::Relaxed);
    }

    /// The chroma track phase field `index` is expected to start from.
    fn expected_track_phase(&self, index: usize) -> i64 {
        let position = self.0.load(Ordering::Relaxed);
        let next = (position >> 1) as usize;
        expected_track_phase((position & 1) as i64, index.saturating_sub(next))
    }
}

/// The pool's jobs: finishing chroma, which frees a field, then measuring,
/// which the ordering thread waits on, before rendering. Each holds a
/// field's channels, so few are queued.
struct Jobs {
    queues: Mutex<Queues>,
    changed: Condvar,
    /// Renders queued before adding more waits.
    render_capacity: usize,
    /// Under a phase-continuous chroma carrier, fields queued to render or
    /// rendering until their chroma is finished, before adding more waits.
    /// Every field queued renders before the fields after it, so the carrier
    /// chain always has its next step queued or in work.
    carrier_capacity: usize,
    /// Located fields not yet ordered before locating more waits: measuring
    /// goes first, so without a bound a pool slower to render than to
    /// measure piles up measured fields in front of the ordering thread.
    unordered_capacity: usize,
}

struct Queues {
    measure: VecDeque<(usize, Box<LocatedField>)>,
    /// `Job::Render`, `Job::RenderPicture` and `Job::StepUnwritten`.
    render: VecDeque<Job>,
    /// `Job::FinishChroma`.
    finish: VecDeque<Job>,
    /// Under a phase-continuous chroma carrier, its chain.
    carrier: Option<CarrierChain>,
    /// Fields of the chain not yet finished.
    carrier_fields: usize,
    /// Fields queued to measure, measuring or measured, not yet ordered.
    unordered: usize,
    /// No more jobs come; the pool ends once the queues are empty.
    finished: bool,
    /// The decode stopped; the pool ends now.
    stopped: bool,
}

impl Jobs {
    fn new(spec: &DecoderSpec, threads: usize) -> Self {
        let carrier = spec.chroma_phase_continuous().then(|| CarrierChain {
            lo: ConversionLoState::new(spec),
            next: 0,
            waiting: BTreeMap::new(),
        });
        Self {
            queues: Mutex::new(Queues {
                measure: VecDeque::new(),
                render: VecDeque::new(),
                finish: VecDeque::new(),
                carrier,
                carrier_fields: 0,
                unordered: 0,
                finished: false,
                stopped: false,
            }),
            changed: Condvar::new(),
            render_capacity: threads,
            carrier_capacity: 2 * threads,
            unordered_capacity: MEASURE_QUEUE + threads,
        }
    }

    /// Queue a job, waiting while its kind's queue is full; `false` once the
    /// decode stopped.
    fn push(&self, job: Job) -> bool {
        let mut queues = self.queues.lock().unwrap();
        loop {
            if queues.stopped {
                return false;
            }
            let room = match job {
                Job::Measure(..) => {
                    queues.measure.len() < MEASURE_QUEUE
                        && queues.unordered < self.unordered_capacity
                }
                Job::Render(..) => queues.render.len() < self.render_capacity,
                Job::RenderPicture { .. } | Job::StepUnwritten { .. } => {
                    queues.carrier_fields < self.carrier_capacity
                }
                Job::FinishChroma(..) => unreachable!("finishing is queued by the carrier chain"),
            };
            if room {
                break;
            }
            queues = self.changed.wait(queues).unwrap();
        }
        match job {
            Job::Measure(index, field) => {
                queues.measure.push_back((index, field));
                queues.unordered += 1;
            }
            Job::RenderPicture { .. } | Job::StepUnwritten { .. } => {
                queues.carrier_fields += 1;
                queues.render.push_back(job);
            }
            job => queues.render.push_back(job),
        }
        self.changed.notify_all();
        true
    }

    /// Take the carrier step with chain index `chain`, with the field it
    /// finishes, if written: chain the steps now in order and queue their
    /// fields to finish.
    fn carrier_step(
        &self,
        spec: &DecoderSpec,
        chain: usize,
        step: CarrierStep,
        pending: Option<(usize, Box<PendingChroma>)>,
    ) {
        let mut queues = self.queues.lock().unwrap();
        let queues = &mut *queues;
        let carrier = queues
            .carrier
            .as_mut()
            .expect("carrier steps only under a phase-continuous chroma carrier");
        carrier.waiting.insert(chain, (step, pending));
        while let Some((step, pending)) = carrier.waiting.remove(&carrier.next) {
            carrier.next += 1;
            let field_carrier = carrier.lo.advance(spec, step);
            match pending {
                Some((render, pending)) => {
                    queues.finish.push_back(Job::FinishChroma(render, pending, field_carrier));
                }
                None => queues.carrier_fields -= 1,
            }
        }
        self.changed.notify_all();
    }

    /// A field of the carrier chain was finished.
    fn chroma_finished(&self) {
        self.queues.lock().unwrap().carrier_fields -= 1;
        self.changed.notify_all();
    }

    /// The next job, `None` once the pool is to end.
    fn pop(&self) -> Option<Job> {
        let mut queues = self.queues.lock().unwrap();
        loop {
            if queues.stopped {
                return None;
            }
            let job = queues.finish.pop_front().or_else(|| {
                queues
                    .measure
                    .pop_front()
                    .map(|(index, field)| Job::Measure(index, field))
                    .or_else(|| queues.render.pop_front())
            });
            if let Some(job) = job {
                self.changed.notify_all();
                return Some(job);
            }
            if queues.finished {
                return None;
            }
            queues = self.changed.wait(queues).unwrap();
        }
    }

    /// A measured field was taken to order.
    fn ordered(&self) {
        self.queues.lock().unwrap().unordered -= 1;
        self.changed.notify_all();
    }

    fn finish(&self) {
        self.queues.lock().unwrap().finished = true;
        self.changed.notify_all();
    }

    fn stop(&self) {
        let mut queues = self.queues.lock().unwrap();
        queues.stopped = true;
        queues.measure.clear();
        queues.render.clear();
        queues.finish.clear();
        queues.carrier = None;
        self.changed.notify_all();
    }
}

/// Decode `reader` through the pipeline with `threads` threads each for
/// demodulation and for measuring and rendering; the output is
/// [`crate::decode::decode_all`]'s. `start_offset` is the absolute sample
/// where decoding begins (`--offset`, 0 by default).
pub fn decode_all_mt(
    reader: DecodeReader,
    writer: &mut DecodeWriter,
    spec: Arc<DecoderSpec>,
    threads: usize,
    start_offset: u64,
) -> Result<()> {
    let start_needed = first_needed_offset(&spec, start_offset);
    let tape = Tape::new(reader, start_needed);
    let stop = Arc::new(AtomicBool::new(false));
    let input = Arc::new(TapeInput {
        tape: Arc::clone(&tape),
        stop: Arc::clone(&stop),
    });
    let blocks = DemodBlocks::shared(Arc::clone(&spec), DEMOD_AHEAD_FIELDS, input);
    let jobs = Arc::new(Jobs::new(&spec, threads));
    let position = Arc::new(OrderPosition(AtomicU64::new(0)));

    let demodulators: Vec<JoinHandle<()>> = (0..threads)
        .map(|_| {
            let blocks = Arc::clone(&blocks);
            thread::spawn(move || blocks.demodulate_ahead())
        })
        .collect();

    let (measured_tx, measured_rx) = channel::<Measured>();
    let (rendered_tx, rendered_rx) = sync_channel::<(usize, WriteableField)>(4 * threads);
    let workers: Vec<JoinHandle<()>> = (0..threads)
        .map(|_| {
            let (spec, jobs, position, measured, rendered) = (
                Arc::clone(&spec),
                Arc::clone(&jobs),
                Arc::clone(&position),
                measured_tx.clone(),
                rendered_tx.clone(),
            );
            thread::spawn(move || work(&spec, &jobs, &position, &measured, &rendered))
        })
        .collect();
    drop(rendered_tx);

    let locator = {
        let (spec, tape, blocks, jobs) = (
            Arc::clone(&spec),
            Arc::clone(&tape),
            Arc::clone(&blocks),
            Arc::clone(&jobs),
        );
        thread::spawn(move || {
            let outcome = locate_fields(&spec, &tape, blocks, start_offset, &jobs);
            let _ = measured_tx.send(Measured::End(outcome));
        })
    };

    let (sequence_tx, sequence_rx) = sync_channel::<Sequenced>(4 * threads);
    let orderer = {
        let (spec, jobs, position) = (Arc::clone(&spec), Arc::clone(&jobs), Arc::clone(&position));
        thread::spawn(move || {
            let outcome = order_fields(spec, &measured_rx, &jobs, &position, &sequence_tx);
            jobs.finish();
            let _ = sequence_tx.send(Sequenced::Done(outcome));
        })
    };

    let written = write_in_order(writer, &sequence_rx, &rendered_rx);

    // Tear down: wake every thread waiting on the input, on blocks to claim
    // or on jobs.
    stop.store(true, Ordering::Relaxed);
    tape.wake_readers();
    blocks.stop();
    jobs.stop();
    drop(sequence_rx);
    drop(rendered_rx);
    let mut teardown = locator.join().map_err(panic_error);
    teardown = teardown.and(orderer.join().map_err(panic_error));
    for handle in workers {
        teardown = teardown.and(handle.join().map_err(panic_error));
    }
    for handle in demodulators {
        teardown = teardown.and(handle.join().map_err(panic_error));
    }
    tape.shutdown();
    let final_metadata = written?;
    teardown?;
    if writer.field_count() != 0 {
        tracing::info!("Completed: saving JSON and exiting.");
    } else {
        tracing::info!("Completed without handling any frames.");
    }
    writer.close(final_metadata)?;
    Ok(())
}

/// The tape as the blocks' input: the decoder's progress keeps the input
/// it still needs, and the threads working ahead of it take what is left.
struct TapeInput {
    tape: Arc<Tape>,
    stop: Arc<AtomicBool>,
}

impl BlockInput for TapeInput {
    fn block(&self, start: u64) -> Option<RawBlock> {
        self.tape.block(start, &self.stop)
    }

    fn release(&self, start: u64) {
        self.tape.release(start);
    }
}

/// The first absolute sample a decoder started at `start_offset` will read:
/// a decode call with an empty window does no work, but reports exactly the
/// offset a serial decode would skip its input to.
fn first_needed_offset(spec: &Arc<DecoderSpec>, start_offset: u64) -> u64 {
    let mut probe = Decoder::new(Arc::clone(spec), start_offset);
    probe.decode(&[], 0, false).0
}

/// The error for a thread's panic payload, carrying its message.
fn panic_error(payload: Box<dyn Any + Send>) -> anyhow::Error {
    let message = payload
        .downcast_ref::<&str>()
        .copied()
        .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
        .unwrap_or("non-string panic payload");
    anyhow!("decoder thread panicked: {message}")
}

/// A pool thread: measure and render fields until the decode is done.
fn work(
    spec: &DecoderSpec,
    jobs: &Jobs,
    position: &OrderPosition,
    measured: &Sender<Measured>,
    rendered: &SyncSender<(usize, WriteableField)>,
) {
    while let Some(job) = jobs.pop() {
        let sent = match job {
            Job::Measure(index, field) => {
                let track_phase = position.expected_track_phase(index);
                let field = field.measure(spec, track_phase);
                measured.send(Measured::Field(index, Box::new(field))).is_ok()
            }
            Job::Render(index, render) => rendered.send((index, render.render(spec))).is_ok(),
            Job::RenderPicture {
                chain,
                render,
                field,
            } => {
                let pending = field.render_picture(spec);
                let step = pending.carrier_step();
                jobs.carrier_step(spec, chain, step, Some((render, Box::new(pending))));
                true
            }
            Job::StepUnwritten { chain, field } => {
                jobs.carrier_step(spec, chain, field.carrier_step(spec), None);
                true
            }
            Job::FinishChroma(index, pending, carrier) => {
                let field = pending.finish(spec, carrier);
                jobs.chroma_finished();
                rendered.send((index, field)).is_ok()
            }
        };
        if !sent {
            return;
        }
    }
}

/// The locating thread: locate the fields from the blocks and hand them to
/// the pool to measure, returning how many there were.
fn locate_fields(
    spec: &Arc<DecoderSpec>,
    tape: &Tape,
    blocks: Arc<DemodBlocks>,
    start_offset: u64,
    jobs: &Jobs,
) -> Result<usize> {
    let mut decoder = Decoder::with_demod_blocks(Arc::clone(spec), start_offset, blocks);
    let mut located = 0usize;
    while let Some(field) = decoder.locate_next() {
        if !jobs.push(Job::Measure(located, Box::new(field))) {
            return Err(anyhow!("the decode stopped"));
        }
        located += 1;
    }
    // The blocks end where the input does, or where reading it failed.
    match tape.failure() {
        Some(error) => Err(error),
        None => Ok(located),
    }
}

/// The ordering thread: order the measured fields as they were located,
/// hand their rendering to the pool and their order to the writer, and
/// return the final metadata.
fn order_fields(
    spec: Arc<DecoderSpec>,
    measured: &Receiver<Measured>,
    jobs: &Jobs,
    position: &OrderPosition,
    sequence: &SyncSender<Sequenced>,
) -> Result<Option<DecoderMetadata>> {
    let phase_continuous = spec.chroma_phase_continuous();
    let mut order = FieldOrder::new(spec);
    position.set(0, order.track_phase());
    let mut waiting: BTreeMap<usize, Box<MeasuredField>> = BTreeMap::new();
    let mut next = 0usize;
    let mut end: Option<usize> = None;
    let mut renders = 0usize;
    let mut carrier_steps = 0usize;
    let mut metadata_sent = false;
    let gone = || anyhow!("the writer stopped");

    while end != Some(next) {
        let Some(field) = waiting.remove(&next) else {
            match measured
                .recv()
                .map_err(|_| anyhow!("the locating thread ended without its outcome"))?
            {
                Measured::Field(index, field) => {
                    waiting.insert(index, field);
                }
                Measured::End(outcome) => end = Some(outcome?),
            }
            continue;
        };
        next += 1;
        jobs.ordered();
        let field_jobs = order.order(*field);
        position.set(next, order.track_phase());
        if !metadata_sent {
            if let Some(metadata) = order.metadata() {
                sequence.send(Sequenced::Metadata(metadata)).map_err(|_| gone())?;
                metadata_sent = true;
            }
        }
        for job in field_jobs {
            let entry = match job {
                FieldJob::Render(field) => {
                    let job = if phase_continuous {
                        carrier_steps += 1;
                        Job::RenderPicture {
                            chain: carrier_steps - 1,
                            render: renders,
                            field,
                        }
                    } else {
                        Job::Render(renders, field)
                    };
                    if !jobs.push(job) {
                        return Err(gone());
                    }
                    renders += 1;
                    Sequenced::Render(renders - 1)
                }
                FieldJob::Duplicate { first_field, seq_no } => {
                    Sequenced::Duplicate { first_field, seq_no }
                }
                FieldJob::Unwritten(field) => {
                    carrier_steps += 1;
                    let job = Job::StepUnwritten {
                        chain: carrier_steps - 1,
                        field,
                    };
                    if !jobs.push(job) {
                        return Err(gone());
                    }
                    continue;
                }
            };
            sequence.send(entry).map_err(|_| gone())?;
        }
    }
    Ok(order.metadata())
}

/// Write the fields in the ordering thread's order as they are rendered,
/// returning the final metadata.
fn write_in_order(
    writer: &mut DecodeWriter,
    sequence: &Receiver<Sequenced>,
    rendered: &Receiver<(usize, WriteableField)>,
) -> Result<Option<DecoderMetadata>> {
    let mut sequencer = FieldSequencer::default();
    let mut waiting: HashMap<usize, WriteableField> = HashMap::new();
    let mut metadata = None;
    loop {
        let entry = sequence
            .recv()
            .map_err(|_| anyhow!("the ordering thread ended without its outcome"))?;
        let field = match entry {
            Sequenced::Render(index) => {
                let field = loop {
                    if let Some(field) = waiting.remove(&index) {
                        break field;
                    }
                    let (done, field) = rendered
                        .recv()
                        .map_err(|_| anyhow!("the render threads ended early"))?;
                    waiting.insert(done, field);
                };
                sequencer.place(field)
            }
            Sequenced::Duplicate { first_field, seq_no } => {
                sequencer.duplicate(first_field, seq_no)
            }
            Sequenced::Metadata(first) => {
                metadata = Some(first);
                continue;
            }
            Sequenced::Done(outcome) => return outcome,
        };
        writer.write_writeable(&field, metadata.as_ref())?;
    }
}
