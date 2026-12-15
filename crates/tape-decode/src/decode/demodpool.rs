//! Block demodulation shared between a decoder and threads working ahead of
//! it. A block's demod depends only on its input samples, and so, with level
//! detection, does a field's sync pulse search on the blocks it is read
//! from: any thread may produce either, and the decoder takes them as it
//! reaches them.
//!
//! Blocks are demodulated straight into strips: per-channel buffers spanning
//! many consecutive blocks, where a field is a range of samples rather than a
//! copy of its blocks. Consecutive strips overlap by the longest field, so
//! every field lies within one strip; the blocks of the overlap are written
//! to both.

use std::collections::{BTreeMap, BTreeSet};
use std::mem::MaybeUninit;
use std::ops::Deref;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, Weak};

use super::sync::{find_sync_pulses, SyncPulses};
use super::{decode_video_block, BlockOutput, BLOCKSIZE};
use crate::spec::DecoderSpec;

/// The input samples shared demodulation reads its blocks from.
pub trait BlockInput: Send + Sync {
    /// The `BLOCKSIZE` input samples from absolute sample `start`, waiting
    /// until they are read; `None` when the input ends short of them.
    fn block(&self, start: u64) -> Option<RawBlock>;
    /// No block before absolute sample `start` will be asked for any more.
    fn release(&self, start: u64);
}

/// One block's `BLOCKSIZE` input samples: a range of a shared buffer, so a
/// block within one buffer of the input needs no copy.
pub struct RawBlock {
    samples: Arc<Vec<f32>>,
    offset: usize,
}

impl RawBlock {
    /// The block at `offset` of `samples`.
    pub fn shared(samples: Arc<Vec<f32>>, offset: usize) -> Self {
        assert!(
            offset + BLOCKSIZE <= samples.len(),
            "a block lies within its buffer"
        );
        Self { samples, offset }
    }

    /// A block of its own samples.
    pub fn owned(samples: Vec<f32>) -> Self {
        Self::shared(Arc::new(samples), 0)
    }
}

impl Deref for RawBlock {
    type Target = [f32];

    fn deref(&self) -> &[f32] {
        &self.samples[self.offset..self.offset + BLOCKSIZE]
    }
}

/// Demodulated blocks for one decoder, filled ahead of it by any number of
/// threads (see [`DemodBlocks::demodulate_ahead`]), and the fields gathered
/// from them that the decoder is predicted to read (see
/// [`DemodBlocks::predict`]).
pub struct DemodBlocks {
    spec: Arc<DecoderSpec>,
    /// Where blocks are read from, when threads demodulate ahead of the
    /// decoder; a decoder without it hands each field's input over.
    input: Option<Arc<dyn BlockInput>>,
    /// How many blocks past the first one the decoder still needs are
    /// demodulated ahead.
    ahead: usize,
    /// The most blocks a field is read from.
    field_blocks: usize,
    /// Blocks between the starts of consecutive strips; a strip holds
    /// `stride + field_blocks` blocks.
    stride: usize,
    /// Strip buffers no strip holds any more, to reuse.
    spare: Arc<SpareStrips>,
    state: Mutex<State>,
    changed: Condvar,
}

/// Strip buffers no strip holds any more.
type SpareStrips = Mutex<Vec<Box<[MaybeUninit<f32>]>>>;

/// The blocks `begin..end` a field is read from.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) struct FieldBlocks {
    pub begin: usize,
    pub end: usize,
}

impl FieldBlocks {
    /// The blocks a field read from input sample `readloc` needs.
    pub fn at(spec: &DecoderSpec, readloc: u64) -> Self {
        let usable_blocksize = spec.usable_blocksize();
        let block_begin = readloc as usize / BLOCKSIZE * BLOCKSIZE;
        let block_end = block_begin + (blocks_read(spec) * BLOCKSIZE);
        Self {
            begin: block_begin / usable_blocksize,
            end: (block_end / usable_blocksize) + 1,
        }
    }

    /// The most blocks [`Self::at`] returns.
    fn max_len(spec: &DecoderSpec) -> usize {
        (blocks_read(spec) * BLOCKSIZE).div_ceil(spec.usable_blocksize()) + 2
    }
}

/// `BLOCKSIZE` windows a field reads.
fn blocks_read(spec: &DecoderSpec) -> usize {
    (spec.readlen() / BLOCKSIZE) + 2
}

/// A field's channels gathered from its blocks, with their sync pulse search
/// under level detection.
pub(super) struct GatheredField {
    pub video: FieldVideo,
    pub pulses: SyncPulses,
}

/// The four channels of a field: a range of one strip.
#[derive(Clone)]
pub(super) struct FieldVideo {
    strip: Arc<Strip>,
    start: usize,
    len: usize,
}

impl FieldVideo {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn demod(&self) -> &[f32] {
        self.strip.channel(DEMOD, self.start, self.len)
    }

    pub fn demod_05(&self) -> &[f32] {
        self.strip.channel(DEMOD_05, self.start, self.len)
    }

    /// Empty without chroma processing.
    pub fn demod_burst(&self) -> &[f32] {
        if self.strip.channels > BURST {
            self.strip.channel(BURST, self.start, self.len)
        } else {
            &[]
        }
    }

    pub fn envelope(&self) -> &[f32] {
        self.strip.channel(ENVELOPE, self.start, self.len)
    }
}

/// A strip's channels, in their order; the burst channel only with chroma
/// processing.
const DEMOD: usize = 0;
const DEMOD_05: usize = 1;
const ENVELOPE: usize = 2;
const BURST: usize = 3;

/// The channels of consecutive blocks from `first_block`, each block written
/// once by the thread that demodulated it. A range is read only after its
/// blocks were published as ready under the pool's lock, which orders the
/// reads after the writes.
struct Strip {
    first_block: usize,
    channels: usize,
    /// Samples per channel.
    capacity: usize,
    usable_blocksize: usize,
    data: *mut MaybeUninit<f32>,
    data_len: usize,
    spare: Weak<SpareStrips>,
}

// SAFETY: threads write disjoint blocks, and read only blocks whose writes
// the pool's lock has published.
unsafe impl Send for Strip {}
unsafe impl Sync for Strip {}

/// Spare strip buffers kept for reuse, so the pages of a new strip need not
/// be faulted in again.
const SPARE_STRIPS: usize = 3;

impl Strip {
    fn new(pool: &DemodBlocks, first_block: usize) -> Self {
        let usable_blocksize = pool.spec.usable_blocksize();
        let channels = if pool.spec.chroma_burst_block_fft_gain.is_some() {
            4
        } else {
            3
        };
        let capacity = (pool.stride + pool.field_blocks) * usable_blocksize;
        let data_len = channels * capacity;
        let buffer = pool
            .spare
            .lock()
            .unwrap()
            .pop()
            .unwrap_or_else(|| Box::new_uninit_slice(data_len));
        assert_eq!(
            buffer.len(),
            data_len,
            "spare strips are of the pool's size"
        );
        Self {
            first_block,
            channels,
            capacity,
            usable_blocksize,
            data: Box::into_raw(buffer).cast(),
            data_len,
            spare: Arc::downgrade(&pool.spare),
        }
    }

    fn contains(&self, block: usize) -> bool {
        (self.first_block..self.first_block + self.capacity / self.usable_blocksize)
            .contains(&block)
    }

    /// `block`'s samples of `channel`.
    ///
    /// # Safety
    /// No other thread writes or reads `block` of this strip until the block
    /// is published.
    #[allow(clippy::mut_from_ref)]
    unsafe fn block_mut(&self, channel: usize, block: usize) -> &mut [f32] {
        assert!(
            channel < self.channels && self.contains(block),
            "block {block} is outside the strip"
        );
        let offset = channel * self.capacity + (block - self.first_block) * self.usable_blocksize;
        // SAFETY: in bounds by the assert; exclusive by the caller. The block
        // is written whole before it is read.
        unsafe {
            std::slice::from_raw_parts_mut(self.data.add(offset).cast(), self.usable_blocksize)
        }
    }

    /// Where `block`'s channels are demodulated to.
    ///
    /// # Safety
    /// As [`Self::block_mut`].
    unsafe fn output(&self, block: usize) -> BlockOutput<'_> {
        // SAFETY: as the caller's; the channels are disjoint.
        unsafe {
            BlockOutput {
                demod: self.block_mut(DEMOD, block),
                demod_05: self.block_mut(DEMOD_05, block),
                demod_burst: (self.channels > BURST).then(|| self.block_mut(BURST, block)),
                envelope: self.block_mut(ENVELOPE, block),
            }
        }
    }

    /// Copy `block`'s channels from `other`, where it is written.
    ///
    /// # Safety
    /// As [`Self::block_mut`], for this strip.
    unsafe fn copy_block(&self, block: usize, other: &Strip) {
        for channel in 0..self.channels {
            let source = other.channel(
                channel,
                (block - other.first_block) * other.usable_blocksize,
                other.usable_blocksize,
            );
            // SAFETY: as the caller's.
            unsafe { self.block_mut(channel, block) }.copy_from_slice(source);
        }
    }

    /// Samples `start..start + len` of `channel`, of blocks written.
    fn channel(&self, channel: usize, start: usize, len: usize) -> &[f32] {
        assert!(
            channel < self.channels && start + len <= self.capacity,
            "range outside the strip"
        );
        // SAFETY: in bounds by the assert; a `FieldVideo` covers only blocks
        // published as written.
        unsafe {
            std::slice::from_raw_parts(self.data.add(channel * self.capacity + start).cast(), len)
        }
    }

    fn view(self: &Arc<Self>, field: FieldBlocks) -> FieldVideo {
        assert!(
            self.contains(field.begin) && self.contains(field.end - 1),
            "the field lies within its strip"
        );
        FieldVideo {
            strip: Arc::clone(self),
            start: (field.begin - self.first_block) * self.usable_blocksize,
            len: (field.end - field.begin) * self.usable_blocksize,
        }
    }
}

impl Drop for Strip {
    fn drop(&mut self) {
        // SAFETY: from `Box::into_raw` of a slice of `data_len` in `new`.
        let buffer =
            unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(self.data, self.data_len)) };
        if let Some(spare) = self.spare.upgrade() {
            let mut spare = spare.lock().unwrap();
            if spare.len() < SPARE_STRIPS {
                spare.push(buffer);
            }
        }
    }
}

enum Gather {
    Predicted,
    InProgress,
    Ready(Box<GatheredField>),
}

struct State {
    /// Blocks written to their strips.
    ready: BTreeSet<usize>,
    in_progress: BTreeSet<usize>,
    /// Blocks below this one are claimed or no longer needed.
    next_unclaimed: usize,
    /// The first block the decoder still needs.
    needed_from: usize,
    /// Strips by their index: strip `k` starts at block `k * stride`.
    strips: BTreeMap<usize, Arc<Strip>>,
    fields: BTreeMap<FieldBlocks, Gather>,
    stopped: bool,
}

impl State {
    /// A predicted field whose blocks are all demodulated.
    fn gatherable(&self) -> Option<FieldBlocks> {
        self.fields.iter().find_map(|(&field, gather)| {
            let ready = matches!(gather, Gather::Predicted)
                && (field.begin..field.end).all(|block| self.ready.contains(&block));
            ready.then_some(field)
        })
    }
}

impl DemodBlocks {
    /// Blocks for a decoder that hands each field's input over and
    /// demodulates its blocks itself.
    pub(super) fn private(spec: Arc<DecoderSpec>) -> Arc<Self> {
        Self::new(spec, 0, None)
    }

    /// Blocks read from `input`, which threads in
    /// [`Self::demodulate_ahead`] demodulate up to `ahead_fields` fields
    /// past the decoder's position.
    pub fn shared(
        spec: Arc<DecoderSpec>,
        ahead_fields: usize,
        input: Arc<dyn BlockInput>,
    ) -> Arc<Self> {
        Self::new(spec, ahead_fields, Some(input))
    }

    fn new(
        spec: Arc<DecoderSpec>,
        ahead_fields: usize,
        input: Option<Arc<dyn BlockInput>>,
    ) -> Arc<Self> {
        let fields = ahead_fields as u64 * spec.bytes_per_field() + spec.readlen() as u64;
        let ahead = fields.div_ceil(spec.usable_blocksize() as u64) as usize + 2;
        let field_blocks = FieldBlocks::max_len(&spec);
        Arc::new(Self {
            spec,
            input,
            ahead,
            field_blocks,
            // A strip spans what is demodulated ahead, but at least two
            // fields, so that at most a third of the blocks is written twice.
            stride: ahead.max(2 * field_blocks),
            spare: Arc::default(),
            state: Mutex::new(State {
                ready: BTreeSet::new(),
                in_progress: BTreeSet::new(),
                next_unclaimed: 0,
                needed_from: 0,
                strips: BTreeMap::new(),
                fields: BTreeMap::new(),
                stopped: false,
            }),
            changed: Condvar::new(),
        })
    }

    /// Whether blocks are read from a shared input, ahead of the decoder.
    pub(super) fn is_shared(&self) -> bool {
        self.input.is_some()
    }

    /// The input samples block `block` is demodulated from: `BLOCKSIZE`
    /// samples from the returned absolute offset.
    fn block_start(&self, block: usize) -> u64 {
        (block * self.spec.usable_blocksize()) as u64
    }

    fn shared_input(&self) -> &dyn BlockInput {
        self.input
            .as_deref()
            .expect("only shared blocks are read from their input")
    }

    /// A demodulating thread's loop: demodulate the blocks the decoder will
    /// need next and gather the fields it is predicted to read, until
    /// [`Self::stop`] is called.
    pub fn demodulate_ahead(&self) {
        let input = self.shared_input();
        while let Some(block) = self.claim() {
            let raw = input.block(self.block_start(block));
            if let Some(raw) = &raw {
                self.demodulate(block, raw);
            }
            let mut state = self.state.lock().unwrap();
            state.in_progress.remove(&block);
            // A block given up, as at the end of input, is left for the
            // decoder to deal with.
            if raw.is_some() && block >= state.needed_from {
                state.ready.insert(block);
            }
            self.changed.notify_all();
        }
    }

    /// Claim the next block to demodulate ahead of the decoder, gathering
    /// the predicted fields whose blocks are ready on the way and waiting
    /// while the block is as far ahead as allowed. `None` once
    /// [`Self::stop`] was called.
    fn claim(&self) -> Option<usize> {
        let mut state = self.state.lock().unwrap();
        loop {
            if state.stopped {
                return None;
            }
            if let Some(field) = state.gatherable() {
                state = self.gather(state, field);
                continue;
            }
            let block = state.next_unclaimed.max(state.needed_from);
            if block < state.needed_from + self.ahead {
                state.next_unclaimed = block + 1;
                state.in_progress.insert(block);
                return Some(block);
            }
            state = self.changed.wait(state).unwrap();
        }
    }

    /// The strip field `field` lies in, created if it is new.
    fn field_strip(&self, state: &mut State, field: FieldBlocks) -> Arc<Strip> {
        let index = field.begin / self.stride;
        Arc::clone(
            state
                .strips
                .entry(index)
                .or_insert_with(|| Arc::new(Strip::new(self, index * self.stride))),
        )
    }

    /// The strips `block` is written to that a field still needed can lie in,
    /// created if they are new: its own strip and, in the overlap, the one
    /// before.
    fn block_strips(&self, state: &mut State, block: usize) -> Vec<Arc<Strip>> {
        let first_needed = state.needed_from / self.stride;
        let own = block / self.stride;
        let indices = (block % self.stride < self.field_blocks && own > 0).then(|| own - 1);
        indices
            .into_iter()
            .chain([own])
            .filter(|&index| index >= first_needed)
            .map(|index| {
                Arc::clone(
                    state
                        .strips
                        .entry(index)
                        .or_insert_with(|| Arc::new(Strip::new(self, index * self.stride))),
                )
            })
            .collect()
    }

    fn gather<'a>(
        &'a self,
        mut state: MutexGuard<'a, State>,
        field: FieldBlocks,
    ) -> MutexGuard<'a, State> {
        state.fields.insert(field, Gather::InProgress);
        let video = self.field_strip(&mut state, field).view(field);
        drop(state);
        let pulses = find_sync_pulses(&self.spec, video.demod_05(), None);
        let mut state = self.state.lock().unwrap();
        // The decoder may have moved past the field meanwhile.
        if let Some(gather) = state.fields.get_mut(&field) {
            *gather = Gather::Ready(Box::new(GatheredField { video, pulses }));
        }
        self.changed.notify_all();
        state
    }

    /// Release every thread in [`Self::demodulate_ahead`].
    pub fn stop(&self) {
        self.state.lock().unwrap().stopped = true;
        self.changed.notify_all();
    }

    /// Demodulate `block`, which this thread has claimed, into its strips:
    /// into the first, and copied from there into the one it overlaps.
    fn demodulate(&self, block: usize, raw: &[f32]) {
        assert_eq!(raw.len(), BLOCKSIZE, "a block is decoded whole");
        let strips = self.block_strips(&mut self.state.lock().unwrap(), block);
        let Some((first, rest)) = strips.split_first() else {
            return;
        };
        // SAFETY: the block is claimed by this thread and not yet published.
        unsafe {
            decode_video_block(raw, &self.spec, first.output(block));
            for strip in rest {
                strip.copy_block(block, first);
            }
        }
    }

    /// The decoder needs no block before `block` any more.
    pub(super) fn advance(&self, block: usize) {
        let mut state = self.state.lock().unwrap();
        if block > state.needed_from {
            state.needed_from = block;
            state.ready = state.ready.split_off(&block);
            state.strips = state.strips.split_off(&(block / self.stride));
            state.fields.retain(|field, _| field.begin >= block);
            self.changed.notify_all();
        }
        drop(state);
        if let Some(input) = &self.input {
            input.release(self.block_start(block));
        }
    }

    /// Gather `fields` ahead of the decoder, which expects to read them.
    pub(super) fn predict(&self, fields: impl IntoIterator<Item = FieldBlocks>) {
        let mut state = self.state.lock().unwrap();
        let needed_from = state.needed_from;
        for field in fields
            .into_iter()
            .filter(|field| field.begin >= needed_from)
        {
            state.fields.entry(field).or_insert(Gather::Predicted);
        }
        self.changed.notify_all();
    }

    /// The field read from `field`, when it was predicted and gathered.
    pub(super) fn take_field(&self, field: FieldBlocks) -> Option<Box<GatheredField>> {
        let mut state = self.state.lock().unwrap();
        loop {
            match state.fields.remove(&field) {
                Some(Gather::Ready(gathered)) => return Some(gathered),
                Some(Gather::InProgress) => {
                    state.fields.insert(field, Gather::InProgress);
                    state = self.changed.wait(state).unwrap();
                }
                Some(Gather::Predicted) | None => return None,
            }
        }
    }

    /// The channels of `field`, demodulating here the blocks no thread has
    /// or is on, from the shared input; `None` when the input ends short of
    /// them.
    pub(super) fn take_shared(&self, field: FieldBlocks) -> Option<FieldVideo> {
        let input = self.shared_input();
        self.take(field, |block| input.block(self.block_start(block)))
    }

    /// The channels of `field`, demodulating here the blocks no thread has
    /// or is on, from their input samples `raw(block)`; `None` when the input
    /// ends short of them.
    pub(super) fn take<R: Deref<Target = [f32]>>(
        &self,
        field: FieldBlocks,
        mut raw: impl FnMut(usize) -> Option<R>,
    ) -> Option<FieldVideo> {
        let mut state = self.state.lock().unwrap();
        let strip = self.field_strip(&mut state, field);
        for block in field.begin..field.end {
            loop {
                if state.ready.contains(&block) {
                    break;
                }
                if state.in_progress.contains(&block) {
                    state = self.changed.wait(state).unwrap();
                    continue;
                }
                state.in_progress.insert(block);
                state.next_unclaimed = state.next_unclaimed.max(block + 1);
                drop(state);
                let raw = raw(block);
                if let Some(raw) = &raw {
                    self.demodulate(block, raw);
                }
                state = self.state.lock().unwrap();
                state.in_progress.remove(&block);
                self.changed.notify_all();
                raw.as_ref()?;
                state.ready.insert(block);
            }
        }
        Some(strip.view(field))
    }
}
