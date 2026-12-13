//! Exact order statistics by radix counting.

/// Order-preserving key of an f32 under `f32::total_cmp`.
#[inline(always)]
pub(crate) fn f32_total_order_key(value: f32) -> u32 {
    let bits = value.to_bits();
    // All ones for a negative value, which flips every bit; otherwise only
    // the sign bit is set.
    let sign = ((bits as i32) >> 31) as u32;
    bits ^ (sign | 0x8000_0000)
}

pub(crate) fn f32_from_total_order_key(key: u32) -> f32 {
    f32::from_bits(if key & 0x8000_0000 != 0 {
        key & 0x7FFF_FFFF
    } else {
        !key
    })
}

/// The keys at the given 0-based ranks of `values` sorted by `key`. Every
/// rank must be below `values.len()`.
///
/// Each rank is first bracketed by keys drawn from an evenly strided sample;
/// a single pass then counts the keys below each bracket and gathers those
/// inside it, and the rank is selected among the gathered keys. A rank the
/// sample misjudges falls outside its bracket and is found instead by a
/// count over 2^16 buckets spanning the keys' range, then a selection among
/// the keys of the buckets the ranks fall in.
pub(crate) fn select_ranks_by_key<T: Copy, const N: usize>(
    values: &[T],
    key: impl Fn(T) -> u32,
    ranks: [usize; N],
) -> [u32; N] {
    assert!(ranks.iter().all(|&rank| rank < values.len()));

    SCRATCH.with_borrow_mut(|scratch| {
        select_in_sampled_brackets(values, &key, ranks, scratch)
            .unwrap_or_else(|| select_with_scratch(values, key, ranks, scratch))
    })
}

/// Keys sampled to place the brackets.
const SAMPLES: usize = 4096;
/// Keys compared per vector of the bracket pass.
const LANES: usize = 16;
/// Vectors per block of the bracket pass: a block is tested for keys inside
/// a bracket as a whole, then its vectors one by one.
const STEPS: usize = 4;
const BLOCK: usize = LANES * STEPS;

/// The keys at `ranks`, or `None` when `values` is too short to sample, a
/// rank falls outside its bracket, or a bracket gathers so many keys (a run
/// of ties) that selecting among them would cost more than the count.
/// The gathered keys go to `scratch`.
fn select_in_sampled_brackets<T: Copy, const N: usize>(
    values: &[T],
    key: &impl Fn(T) -> u32,
    ranks: [usize; N],
    scratch: &mut Vec<u32>,
) -> Option<[u32; N]> {
    let n = values.len();
    if n < SAMPLES * LANES {
        return None;
    }
    let stride = n / SAMPLES;
    let mut sample: Vec<u32> = (0..SAMPLES)
        .map(|i| key(values[i * stride + stride / 2]))
        .collect();
    sample.sort_unstable();

    // Inclusive key brackets as their low end and width. A bracket spans a
    // few standard deviations of the sample rank a random sample would give
    // its target (the strided one does better), and is open where it
    // reaches past the end of the sample.
    let brackets = ranks.map(|rank| {
        let fraction = rank as f64 / n as f64;
        let deviation = (SAMPLES as f64 * fraction * (1.0 - fraction)).sqrt();
        let margin = (2.5 * deviation) as usize + 4;
        let expected = rank * SAMPLES / n;
        let lo = expected.checked_sub(margin).map_or(0, |index| sample[index]);
        let hi = sample.get(expected + margin).copied().unwrap_or(u32::MAX);
        (lo, hi - lo)
    });

    // Each bracket gathers into its own stretch of `scratch`, a block longer
    // than the limit so that a block's stores always fit: a vector stores
    // all its keys and advances past those inside the bracket.
    let limit = n / 8;
    let stretch = limit + BLOCK;
    if scratch.len() < N * stretch {
        scratch.resize(N * stretch, 0);
    }
    let mut outs: [&mut [u32]; N] = {
        let mut stretches = scratch.chunks_exact_mut(stretch);
        std::array::from_fn(|_| stretches.next().unwrap())
    };
    let mut gathered = [0usize; N];
    let mut below = [lanes::Counts::default(); N];
    let mut blocks = values.chunks_exact(BLOCK);
    for block in &mut blocks {
        let keys: [[u32; LANES]; STEPS] =
            std::array::from_fn(|step| std::array::from_fn(|lane| key(block[step * LANES + lane])));
        for (((&(lo, width), below), out), gathered) in
            brackets.iter().zip(&mut below).zip(&mut outs).zip(&mut gathered)
        {
            let inside = lanes::count_below(&keys, lo, width, below);
            if inside.contains(&true) {
                for (keys, _) in keys.iter().zip(inside).filter(|&(_, inside)| inside) {
                    let out = &mut out[*gathered..*gathered + LANES];
                    let mut len = 0;
                    for &key in keys {
                        out[len] = key;
                        len += usize::from(key.wrapping_sub(lo) <= width);
                    }
                    *gathered += len;
                }
                if *gathered > limit {
                    return None;
                }
            }
        }
    }
    let mut below = below.map(lanes::total);
    for &value in blocks.remainder() {
        let key = key(value);
        for (((&(lo, width), below), out), gathered) in
            brackets.iter().zip(&mut below).zip(&mut outs).zip(&mut gathered)
        {
            *below += usize::from(key < lo);
            out[*gathered] = key;
            *gathered += usize::from(key.wrapping_sub(lo) <= width);
        }
    }

    let mut keys = [0u32; N];
    for ((((&rank, &below), out), &gathered), key) in
        ranks.iter().zip(&below).zip(&mut outs).zip(&gathered).zip(&mut keys)
    {
        let rank_in_bracket = rank.checked_sub(below).filter(|&rank| rank < gathered)?;
        *key = *out[..gathered].select_nth_unstable(rank_in_bracket).1;
    }
    Some(keys)
}

/// The bracket pass's per-block arithmetic in portable SIMD.
#[cfg(nightly_portable_simd)]
mod lanes {
    use super::{LANES, STEPS};
    use std::simd::cmp::SimdPartialOrd;
    use std::simd::num::{SimdInt, SimdUint};
    use std::simd::Simd;

    /// Per-lane counts of keys below a bracket.
    pub(super) type Counts = Simd<u32, LANES>;

    /// Adds the keys below `lo` to `below` and tells which vectors hold a
    /// key in the inclusive bracket from `lo` to `lo + width`.
    #[inline(always)]
    pub(super) fn count_below(
        keys: &[[u32; LANES]; STEPS],
        lo: u32,
        width: u32,
        below: &mut Counts,
    ) -> [bool; STEPS] {
        let lo = Simd::splat(lo);
        let width = Simd::splat(width);
        keys.map(|keys| {
            let keys = Simd::from_array(keys);
            *below -= keys.simd_lt(lo).to_simd().cast::<u32>();
            (keys - lo).simd_le(width).any()
        })
    }

    pub(super) fn total(below: Counts) -> usize {
        below.cast::<u64>().reduce_sum() as usize
    }
}

/// The bracket pass's per-block arithmetic as arrays the compiler bundles
/// itself.
#[cfg(not(nightly_portable_simd))]
mod lanes {
    use super::{LANES, STEPS};

    /// Per-lane counts of keys below a bracket.
    pub(super) type Counts = [u32; LANES];

    /// Adds the keys below `lo` to `below` and tells which vectors hold a
    /// key in the inclusive bracket from `lo` to `lo + width`.
    #[inline(always)]
    pub(super) fn count_below(
        keys: &[[u32; LANES]; STEPS],
        lo: u32,
        width: u32,
        below: &mut Counts,
    ) -> [bool; STEPS] {
        let mut inside = [false; STEPS];
        for (inside, keys) in inside.iter_mut().zip(keys) {
            let mut any = 0u32;
            for (below, &key) in below.iter_mut().zip(keys) {
                *below += u32::from(key < lo);
                any |= u32::from(key.wrapping_sub(lo) <= width);
            }
            *inside = any != 0;
        }
        inside
    }

    pub(super) fn total(below: Counts) -> usize {
        below.iter().map(|&count| count as usize).sum()
    }
}

thread_local! {
    /// Histogram and gather space reused across calls: fresh buffers this
    /// size would be fresh pages from the system every time.
    static SCRATCH: std::cell::RefCell<Vec<u32>> = const { std::cell::RefCell::new(Vec::new()) };
}

fn select_with_scratch<T: Copy, const N: usize>(
    values: &[T],
    key: impl Fn(T) -> u32,
    ranks: [usize; N],
    copies: &mut Vec<u32>,
) -> [u32; N] {
    // Neighbouring samples of a smooth signal fall in the same bucket, so a
    // single histogram serializes on its own increments; interleaved copies
    // keep several independent counts in flight and are summed after.
    const RADIX_BITS: u32 = 16;
    const RADIX: usize = 1 << RADIX_BITS;
    const COPIES: usize = 4;
    // The buckets span the keys' own range rather than the whole key space,
    // which a signal's values occupy only a sliver of.
    let (min, max) = values.iter().fold((u32::MAX, 0), |(min, max), &value| {
        let key = key(value);
        (min.min(key), max.max(key))
    });
    let shift = (u32::BITS - (max - min).leading_zeros()).saturating_sub(RADIX_BITS);
    let bucket_of = |key: u32| ((key - min) >> shift) as usize;

    copies.clear();
    copies.resize(COPIES * RADIX, 0);
    let mut chunks = values.chunks_exact(COPIES);
    for chunk in &mut chunks {
        for (copy, &value) in chunk.iter().enumerate() {
            copies[copy * RADIX + bucket_of(key(value))] += 1;
        }
    }
    for &value in chunks.remainder() {
        copies[bucket_of(key(value))] += 1;
    }
    let counts = sum_copies(copies, RADIX);
    let located = ranks.map(|rank| bucket_holding(&counts, rank));

    let mut buckets: Vec<usize> = located.iter().map(|&(bucket, _)| bucket).collect();
    buckets.sort_unstable();
    buckets.dedup();
    // The located buckets hold a sliver of the keys: gather them and select
    // within them.
    let mut gathered: Vec<Vec<u32>> = vec![Vec::new(); buckets.len()];
    for &value in values {
        let key = key(value);
        let bucket = bucket_of(key);
        if let Some(slot) = buckets.iter().position(|&located| located == bucket) {
            gathered[slot].push(key);
        }
    }
    located.map(|(bucket, rank_in_bucket)| {
        let slot = buckets.iter().position(|&located| located == bucket).unwrap();
        *gathered[slot].select_nth_unstable(rank_in_bucket).1
    })
}

/// The element-wise sum of the `len`-sized histograms laid end to end in
/// `copies`.
fn sum_copies(copies: &[u32], len: usize) -> Vec<u32> {
    let mut sum = copies[..len].to_vec();
    for copy in copies[len..].chunks_exact(len) {
        for (total, &count) in sum.iter_mut().zip(copy) {
            *total += count;
        }
    }
    sum
}

/// The bucket of `counts` holding the item of the given rank, and the item's
/// rank within that bucket.
fn bucket_holding(counts: &[u32], rank: usize) -> (usize, usize) {
    let mut before = 0usize;
    for (bucket, &count) in counts.iter().enumerate() {
        let next = before + count as usize;
        if next > rank {
            return (bucket, rank - before);
        }
        before = next;
    }
    unreachable!("rank beyond the counted items")
}
