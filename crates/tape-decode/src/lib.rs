#![cfg_attr(nightly_portable_simd, feature(portable_simd))]

mod decode;
mod optimized;
mod request;
mod spec;

pub use decode::{
    expected_track_phase, BlockInput, CarrierStep, ChromaCarrier, ConversionLoState, Decoder,
    DecoderMetadata, DemodBlocks, DropOuts, FieldInfoEntry, FieldJob, FieldOrder, FieldRender,
    FieldSequencer, LocatedField, LumaOutput, MeasuredField, PendingChroma, RawBlock,
    UnwrittenField, VitsMetrics, WriteableField, BLOCKSIZE,
};
pub use request::{
    BoostBpf, BoostRampFilter, ColorSystem, DecodeOptions, DecodeProfile, DecodeRequest,
    DecoderParams, DeemphasisParams, FieldOrderAction, FmAudioChannels, Ire0Adjust, LineSystem,
    LogisticParams, NonlinearParams, NotchFilter, RfPeaking, ShelfKind, SysParams, VideoBpf,
    VideoEqBand, VideoEqParams, VideoLumaFilter, WowInterpolation,
};
pub use spec::DecoderSpec;
