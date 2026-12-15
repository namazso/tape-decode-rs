use std::sync::Arc;

use anyhow::Result;
use tape_decode::{Decoder, DecoderMetadata, DecoderSpec, WriteableField, BLOCKSIZE};

use crate::reader::DecodeReader;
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

/// Decode the whole input serially. The input is streamed once from the
/// stream start and the decoder skips past everything before `start_offset`
/// itself (so this works on non-seekable inputs such as pipes);
/// `start_offset` is taken directly rather than inferred from the reader's
/// position.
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
