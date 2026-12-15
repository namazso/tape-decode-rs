//! Sequential input read in big blocks by a thread of its own, ahead of its
//! reader, so the disk sees few large reads and reading overlaps decoding.

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::sync::mpsc::{sync_channel, Receiver, SyncSender};
use std::sync::Mutex;
use std::thread::{self, JoinHandle};

use symphonia_core::io::MediaSource;

/// Bytes the reading thread reads at a time: on a hard disk, a synchronous
/// 8 MB read leaves it idle between requests, while 1 MB reads keep it as
/// busy as the cache manager's read-ahead does.
const BLOCK_BYTES: usize = 1 << 20;
/// Blocks read ahead of the one being consumed.
const BLOCKS_AHEAD: usize = 16;
/// Bytes a file is read directly after it is opened or seeked before the
/// reading thread takes over: a seek's probes read little at each place.
const DIRECT_RUN: u64 = 1 << 20;

/// A file or pipe read sequentially, ahead of the reader; see the module
/// docs. A seek outside the block in hand stops the reading thread, which
/// starts again once the reader streams on from the new position.
pub struct ReadAhead {
    /// The file while it is read directly, after it is opened or seeked.
    file: Option<File>,
    /// The reading thread, which holds the file while it runs.
    ahead: Option<Ahead>,
    /// The block being consumed and how far.
    block: Vec<u8>,
    block_pos: usize,
    /// Absolute position of the next byte read returns.
    position: u64,
    /// Bytes read directly since the file was opened or seeked.
    run: u64,
    seekable: bool,
    len: Option<u64>,
    /// The read error that ended the reading thread, reported by every read
    /// until a seek: symphonia takes a read that fails once and then ends
    /// for the end of the stream.
    failure: Option<(io::ErrorKind, String)>,
}

struct Ahead {
    /// The blocks read, in order, until one that is empty (the end of input)
    /// or an error. Behind a mutex only to make the reader `Sync`.
    blocks: Mutex<Receiver<io::Result<Vec<u8>>>>,
    /// Consumed blocks handed back for reuse.
    spare: SyncSender<Vec<u8>>,
    thread: JoinHandle<File>,
}

impl ReadAhead {
    pub fn new(file: File) -> Self {
        let len = crate::os::is_regular_file(&file)
            .then(|| file.metadata().ok())
            .flatten()
            .map(|metadata| metadata.len());
        let mut input = Self {
            file: Some(file),
            ahead: None,
            block: Vec::new(),
            block_pos: 0,
            position: 0,
            run: 0,
            seekable: len.is_some(),
            len,
            failure: None,
        };
        // A pipe is only ever streamed.
        if !input.seekable {
            input.start_ahead();
        }
        input
    }

    /// Absolute position of the next byte read returns.
    pub fn position(&self) -> u64 {
        self.position
    }

    pub fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn start_ahead(&mut self) {
        let file = self.file.take().expect("the file is read directly");
        let (blocks_tx, blocks) = sync_channel(BLOCKS_AHEAD);
        let (spare, spare_rx) = sync_channel(BLOCKS_AHEAD + 1);
        let thread = thread::spawn(move || read_blocks(file, &blocks_tx, &spare_rx));
        self.ahead = Some(Ahead {
            blocks: Mutex::new(blocks),
            spare,
            thread,
        });
    }

    /// Stop the reading thread, if it runs, and read the file directly.
    fn stop_ahead(&mut self) -> io::Result<&mut File> {
        if let Some(Ahead { blocks, thread, .. }) = self.ahead.take() {
            // The thread stops at its next block once nothing receives it.
            drop(blocks);
            let file = thread
                .join()
                .map_err(|_| io::Error::other("the input reading thread panicked"))?;
            self.file = Some(file);
        }
        Ok(self.file.as_mut().expect("the file is read directly"))
    }

    /// Make the next block the one in hand; false at the end of input.
    fn next_block(&mut self, ahead: &Ahead) -> io::Result<bool> {
        let received = ahead.blocks.lock().unwrap().recv();
        match received {
            Ok(Ok(block)) if !block.is_empty() => {
                let spent = std::mem::replace(&mut self.block, block);
                // A thread with enough spare blocks lets this one go.
                let _ = ahead.spare.try_send(spent);
                self.block_pos = 0;
                Ok(true)
            }
            Ok(Err(error)) => {
                self.failure = Some((error.kind(), error.to_string()));
                Err(error)
            }
            // An empty block, or a thread that ended after one or an error.
            Ok(Ok(_)) | Err(_) => Ok(false),
        }
    }
}

/// The reading thread: read `file` block by block into `blocks` until the
/// end of input, an error, or nothing receives them any more, and hand the
/// file back.
fn read_blocks(
    mut file: File,
    blocks: &SyncSender<io::Result<Vec<u8>>>,
    spare: &Receiver<Vec<u8>>,
) -> File {
    loop {
        let mut block = spare.try_recv().unwrap_or_default();
        block.resize(BLOCK_BYTES, 0);
        let read = crate::reader::read_full(&mut file, &mut block).map(|read| {
            block.truncate(read);
            block
        });
        let last = read.as_ref().map_or(true, Vec::is_empty);
        if blocks.send(read).is_err() || last {
            return file;
        }
    }
}

impl Read for ReadAhead {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        if let Some((kind, message)) = &self.failure {
            return Err(io::Error::new(*kind, message.clone()));
        }
        if self.block_pos == self.block.len() {
            if let Some(file) = &mut self.file {
                if self.run < DIRECT_RUN {
                    let read = file.read(buf)?;
                    self.run += read as u64;
                    self.position += read as u64;
                    return Ok(read);
                }
                self.start_ahead();
            }
            let ahead = self.ahead.take().expect("the reading thread runs");
            let next = self.next_block(&ahead);
            self.ahead = Some(ahead);
            if !next? {
                return Ok(0);
            }
        }
        let read = buf.len().min(self.block.len() - self.block_pos);
        buf[..read].copy_from_slice(&self.block[self.block_pos..self.block_pos + read]);
        self.block_pos += read;
        self.position += read as u64;
        Ok(read)
    }
}

impl Seek for ReadAhead {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        let target = match pos {
            SeekFrom::Start(target) => Some(target),
            SeekFrom::Current(delta) => self.position.checked_add_signed(delta),
            SeekFrom::End(delta) => self.len.and_then(|len| len.checked_add_signed(delta)),
        }
        .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid seek"))?;
        // Within the block in hand (or no move at all): no I/O.
        let block_start = self.position - self.block_pos as u64;
        if (block_start..=block_start + self.block.len() as u64).contains(&target) {
            self.block_pos = (target - block_start) as usize;
            self.position = target;
            return Ok(target);
        }
        if !self.seekable {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "cannot seek a pipe",
            ));
        }
        self.stop_ahead()?.seek(SeekFrom::Start(target))?;
        self.failure = None;
        self.block.clear();
        self.block_pos = 0;
        self.position = target;
        self.run = 0;
        Ok(target)
    }
}

impl MediaSource for ReadAhead {
    fn is_seekable(&self) -> bool {
        self.seekable
    }

    fn byte_len(&self) -> Option<u64> {
        self.len
    }
}
