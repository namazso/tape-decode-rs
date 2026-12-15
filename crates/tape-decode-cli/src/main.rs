mod cli;
mod decode;
mod fields_match;
mod flac;
mod metadata;
mod os;
mod pipeline;
mod profiles;
mod readahead;
mod reader;
mod tape;
mod writer;

// The decode allocates and frees field- and block-sized buffers at a high
// rate from every worker; the system allocators return those to the OS
// and fault them back in.
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn main() {
    os::default_sigpipe();
    if let Err(error) = cli::run_cli() {
        eprintln!("error: {error:#}");
        std::process::exit(1);
    }
}
