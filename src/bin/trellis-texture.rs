use std::{path::PathBuf, process::ExitCode};

use clap::Parser;

/// Bake image-conditioned TRELLIS.2 PBR textures onto a GLB mesh.
#[derive(Parser)]
struct Args {
    #[arg(long, value_name = "DIR")]
    weights: PathBuf,
    #[arg(long, value_name = "FILE")]
    image: PathBuf,
    #[arg(long, value_name = "FILE.glb")]
    mesh: PathBuf,
    #[arg(long, value_name = "N")]
    seed: u32,
    #[arg(long, value_name = "FILE.glb")]
    output: PathBuf,
}

fn main() -> ExitCode {
    let args = Args::parse();
    match trellis2::texture::run(
        &args.weights,
        &args.image,
        &args.mesh,
        args.seed,
        &args.output,
    ) {
        Ok(()) => ExitCode::SUCCESS,
        Err(err) => {
            eprintln!("trellis-texture: {err}");
            ExitCode::FAILURE
        }
    }
}
