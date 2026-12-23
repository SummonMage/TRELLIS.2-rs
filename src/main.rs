use std::{env, error::Error, fs, io, path::Path, time::Instant};

use trellis2::{
    attention::AttentionShape,
    dino_encoder::DinoEncoder,
    gguf::{Gguf, Kind},
    gpu::{self, Vulkan},
    input, mesh,
    q4::Matrix,
    shape_decoder::ShapeDecoder,
    ss_decoder::SparseStructureDecoder,
    structure_flow::{Flow, Stage, denormalize_shape, structure_coords},
};

const USAGE: &str = "\
trellis2 adapters
trellis2 encode-dino <dinov3.gguf> <masked.png> <features.f32le> [--size 512|1024] [--adapter <index>]
trellis2 sample-structure <models-dir> <features.f32le> <coords.i32le> [--seed <u32>] [--steps <count>] [--adapter <index>]
trellis2 generate-512 <models-dir> <masked.png> <out.glb> [--seed <u32>] [--steps <count>] [--adapter <index>]
trellis2 verify-q4 <model.gguf> <tensor> [--adapter <index>] [--allow-software]";

fn usage() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, USAGE)
}

struct GenerationOptions {
    seed: u32,
    steps: usize,
    adapter: Option<usize>,
}

impl GenerationOptions {
    fn parse(mut args: impl Iterator<Item = std::ffi::OsString>) -> Result<Self, Box<dyn Error>> {
        let mut seed = None;
        let mut steps = None;
        let mut adapter = None;
        while let Some(flag) = args.next() {
            let value = args.next().ok_or_else(usage)?;
            let value = value.to_str().ok_or_else(usage)?;
            match flag.to_str() {
                Some("--seed") if seed.is_none() => seed = Some(value.parse()?),
                Some("--steps") if steps.is_none() => steps = Some(value.parse()?),
                Some("--adapter") if adapter.is_none() => adapter = Some(value.parse()?),
                _ => return Err(usage().into()),
            }
        }
        let steps = steps.unwrap_or(12);
        if steps == 0 {
            return Err(io::Error::other("--steps must be positive").into());
        }
        Ok(Self {
            seed: seed.unwrap_or(42),
            steps,
            adapter,
        })
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args_os().skip(1);
    match args.next().as_deref().and_then(|s| s.to_str()) {
        Some("adapters") if args.next().is_none() => {
            for (index, info) in gpu::enumerate().iter().enumerate() {
                println!(
                    "{index}: {} ({:#06x}, {:?}; {} {})",
                    info.name, info.vendor, info.device_type, info.driver, info.driver_info
                );
            }
        }
        Some("encode-dino") => {
            let checkpoint = args.next().ok_or_else(usage)?;
            let image = args.next().ok_or_else(usage)?;
            let output = args.next().ok_or_else(usage)?;
            let mut index = None;
            let mut size = None;
            while let Some(flag) = args.next() {
                let value = args.next().ok_or_else(usage)?;
                let value = value.to_str().ok_or_else(usage)?;
                match flag.to_str() {
                    Some("--adapter") if index.is_none() => index = Some(value.parse()?),
                    Some("--size") if size.is_none() => {
                        size = Some(match value {
                            "512" => 512,
                            "1024" => 1024,
                            _ => return Err(usage().into()),
                        });
                    }
                    _ => return Err(usage().into()),
                }
            }
            let gpu = Vulkan::open(index, false)?;
            let start = Instant::now();
            let image = input::load_masked(image, size.unwrap_or(512)).map_err(io::Error::other)?;
            let mut encoder = DinoEncoder::load(checkpoint)?;
            let embedding = encoder.forward(
                &image,
                |m, x| gpu.project(m, x),
                |q, k, v, heads, tokens, channels| {
                    gpu.attention(
                        AttentionShape {
                            heads,
                            query_tokens: tokens,
                            key_tokens: tokens,
                            channels,
                        },
                        q,
                        k,
                        v,
                    )
                },
            )?;
            let data = embedding.flatten_all()?.to_vec1::<f32>()?;
            if !data.iter().all(|x| x.is_finite()) {
                return Err(io::Error::other("non-finite DINOv3 output").into());
            }
            let mut file = io::BufWriter::new(fs::File::create_new(output)?);
            use io::Write;
            for value in data {
                file.write_all(&value.to_le_bytes())?;
            }
            file.flush()?;
            println!(
                "DINOv3 {:?} on {} in {:.2?}",
                embedding.dims(),
                gpu.info().name,
                start.elapsed()
            );
        }
        Some("sample-structure") => {
            use std::{io::Write, path::PathBuf};

            let models = PathBuf::from(args.next().ok_or_else(usage)?);
            let features = args.next().ok_or_else(usage)?;
            let output = args.next().ok_or_else(usage)?;
            let options = GenerationOptions::parse(args)?;
            let features = fs::read(features)?;
            if features.is_empty() || !features.len().is_multiple_of(4 * 1024) {
                return Err(
                    io::Error::other("expected little-endian F32 features of width 1024").into(),
                );
            }
            let features: Vec<_> = features
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect();
            if !features.iter().all(|x| x.is_finite()) {
                return Err(io::Error::other("non-finite image features").into());
            }
            let gpu = Vulkan::open(options.adapter, false)?;
            let start = Instant::now();
            let active = sample_structure(&models, &features, &options, &gpu)?;
            let mut file = io::BufWriter::new(fs::File::create_new(output)?);
            for coord in &active {
                for value in coord {
                    file.write_all(&value.to_le_bytes())?;
                }
            }
            file.flush()?;
            println!(
                "Sparse structure: {} active voxels on {} in {:.2?}",
                active.len(),
                gpu.info().name,
                start.elapsed()
            );
        }
        Some("generate-512") => {
            let models = args.next().ok_or_else(usage)?;
            let models = Path::new(&models);
            let image = args.next().ok_or_else(usage)?;
            let output = args.next().ok_or_else(usage)?;
            let output = Path::new(&output);
            let options = GenerationOptions::parse(args)?;
            let gpu = Vulkan::open(options.adapter, false)?;
            let start = Instant::now();
            let image = input::load_masked(image, 512).map_err(io::Error::other)?;
            let embedding = DinoEncoder::load(models.join("dinov3.gguf"))?.forward(
                &image,
                |m, x| gpu.project(m, x),
                |q, k, v, heads, tokens, channels| {
                    gpu.attention(
                        AttentionShape {
                            heads,
                            query_tokens: tokens,
                            key_tokens: tokens,
                            channels,
                        },
                        q,
                        k,
                        v,
                    )
                },
            )?;
            let features = embedding.flatten_all()?.to_vec1::<f32>()?;
            if !features.iter().all(|x| x.is_finite()) {
                return Err(io::Error::other("non-finite DINOv3 output").into());
            }
            eprintln!(
                "DINOv3 encoded on {} in {:.2?}",
                gpu.info().name,
                start.elapsed()
            );
            let coords = sample_structure(models, &features, &options, &gpu)?;
            eprintln!(
                "Sparse structure: {} active voxels at {:.2?}",
                coords.len(),
                start.elapsed()
            );
            if coords.is_empty() {
                return Err(io::Error::other("sparse structure is empty").into());
            }
            let mut latent =
                trellis2::seeded_shape_noise(options.seed, coords.len() * Stage::Shape.channels());
            Flow::load(models.join("shape_flow_512.gguf"), Stage::Shape)?.sample(
                &mut latent,
                &coords,
                &features,
                &Stage::Shape.sampler(options.steps),
                |m, x| gpu.project(m, x),
                |shape, q, k, v| gpu.attention(shape, q, k, v),
            )?;
            eprintln!("Shape latent sampled at {:.2?}", start.elapsed());
            denormalize_shape(&mut latent)?;
            let decoded = ShapeDecoder::load(models.join("shape_dec.gguf"))?.decode(
                &latent,
                &coords,
                |m, x| gpu.project(m, x),
            )?;
            let mesh = mesh::dual_grid_to_mesh(&decoded.coords, &decoded.feats7, 512)?;
            mesh::write_glb(output, &mesh)?;
            println!(
                "Wrote {} vertices and {} triangles to {} in {:.2?}",
                mesh.vertices.len(),
                mesh.triangles.len(),
                output.display(),
                start.elapsed(),
            );
        }
        Some("verify-q4") => {
            let path = args.next().ok_or_else(usage)?;
            let name = args
                .next()
                .and_then(|s| s.into_string().ok())
                .ok_or_else(usage)?;
            let mut index = None;
            let mut software = false;
            while let Some(flag) = args.next() {
                match flag.to_str() {
                    Some("--adapter") if index.is_none() => {
                        let value = args.next().ok_or_else(usage)?;
                        index = Some(value.to_str().ok_or_else(usage)?.parse()?);
                    }
                    Some("--allow-software") if !software => software = true,
                    _ => return Err(usage().into()),
                }
            }
            let mut model = Gguf::open(path)?;
            let tensor = model.tensors().get(&name).ok_or_else(|| {
                io::Error::new(io::ErrorKind::NotFound, format!("no tensor {name:?}"))
            })?;
            let (inputs, outputs) = match tensor.dims.as_slice() {
                &[inputs, outputs] if tensor.kind == Kind::Q4_0 => {
                    (usize::try_from(inputs)?, usize::try_from(outputs)?)
                }
                _ => return Err(io::Error::other("expected a rank-two Q4_0 tensor").into()),
            };
            let bytes = model.read_tensor(&name)?;
            let matrix = Matrix::new(&bytes, inputs, outputs)?;
            let gpu = Vulkan::open(index, software)?;
            println!(
                "{:?} {}: {name} [{outputs}, {inputs}]",
                gpu.info().backend,
                gpu.info().name
            );
            let x: Vec<f32> = (0..inputs.checked_mul(3).ok_or_else(usage)?)
                .map(|i| {
                    ((i.wrapping_mul(47).wrapping_add(i / inputs * 11) % 127) as f32 - 63.0) / 64.0
                })
                .collect();
            let start = Instant::now();
            let actual = gpu.project(&matrix, &x)?;
            let elapsed = start.elapsed();
            let expected = matrix.project(&x)?;
            let mut max_error = 0.0f32;
            for (i, (&reference, &value)) in expected.iter().zip(&actual).enumerate() {
                let error = (reference - value).abs();
                if !error.is_finite() || error > 1e-4 + 1e-5 * reference.abs() {
                    return Err(io::Error::other(format!(
                        "output {i}: CPU {reference}, GPU {value}, absolute error {error}"
                    ))
                    .into());
                }
                max_error = max_error.max(error);
            }
            println!(
                "Verified {} outputs; max absolute error {max_error:e}; packed weights {} bytes; GPU upload/dispatch/readback {elapsed:.2?}",
                actual.len(),
                bytes.len()
            );
        }
        _ => return Err(usage().into()),
    }
    Ok(())
}

fn sample_structure(
    models: &Path,
    features: &[f32],
    options: &GenerationOptions,
    gpu: &Vulkan,
) -> io::Result<Vec<[i32; 3]>> {
    let coords = structure_coords();
    let mut latent =
        trellis2::seeded_noise(options.seed, coords.len() * Stage::Structure.channels());
    Flow::load(models.join("ss_flow.gguf"), Stage::Structure)?.sample(
        &mut latent,
        &coords,
        features,
        &Stage::Structure.sampler(options.steps),
        |m, x| gpu.project(m, x),
        |shape, q, k, v| gpu.attention(shape, q, k, v),
    )?;
    SparseStructureDecoder::load(models.join("ss_dec.gguf"))?.decode(&latent)
}
