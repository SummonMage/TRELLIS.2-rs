use std::{env, error::Error, fs, io, time::Instant};

use trellis2::{
    attention::AttentionShape,
    dino_encoder::DinoEncoder,
    gguf::{Gguf, Kind},
    gpu::{self, Vulkan},
    input,
    q4::Matrix,
};

const USAGE: &str = "\
trellis2 adapters
trellis2 encode-dino <dinov3.gguf> <masked.png> <features.f32le> [--size 512|1024] [--adapter <index>]
trellis2 verify-q4 <model.gguf> <tensor> [--adapter <index>] [--allow-software]";

fn usage() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, USAGE)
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
