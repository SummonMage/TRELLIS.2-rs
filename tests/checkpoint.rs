use trellis2::{gguf::Gguf, gpu::Vulkan, timestep};

#[test]
#[ignore = "requires TRELLIS_SHAPE_DEC pointing to shape_dec.gguf"]
fn shape_decoder_from_checkpoint() {
    use trellis2::shape_decoder::ShapeDecoder;

    let checkpoint = std::env::var_os("TRELLIS_SHAPE_DEC").expect("set TRELLIS_SHAPE_DEC");
    let coords = [[7, 8, 9], [8, 8, 9], [7, 9, 9], [7, 8, 10]];
    let latent: Vec<_> = (0..coords.len() * 32)
        .map(|i| ((i * 37 % 131) as f32 - 65.0) / 64.0)
        .collect();
    let result = ShapeDecoder::load(checkpoint)
        .unwrap()
        .decode(&latent, &coords, project_ggml_cpu)
        .unwrap();
    assert!(!result.coords.is_empty());
    assert_eq!(result.feats7.len(), result.coords.len() * 7);
    assert!(result.feats7.iter().all(|x| x.is_finite()));
    if let Some(path) = std::env::var_os("TRELLIS_SHAPE_GOLDEN") {
        let reference = std::fs::read(path).unwrap();
        let words = reference.as_chunks::<4>().0;
        let count = u32::from_le_bytes(words[0]) as usize;
        let reference_coords: Vec<_> = words[1..1 + count * 3]
            .as_chunks::<3>()
            .0
            .iter()
            .map(|&xyz| xyz.map(i32::from_le_bytes))
            .collect();
        let golden = &words[1 + count * 3..1 + count * 10];
        let actual: std::collections::HashMap<_, _> = result
            .coords
            .iter()
            .zip(result.feats7.as_chunks::<7>().0)
            .collect();
        let mut matched = 0;
        let mut error = 0.0f32;
        for (coord, row) in reference_coords.iter().zip(golden.as_chunks::<7>().0) {
            if let Some(values) = actual.get(coord) {
                matched += 1;
                error += row
                    .iter()
                    .zip(*values)
                    .map(|(&a, b)| (f32::from_le_bytes(a) - b).abs())
                    .sum::<f32>();
            }
        }
        let union = count + actual.len() - matched;
        let mae = error / (matched * 7) as f32;
        eprintln!("shape decoder: {matched}/{union} shared coordinates, mean logit error {mae}");
        // Different GEMM reductions can change Q8 rounding and thresholded masks.
        assert!(matched * 100 >= union * 85);
        assert!(mae < 0.5);
    }
}

// The upstream CPU backend quantizes Q4_0's activation operand to Q8_0.
// This oracle keeps that rounding separate from the production Vulkan path.
fn project_ggml_cpu(m: &trellis2::q4::Matrix<'_>, input: &[f32]) -> std::io::Result<Vec<f32>> {
    let mut output = Vec::with_capacity(m.batch_size(input)? * m.outputs());
    for row in input.chunks_exact(m.inputs()) {
        let q8: Vec<_> = row
            .as_chunks::<32>()
            .0
            .iter()
            .map(|block| {
                let max = block.iter().fold(0.0f32, |a, x| a.max(x.abs()));
                let inverse = if max == 0. { 0. } else { 127. / max };
                let q = block.map(|x| (x * inverse).round_ties_even() as i32);
                (q, half::f16::from_f32(max / 127.).to_f32())
            })
            .collect();
        for weights in m.bytes().chunks_exact(m.inputs() / 32 * 18) {
            let out = weights
                .as_chunks::<18>()
                .0
                .iter()
                .zip(&q8)
                .map(|(w, (q, scale))| {
                    let d = half::f16::from_le_bytes([w[0], w[1]]).to_f32();
                    let sum: i32 = w[2..]
                        .iter()
                        .enumerate()
                        .map(|(i, &w)| {
                            (i32::from(w & 15) - 8) * q[i] + (i32::from(w >> 4) - 8) * q[i + 16]
                        })
                        .sum();
                    sum as f32 * (d * scale)
                })
                .sum();
            output.push(out);
        }
    }
    Ok(output)
}

#[test]
#[ignore = "requires hardware Vulkan and TRELLIS_DINO pointing to dinov3.gguf"]
fn dino_first_block_matches_cpu() {
    use candle_core::{Device, Tensor};
    use trellis2::{
        attention::{AttentionShape, reference},
        dino_encoder::DinoEncoder,
    };

    let path = std::env::var_os("TRELLIS_DINO").expect("set TRELLIS_DINO");
    let index = std::env::var("TRELLIS_ADAPTER")
        .ok()
        .map(|v| v.parse().unwrap());
    let gpu = Vulkan::open(index, false).unwrap();
    let mut model = DinoEncoder::load(path).unwrap();
    let pixels: Vec<f32> = (0..3 * 32 * 32)
        .map(|i| ((i * 17 % 127) as f32 - 63.0) / 32.0)
        .collect();
    let input = Tensor::from_vec(pixels, (1, 3, 32, 32), &Device::Cpu).unwrap();
    let shape = |heads, tokens, channels| AttentionShape {
        heads,
        query_tokens: tokens,
        key_tokens: tokens,
        channels,
    };
    let cpu = model
        .forward_prefix(
            &input,
            1,
            |m, x| m.project(x),
            |q, k, v, heads, tokens, channels| reference(shape(heads, tokens, channels), q, k, v),
        )
        .unwrap();
    let vk = model
        .forward_prefix(
            &input,
            1,
            |m, x| gpu.project(m, x),
            |q, k, v, heads, tokens, channels| {
                gpu.attention(shape(heads, tokens, channels), q, k, v)
            },
        )
        .unwrap();
    assert_eq!(vk.dims(), &[1, 9, 1024]);
    let to_vec = |t: Tensor| t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
    let mut max = 0f32;
    for (i, (a, b)) in to_vec(cpu).into_iter().zip(to_vec(vk)).enumerate() {
        let error = (a - b).abs();
        assert!(
            error < 2e-4,
            "DINOv3 block output {i}: CPU {a} != Vulkan {b}"
        );
        max = max.max(error);
    }
    eprintln!("DINOv3 block 0: max absolute error {max:e}");
}

#[test]
#[ignore = "requires TRELLIS_DINO pointing to dinov3.gguf"]
fn dino_patch_embeddings_from_checkpoint() {
    use candle_core::{DType, Device, Tensor};
    use trellis2::dino::DinoPatchEmbed;

    let path = std::env::var_os("TRELLIS_DINO").expect("set TRELLIS_DINO");
    let device = Device::Cpu;
    let model = DinoPatchEmbed::load(path, &device).unwrap();
    let input = Tensor::zeros((1, 3, 512, 512), DType::F32, &device).unwrap();
    let output = model.forward(&input).unwrap();
    assert_eq!(output.dims(), &[1, 1029, 1024]);
    let tokens = output.to_vec3::<f32>().unwrap();
    let tokens = &tokens[0];
    assert!(tokens.iter().flatten().all(|x| x.is_finite()));
    assert!(tokens[4] != tokens[5]);
    assert!(tokens[5..].iter().all(|patch| *patch == tokens[5]));
    eprintln!("DINOv3 checkpoint stem returned {:?}", output.dims());
}

#[test]
#[ignore = "requires hardware Vulkan and TRELLIS_SS_FLOW pointing to a Q4_0 checkpoint"]
fn timestep_conditioning_matches_cpu() {
    let path = std::env::var_os("TRELLIS_SS_FLOW").expect("set TRELLIS_SS_FLOW");
    let index = std::env::var("TRELLIS_ADAPTER")
        .ok()
        .map(|v| v.parse().unwrap());
    let mut model = Gguf::open(path).unwrap();
    let gpu = Vulkan::open(index, false).unwrap();
    for time in [1000.0, 400.0, 0.0] {
        let cpu = timestep::condition(&mut model, time, |m, x| m.project(x)).unwrap();
        let vk = timestep::condition(&mut model, time, |m, x| gpu.project(m, x)).unwrap();
        assert_eq!(vk.embedding.len(), 1536);
        assert_eq!(vk.modulation.len(), 9216);
        for (kind, expected, actual) in [
            ("embedding", cpu.embedding, vk.embedding),
            ("modulation", cpu.modulation, vk.modulation),
        ] {
            let mut max = 0f32;
            for (i, (expected, actual)) in expected.into_iter().zip(actual).enumerate() {
                let error = (expected - actual).abs();
                assert!(
                    error <= 5e-4 + 1e-5 * expected.abs(),
                    "{kind}[{i}] at {time}: CPU {expected} != Vulkan {actual}"
                );
                max = max.max(error);
            }
            eprintln!(
                "{}: t={time}, {kind}: max absolute error {max:e}",
                gpu.info().name
            );
        }
    }
}
