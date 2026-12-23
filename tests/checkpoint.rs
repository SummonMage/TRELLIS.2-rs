use trellis2::{gguf::Gguf, gpu::Vulkan, timestep};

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
