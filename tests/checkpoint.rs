use trellis2::{gguf::Gguf, gpu::Vulkan, timestep};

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
