use trellis2::{gguf::Gguf, gpu::Vulkan, timestep};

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
