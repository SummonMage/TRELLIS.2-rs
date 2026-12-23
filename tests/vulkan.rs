use trellis2::{gpu::Vulkan, q4::Matrix};

#[test]
#[ignore = "requires hardware Vulkan; run explicitly on each GPU vendor"]
fn q4_batch_matches_reference() {
    let index = std::env::var("TRELLIS_ADAPTER")
        .ok()
        .map(|v| v.parse().unwrap());
    let gpu = Vulkan::open(index, false).unwrap();
    eprintln!("Testing {:?}", gpu.info());
    // Odd block count exercises the last half-word and an unaligned next row.
    let mut packed = [0u8; 18 * 15];
    for (i, block) in packed.as_chunks_mut::<18>().0.iter_mut().enumerate() {
        let scale = if i % 2 == 0 { -0.25 } else { 0.5 };
        block[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
        for (j, byte) in block[2..].iter_mut().enumerate() {
            *byte = (37 * i + 71 * j) as u8;
        }
    }
    let weight = Matrix::new(&packed, 96, 5).unwrap();
    let activations: Vec<_> = (0..192)
        .map(|i| ((i * 11 % 47) as f32 - 23.0) / 16.0)
        .collect();
    assert_eq!(
        gpu.project(&weight, &activations).unwrap(),
        weight.project(&activations).unwrap()
    );
}
