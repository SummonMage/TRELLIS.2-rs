use trellis2::{gpu::Vulkan, q4::Matrix};

#[test]
#[ignore = "requires hardware Vulkan; run explicitly on each GPU vendor"]
fn streaming_attention_matches_reference() {
    use trellis2::attention::{AttentionShape, reference};

    let index = std::env::var("TRELLIS_ADAPTER")
        .ok()
        .map(|v| v.parse().unwrap());
    let gpu = Vulkan::open(index, false).unwrap();
    let shape = AttentionShape {
        heads: 2,
        query_tokens: 3,
        key_tokens: 157,
        channels: 96,
    };
    let values = |tokens, salt| {
        (0..shape.heads * tokens * shape.channels)
            .map(|i| ((31 * i + i / 11 + salt) % 503) as f32 / 71.0 - 3.5)
            .collect::<Vec<_>>()
    };
    let q = values(shape.query_tokens, 2);
    let k = values(shape.key_tokens, 47);
    let v = values(shape.key_tokens, 23);
    let expected = reference(shape, &q, &k, &v).unwrap();
    let actual = gpu.attention(shape, &q, &k, &v).unwrap();
    assert_eq!(actual.len(), expected.len());
    for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
        assert!((a - b).abs() < 5e-5, "attention output {i}: {a} vs {b}");
    }
}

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
    let activations: Vec<_> = (0..(96 * 257))
        .map(|i| ((i * 11 % 47) as f32 - 23.0) / 16.0)
        .collect();
    // Exercise both the small-batch kernel and the tiled kernel's tails.
    for input in [&activations[..192], &activations] {
        assert_eq!(
            gpu.project(&weight, input).unwrap(),
            weight.project(input).unwrap()
        );
    }
}
