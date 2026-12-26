//! Native image + shape conditioned sparse texture flow.

use std::{io, path::Path};

use crate::{
    attention::{self, AttentionShape},
    gpu::Vulkan,
    q4::Matrix,
    sampler::FlowEulerGuidanceIntervalSampler,
    sparse::Coord,
    structure_flow::{Flow, normalize_shape},
};

// microsoft/TRELLIS.2-4B/texturing_pipeline.json: tex_slat_sampler and
// tex_slat_normalization (shared by the 512 and 1024 checkpoints).
// For strength 1 the official CFG mixin evaluates only the positive branch.
const SAMPLER: FlowEulerGuidanceIntervalSampler = FlowEulerGuidanceIntervalSampler {
    sigma_min: 1e-5,
    steps: 12,
    rescale_t: 3.0,
    guidance_strength: 1.0,
    guidance_rescale: 0.0,
    guidance_interval: (0.6, 0.9),
};
const MEAN: [f32; 32] = [
    3.501659, 2.212398, 2.226094, 0.251093, -0.026248, -0.687364, 0.439898, -0.928075, 0.029398,
    -0.339596, -0.869527, 1.038479, -0.972385, 0.126042, -1.129303, 0.455149, -1.209521, 2.069067,
    0.544735, 2.569128, -0.323407, 2.293, -1.925608, -1.217717, 1.213905, 0.971588, -0.023631,
    0.10675, 2.021786, 0.250524, -0.662387, -0.768862,
];
const STD: [f32; 32] = [
    2.665652, 2.743913, 2.765121, 2.595319, 3.037293, 2.291316, 2.144656, 2.911822, 2.969419,
    2.501689, 2.154811, 3.163343, 2.621215, 2.381943, 3.186697, 3.021588, 2.295916, 3.234985,
    3.233086, 2.26014, 2.874801, 2.810596, 3.29272, 2.674999, 2.680878, 2.372054, 2.451546,
    2.353556, 2.995195, 2.379849, 2.786195, 2.77519,
];

pub fn project(gpu: Option<&Vulkan>, m: &Matrix<'_>, x: &[f32]) -> io::Result<Vec<f32>> {
    match gpu {
        Some(gpu) => gpu.project(m, x).or_else(|_| m.project(x)),
        None => m.project(x),
    }
}

pub fn attend(
    gpu: Option<&Vulkan>,
    dims: AttentionShape,
    q: &[f32],
    k: &[f32],
    v: &[f32],
) -> io::Result<Vec<f32>> {
    match gpu {
        Some(gpu) => gpu
            .attention(dims, q, k, v)
            .or_else(|_| attention::reference(dims, q, k, v)),
        None => attention::reference(dims, q, k, v),
    }
}

/// Sample a decoder-ready 32-channel texture latent in the original coordinate
/// order. `shape` is the raw shape encoder output, `image_features` the DINO
/// tokens for the target resolution, and `weights` the texture flow GGUF file.
pub fn sample(
    weights: &Path,
    coords: &[Coord],
    mut shape: Vec<f32>,
    image_features: &[f32],
    seed: u32,
    gpu: Option<&Vulkan>,
) -> io::Result<Vec<f32>> {
    if coords.is_empty()
        || coords.len().checked_mul(32) != Some(shape.len())
        || image_features.is_empty()
        || !image_features.len().is_multiple_of(1024)
        || !shape.iter().chain(image_features).all(|v| v.is_finite())
    {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected one finite 32-channel shape row per voxel and 1024-channel image tokens",
        ));
    }
    normalize_shape(&mut shape)?;
    let mut flow = Flow::load_texture(weights)?;
    let mut texture = crate::seeded_noise(seed, shape.len());
    flow.sample_conditioned(
        &mut texture,
        coords,
        image_features,
        &shape,
        &SAMPLER,
        |m, x| project(gpu, m, x),
        |dims, q, k, v| attend(gpu, dims, q, k, v),
    )?;
    for row in texture.as_chunks_mut::<32>().0 {
        for ((v, std), mean) in row.iter_mut().zip(STD).zip(MEAN) {
            *v = *v * std + mean;
        }
    }
    if !texture.iter().all(|v| v.is_finite()) {
        return Err(io::Error::other("non-finite texture latent"));
    }
    Ok(texture)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_conditioning_is_rejected_before_loading() {
        for (shape, image) in [
            (vec![0.; 31], vec![0.; 1024]),
            (vec![0.; 32], vec![]),
            (vec![0.; 32], vec![f32::NAN; 1024]),
        ] {
            let err = sample(Path::new(""), &[[0; 3]], shape, &image, 0, None).unwrap_err();
            assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        }
    }

    #[test]
    #[ignore = "requires TRELLIS_TEX_FLOW pointing at the texture GGUF"]
    fn real_texture_flow_uses_image_and_shape() -> io::Result<()> {
        let weights = std::env::var("TRELLIS_TEX_FLOW").unwrap();
        let gpu = Vulkan::open(None, false).ok();
        let run = |shape, image| {
            sample(
                Path::new(&weights),
                &[[2, 1, 0], [2, 2, 0]],
                vec![shape; 64],
                &vec![image; 2048],
                42,
                gpu.as_ref(),
            )
        };
        let baseline = run(0., 0.)?;
        assert_eq!(baseline.len(), 64);
        assert_ne!(baseline, run(0., 0.5)?);
        assert_ne!(baseline, run(1., 0.)?);
        Ok(())
    }
}
