use mage_inference::noise;
pub use mage_inference::{attention, gguf, gpu, input, q4};

pub mod dino;
pub mod dino_encoder;
pub mod generation;
mod generation_mesh;
pub mod mesh;
pub mod sampler;
pub mod shape_decoder;
pub mod sparse;
pub mod ss_block;
pub mod ss_decoder;
pub mod structure_flow;
pub mod texture_asset;
mod texture_decoder;
mod texture_encoder;
pub mod texture_flow;
pub mod texture_grid;
pub mod timestep;
mod trellis_gpu_attention;
mod trellis_gpu_weights;
mod trellis_shape_decoder;
mod trellis_structure_decoder;

/// Image-conditioned texturing of an existing mesh on its original surface.
pub mod texture {
    use std::{array, collections::HashMap, error::Error, path::Path};

    use super::{
        attention::AttentionShape, dino_encoder::DinoEncoder, gpu::Vulkan, input, sparse::Coord,
        texture_asset, texture_decoder, texture_encoder, texture_flow, texture_grid,
        trellis_gpu_weights, trellis_shape_decoder::ConvDevice,
    };

    pub const CHECKPOINTS: [&str; 4] = [
        "dinov3.gguf",
        "shape_enc_next_dc_f16c32_fp16.safetensors",
        "tex_flow_512.gguf",
        "tex_dec.gguf",
    ];

    fn reference(image: image::DynamicImage) -> std::io::Result<image::RgbImage> {
        if image.as_rgba8().is_some_and(|rgba| rgba.pixels().any(|p| p[3] < 250)) {
            input::crop_masked(&image.into_rgba8())
        } else {
            Ok(image.into_rgb8())
        }
    }

    // Sparse trilinear sampling uses voxel centers, not corners. Missing
    // neighbors must not darken the surface or dilute the material channels.
    fn sample(
        field: &HashMap<Coord, [f32; 6]>,
        position: [f32; 3],
    ) -> [f32; 6] {
        let base = position.map(|v| (v - 0.5).floor() as i32);
        let mut sum = [0.; 6];
        let mut total = 0.;
        for slot in 0..8 {
            let coord = array::from_fn(|i| base[i] + ((slot >> i) & 1));
            if let Some(value) = field.get(&coord) {
                let weight: f32 = (0..3)
                    .map(|i| 1. - (position[i] - coord[i] as f32 - 0.5).abs())
                    .product();
                total += weight;
                for (out, v) in sum.iter_mut().zip(value) {
                    *out += weight * v;
                }
            }
        }
        sum.map(|v| v / total.max(1e-12))
    }

    /// Run the 512 texture pipeline, preserving the source geometry and usable UVs.
    pub fn run(
        weights: &Path,
        image: &Path,
        mesh: &Path,
        seed: u32,
        output: &Path,
    ) -> Result<(), Box<dyn Error>> {
        for name in CHECKPOINTS {
            let path = weights.join(name);
            if !path.is_file() {
                return Err(format!("missing texture checkpoint: {}", path.display()).into());
            }
        }
        let rgb = reference(image::open(image)?)?;
        let mesh = texture_asset::read_glb(mesh)?;
        let grid = texture_grid::voxelize(&mesh.vertices, &mesh.triangles)?;
        let vulkan = Vulkan::open(None, false).ok();
        let gpu = vulkan.as_ref();
        let projector = trellis_gpu_weights::open(gpu);
        let device = ConvDevice {
            gpu: projector.as_ref(),
            budget: gpu.map_or(0, |gpu| (gpu.local_heap_bytes() / 2) as usize),
            cancel: &|| Ok(()),
        };
        let features = DinoEncoder::load(weights.join(CHECKPOINTS[0]))?
            .forward(
                &input::normalize(&rgb, 512).map_err(std::io::Error::other)?,
                |m, x| texture_flow::project(gpu, m, x),
                |q, k, v, heads, tokens, channels| {
                    let dims = AttentionShape {
                        heads,
                        query_tokens: tokens,
                        key_tokens: tokens,
                        channels,
                    };
                    texture_flow::attend(gpu, dims, q, k, v)
                },
            )?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let shape = texture_encoder::encode(weights, &grid, &device)?;
        let latent = texture_flow::sample(
            &weights.join(CHECKPOINTS[2]),
            &grid.levels[4],
            shape,
            &features,
            seed,
            gpu,
        )?;
        let values = texture_decoder::decode(
            &weights.join(CHECKPOINTS[3]),
            &grid,
            &latent,
            &device,
            |m, x| texture_flow::project(gpu, m, x),
        )?;
        let field = grid.levels[0].iter().copied().zip(values).collect();
        texture_asset::write_glb(output, &mesh, |point| sample(&field, grid.position(point)))?;
        Ok(())
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn interpolate_only_active_voxel_centers() {
            let field = HashMap::from([([0, 0, 0], [0.25; 6]), ([1, 0, 0], [0.75; 6])]);
            assert_eq!(sample(&field, [0.5; 3]), [0.25; 6]);
            assert_eq!(sample(&field, [1., 0., 0.]), [0.5; 6]);
            assert_eq!(sample(&field, [1.5, 0.5, 0.5]), [0.75; 6]);
            assert_eq!(sample(&field, [3.; 3]), [0.; 6]);
        }
    }
}

pub fn seeded_noise(seed: u32, elements: usize) -> Vec<f32> {
    noise::Noise::new(seed).latent(elements)
}

pub fn seeded_shape_noise(seed: u32, elements: usize) -> Vec<f32> {
    let mut noise = noise::Noise::new(seed);
    noise.skip(16 * 16 * 16 * 8);
    noise.latent(elements)
}
