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
pub mod texture_grid;
pub mod timestep;
mod trellis_gpu_attention;
mod trellis_gpu_weights;
mod trellis_shape_decoder;
mod trellis_structure_decoder;

pub fn seeded_noise(seed: u32, elements: usize) -> Vec<f32> {
    noise::Noise::new(seed).latent(elements)
}

pub fn seeded_shape_noise(seed: u32, elements: usize) -> Vec<f32> {
    let mut noise = noise::Noise::new(seed);
    noise.skip(16 * 16 * 16 * 8);
    noise.latent(elements)
}
