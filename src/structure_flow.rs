//! Image-conditioned flow shared by sparse structure, shape and texture SLAT.

use std::{io, path::Path};

use half::f16;

use crate::{
    attention::AttentionShape,
    gguf::{Gguf, Kind},
    q4::Matrix,
    sampler::{Conditioning, FlowEulerGuidanceIntervalSampler},
    ss_block::{Block, ContextKv, Rope},
    timestep,
};

const WIDTH: usize = 1536;
const HEADS: usize = 12;
const HEAD_DIM: usize = 128;
const CONTEXT: usize = 1024;
const BLOCKS: usize = 30;

#[derive(Clone, Copy)]
pub enum Stage {
    Structure,
    Shape,
}

impl Stage {
    pub fn channels(self) -> usize {
        match self {
            Self::Structure => 8,
            Self::Shape => 32,
        }
    }

    pub fn sampler(self, steps: usize) -> FlowEulerGuidanceIntervalSampler {
        let (rescale_t, guidance_rescale) = match self {
            Self::Structure => (5.0, 0.7),
            Self::Shape => (3.0, 0.5),
        };
        FlowEulerGuidanceIntervalSampler {
            sigma_min: 1e-5,
            steps,
            rescale_t,
            guidance_strength: 7.5,
            guidance_rescale,
            guidance_interval: (0.6, 1.0),
        }
    }
}

/// x outermost, z innermost, as expected by the structure decoder.
pub fn structure_coords() -> Vec<[i32; 3]> {
    (0..16)
        .flat_map(|x| (0..16).flat_map(move |y| (0..16).map(move |z| [x, y, z])))
        .collect()
}

/// Undo the shape flow's channel-wise training normalization before decoding.
pub fn denormalize_shape(latent: &mut [f32]) -> io::Result<()> {
    scale_shape(latent, false)
}

pub(crate) fn normalize_shape(latent: &mut [f32]) -> io::Result<()> {
    scale_shape(latent, true)
}

#[allow(clippy::excessive_precision)] // Preserve the published reference literals.
fn scale_shape(latent: &mut [f32], normalize: bool) -> io::Result<()> {
    const MEAN: [f32; 32] = [
        0.781296, 0.018091, -0.495192, -0.558457, 1.060530, 0.093252, 1.518149, -0.933218,
        -0.732996, 2.604095, -0.118341, -2.143904, 0.495076, -2.179512, -2.130751, -0.996944,
        0.261421, -2.217463, 1.260067, -0.150213, 3.790713, 1.481266, -1.046058, -1.523667,
        -0.059621, 2.220780, 1.621212, 0.877230, 0.567247, -3.175944, -3.186688, 1.578665,
    ];
    const STD: [f32; 32] = [
        5.972266, 4.706852, 5.445010, 5.209927, 5.320220, 4.547237, 5.020802, 5.444004, 5.226681,
        5.683095, 4.831436, 5.286469, 5.652043, 5.367606, 5.525084, 4.730578, 4.805265, 5.124013,
        5.530808, 5.619001, 5.103930, 5.417670, 5.269677, 5.547194, 5.634698, 5.235274, 6.110351,
        5.511298, 6.237273, 4.879207, 5.347008, 5.405691,
    ];
    if !latent.len().is_multiple_of(32) {
        return Err(invalid("expected 32 channels per shape latent row"));
    }
    for row in latent.as_chunks_mut::<32>().0 {
        for ((x, std), mean) in row.iter_mut().zip(STD).zip(MEAN) {
            *x = if normalize {
                (*x - mean) / std
            } else {
                *x * std + mean
            };
        }
    }
    Ok(())
}

pub struct Flow {
    model: Gguf,
    blocks: Vec<Block>,
    input: Linear,
    output: Linear,
}

impl Flow {
    pub fn load(path: impl AsRef<Path>, stage: Stage) -> io::Result<Self> {
        let channels = stage.channels();
        Self::load_widths(path, channels, channels)
    }

    pub(crate) fn load_texture(path: impl AsRef<Path>) -> io::Result<Self> {
        Self::load_widths(path, 64, 32)
    }

    fn load_widths(path: impl AsRef<Path>, inputs: usize, channels: usize) -> io::Result<Self> {
        let mut model = Gguf::open(path)?;
        let input = Linear::load(&mut model, "input_layer", inputs, WIDTH)?;
        let output = Linear::load(&mut model, "out_layer", WIDTH, channels)?;
        let blocks = (0..BLOCKS)
            .map(|i| Block::load(&mut model, i, HEADS, HEAD_DIM, CONTEXT))
            .collect::<io::Result<_>>()?;
        Ok(Self {
            model,
            blocks,
            input,
            output,
        })
    }

    /// The latent is token-major and `coords` are the positions of those tokens,
    /// in the same order. Negative conditioning is an all-zero image embedding.
    pub fn sample(
        &mut self,
        latent: &mut [f32],
        coords: &[[i32; 3]],
        image_features: &[f32],
        sampler: &FlowEulerGuidanceIntervalSampler,
        project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
        attend: impl FnMut(AttentionShape, &[f32], &[f32], &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<()> {
        self.sample_conditioned(
            latent,
            coords,
            image_features,
            &[],
            sampler,
            project,
            attend,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn sample_conditioned(
        &mut self,
        latent: &mut [f32],
        coords: &[[i32; 3]],
        image_features: &[f32],
        shape: &[f32],
        sampler: &FlowEulerGuidanceIntervalSampler,
        mut project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
        mut attend: impl FnMut(AttentionShape, &[f32], &[f32], &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<()> {
        if coords.is_empty()
            || coords.len().checked_mul(self.output.outputs) != Some(latent.len())
            || coords
                .len()
                .checked_mul(self.input.inputs - self.output.outputs)
                != Some(shape.len())
            || image_features.is_empty()
            || !image_features.len().is_multiple_of(CONTEXT)
        {
            return Err(invalid("invalid latent or image conditioning shape"));
        }

        let (cos, sin) = rope_tables(coords);
        let mut joined = shape_conditioning(shape);
        // Every token of the negative embedding is identical. Its projected K/V
        // rows are therefore identical too, so attention needs only one such row.
        let negative_features = [0.0; CONTEXT];
        let mut positive = None;
        let mut negative = None;
        let mut cached_t = None;
        sampler.sample(latent, |x, t, branch, velocity| {
            let (context, features) = match branch {
                Conditioning::Positive => (&mut positive, image_features),
                Conditioning::Negative => (&mut negative, negative_features.as_slice()),
            };
            if context.is_none() {
                *context = Some(
                    self.blocks
                        .iter()
                        .map(|block| block.prepare_context(features, &mut project))
                        .collect::<io::Result<Vec<ContextKv>>>()?,
                );
            }
            if cached_t.as_ref().is_none_or(|(previous, _)| *previous != t) {
                let timestep = timestep::condition(&mut self.model, t, &mut project)
                    .map_err(io::Error::other)?;
                cached_t = Some((t, timestep.modulation));
            }
            let modulation = &cached_t.as_ref().unwrap().1;
            let input = conditioned_input(x, &mut joined);
            let mut hidden = self.input.forward(input, &mut project)?;
            for (block, kv) in self.blocks.iter().zip(context.as_ref().unwrap()) {
                block.forward(
                    &mut hidden,
                    modulation,
                    kv,
                    Rope {
                        cos: &cos,
                        sin: &sin,
                    },
                    &mut project,
                    &mut attend,
                )?;
            }
            normalize_rows(&mut hidden);
            velocity.copy_from_slice(&self.output.forward(&hidden, &mut project)?);
            Ok(())
        })
    }
}

fn rope_tables(coords: &[[i32; 3]]) -> (Vec<f32>, Vec<f32>) {
    const PAIRS: usize = HEAD_DIM / 2;
    const PER_AXIS: usize = PAIRS / 3;
    let freqs: [f32; PER_AXIS] =
        std::array::from_fn(|i| 1.0 / 10_000.0_f32.powf(i as f32 / PER_AXIS as f32));
    let mut cos = Vec::with_capacity(coords.len() * PAIRS);
    let mut sin = Vec::with_capacity(coords.len() * PAIRS);
    for coord in coords {
        for &value in coord {
            for &frequency in &freqs {
                let (s, c) = (value as f32 * frequency).sin_cos();
                cos.push(c);
                sin.push(s);
            }
        }
        cos.push(1.0);
        sin.push(0.0);
    }
    (cos, sin)
}

fn normalize_rows(hidden: &mut [f32]) {
    for row in hidden.as_chunks_mut::<WIDTH>().0 {
        let mean = row.iter().sum::<f32>() / WIDTH as f32;
        let variance = row.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / WIDTH as f32;
        let scale = (variance + 1e-5).sqrt().recip();
        for x in row {
            *x = (*x - mean) * scale;
        }
    }
}

// CFG drops only the image, not the mesh. Reuse the fixed shape portion
// of each [noisy texture, normalized shape] row across branches and steps.
fn shape_conditioning(shape: &[f32]) -> Vec<f32> {
    let mut rows = vec![0.; 2 * shape.len()];
    for (row, cond) in rows.chunks_exact_mut(64).zip(shape.chunks_exact(32)) {
        row[32..].copy_from_slice(cond);
    }
    rows
}

fn conditioned_input<'a>(x: &'a [f32], joined: &'a mut [f32]) -> &'a [f32] {
    if joined.is_empty() {
        return x;
    }
    for (row, noise) in joined.chunks_exact_mut(64).zip(x.chunks_exact(32)) {
        row[..32].copy_from_slice(noise);
    }
    joined
}

enum Weight {
    Packed(Vec<u8>),
    Dense(Vec<f32>),
}

struct Linear {
    inputs: usize,
    outputs: usize,
    weight: Weight,
    bias: Vec<f32>,
}

impl Linear {
    fn load(model: &mut Gguf, name: &str, inputs: usize, outputs: usize) -> io::Result<Self> {
        let weight_name = format!("{name}.weight");
        let bias_name = format!("{name}.bias");
        let weight_kind = tensor_kind(model, &weight_name, &[inputs as u64, outputs as u64])?;
        let bias_kind = tensor_kind(model, &bias_name, &[outputs as u64])?;
        let bytes = model.read_tensor(&weight_name)?;
        let weight = if weight_kind == Kind::Q4_0 {
            Matrix::new(&bytes, inputs, outputs)?;
            Weight::Packed(bytes)
        } else {
            Weight::Dense(floats(weight_kind, &bytes)?)
        };
        let bias = floats(bias_kind, &model.read_tensor(&bias_name)?)?;
        Ok(Self {
            inputs,
            outputs,
            weight,
            bias,
        })
    }

    fn forward(
        &self,
        x: &[f32],
        project: &mut impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<Vec<f32>> {
        let mut result = match &self.weight {
            Weight::Packed(bytes) => project(&Matrix::new(bytes, self.inputs, self.outputs)?, x)?,
            // The structure input stem has only eight F16 values per output.
            // GGML's F16 matmul rounds its activation operand to F16 as well.
            Weight::Dense(weights) => {
                let mut data = Vec::with_capacity(x.len() / self.inputs * self.outputs);
                for input in x.chunks_exact(self.inputs) {
                    let input: Vec<_> = input.iter().map(|&x| f16::from_f32(x).to_f32()).collect();
                    data.extend(
                        weights
                            .chunks_exact(self.inputs)
                            .map(|row| row.iter().zip(&input).map(|(w, x)| w * x).sum::<f32>()),
                    );
                }
                data
            }
        };
        if result.len() != x.len() / self.inputs * self.outputs {
            return Err(invalid("incorrect projection output length"));
        }
        for row in result.chunks_exact_mut(self.outputs) {
            for (x, b) in row.iter_mut().zip(&self.bias) {
                *x += b;
            }
        }
        Ok(result)
    }
}

fn tensor_kind(model: &Gguf, name: &str, dims: &[u64]) -> io::Result<Kind> {
    let tensor = model
        .tensors()
        .get(name)
        .ok_or_else(|| invalid(format!("missing tensor {name}")))?;
    if tensor.dims != dims {
        return Err(invalid(format!("unexpected dimensions for {name}")));
    }
    Ok(tensor.kind)
}

fn floats(kind: Kind, bytes: &[u8]) -> io::Result<Vec<f32>> {
    match kind {
        Kind::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()),
        Kind::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        _ => Err(invalid("expected unquantized float tensor")),
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shape_scaling_round_trips_channelwise() {
        let original: Vec<_> = (0..64).map(|i| i as f32 / 32.0 - 1.0).collect();
        let mut shape = original.clone();
        normalize_shape(&mut shape).unwrap();
        assert_ne!(shape, original);
        denormalize_shape(&mut shape).unwrap();
        assert!(
            shape
                .iter()
                .zip(original)
                .all(|(a, b)| (a - b).abs() < 1e-6)
        );
    }

    #[test]
    fn texture_rows_keep_shape_attached_between_steps() {
        let shape = [[1.; 32], [2.; 32]];
        let mut joined = shape_conditioning(shape.as_flattened());
        for x in [3., 4.] {
            let noise = [[x; 32], [-x; 32]];
            let input = conditioned_input(noise.as_flattened(), &mut joined);
            assert_eq!(
                input,
                [noise[0], shape[0], noise[1], shape[1]].as_flattened()
            );
        }
    }

    #[test]
    fn lattice_and_rope_use_xyz_order_and_leave_last_pair_alone() {
        let coords = structure_coords();
        assert_eq!(coords.len(), 4096);
        assert_eq!(coords[0], [0, 0, 0]);
        assert_eq!(coords[1], [0, 0, 1]);
        assert_eq!(coords[16], [0, 1, 0]);
        assert_eq!(coords[256], [1, 0, 0]);
        let (c, s) = rope_tables(&[[1, 2, 3]]);
        for (pair, angle) in [(0, 1f32), (21, 2.0), (42, 3.0), (63, 0.0)] {
            assert_eq!((c[pair], s[pair]), (angle.cos(), angle.sin()));
        }
    }
}
