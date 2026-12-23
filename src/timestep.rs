//! Shared timestep conditioning for the TRELLIS.2 flow transformers.

use candle_core::{Device, Result, Tensor};

use crate::{
    gguf::{Gguf, Kind},
    q4::Matrix,
};

const FREQUENCIES: usize = 128;

/// `t` is the model timestep (the sampler's continuous time multiplied by 1000).
pub fn frequency_embedding(t: f32) -> [f32; 2 * FREQUENCIES] {
    let mut output = [0.0; 2 * FREQUENCIES];
    for j in 0..FREQUENCIES {
        let frequency = (-10000.0f32.ln() * j as f32 / FREQUENCIES as f32).exp();
        output[j] = (t * frequency).cos();
        output[FREQUENCIES + j] = (t * frequency).sin();
    }
    output
}

pub struct Conditioning {
    pub embedding: Vec<f32>,
    /// Six consecutive vectors of model width for the shared AdaLN modulation.
    pub modulation: Vec<f32>,
}

/// Runs the three checkpoint projections using the supplied packed-matrix backend.
/// Candle handles the bias and SiLU tensor operations on the small host vectors.
pub fn condition(
    model: &mut Gguf,
    t: f32,
    mut project: impl FnMut(&Matrix<'_>, &[f32]) -> std::io::Result<Vec<f32>>,
) -> Result<Conditioning> {
    if !t.is_finite() {
        candle_core::bail!("model timestep must be finite");
    }
    let mut linear = |model: &mut Gguf, prefix: &str, x: &[f32]| -> Result<Tensor> {
        let weight_name = format!("{prefix}.weight");
        let bias_name = format!("{prefix}.bias");
        let Some(weight) = model.tensors().get(&weight_name) else {
            candle_core::bail!("missing {weight_name}");
        };
        let &[input, output] = weight.dims.as_slice() else {
            candle_core::bail!("{weight_name} is not a matrix");
        };
        if weight.kind != Kind::Q4_0 || input != x.len() as u64 {
            candle_core::bail!("invalid Q4_0 weight {weight_name}");
        }
        let Some(bias) = model.tensors().get(&bias_name) else {
            candle_core::bail!("missing {bias_name}");
        };
        if bias.dims != [output] || !matches!(bias.kind, Kind::F32 | Kind::F16) {
            candle_core::bail!("invalid bias {bias_name}");
        }
        let bias_kind = bias.kind;
        let bytes = model.read_tensor(&weight_name)?;
        let output = usize::try_from(output).map_err(candle_core::Error::wrap)?;
        let weight = Matrix::new(&bytes, x.len(), output)?;
        let projected = project(&weight, x)?;
        let bias_bytes = model.read_tensor(&bias_name)?;
        let bias: Vec<f32> = match bias_kind {
            Kind::F32 => bias_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| f32::from_le_bytes(b))
                .collect(),
            Kind::F16 => bias_bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| half::f16::from_le_bytes(b).to_f32())
                .collect(),
            _ => unreachable!(),
        };
        Tensor::from_vec(projected, output, &Device::Cpu)?.add(&Tensor::from_vec(
            bias,
            output,
            &Device::Cpu,
        )?)
    };
    let hidden = linear(model, "t_embedder.mlp.0", &frequency_embedding(t))?.silu()?;
    let embedding = linear(model, "t_embedder.mlp.2", &hidden.to_vec1::<f32>()?)?;
    let modulation = linear(
        model,
        "adaLN_modulation.1",
        &embedding.silu()?.to_vec1::<f32>()?,
    )?;
    if embedding.elem_count() != hidden.elem_count()
        || embedding.elem_count().checked_mul(6) != Some(modulation.elem_count())
    {
        candle_core::bail!("checkpoint has invalid timestep conditioning widths");
    }
    Ok(Conditioning {
        embedding: embedding.to_vec1()?,
        modulation: modulation.to_vec1()?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frequency_order_and_model_time() {
        let zero = frequency_embedding(0.0);
        assert_eq!(&zero[..128], &[1.0; 128]);
        assert_eq!(&zero[128..], &[0.0; 128]);
        let t = 1000.0_f32;
        let x = frequency_embedding(t);
        assert_eq!(x[0], t.cos());
        assert_eq!(x[128], t.sin());
        assert!((x[64] - 10.0_f32.cos()).abs() < 1e-5);
    }
}
