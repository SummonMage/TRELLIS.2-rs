//! One dense sparse-structure DiT block, following trellis.cpp v0.8.1 `src/dit.cpp`.

use std::io;

use half::f16;

use crate::attention::AttentionShape;
use crate::gguf::{Gguf, Kind};
use crate::q4::{BLOCK_BYTES, BLOCK_WIDTH, Matrix};

const LN_EPSILON: f32 = 1e-6;
const RMS_EPSILON: f32 = 1e-12;

/// Rotary tables in `[token, head_dim/2]` order. Rotates adjacent channel
/// pairs independently within each head.
#[derive(Clone, Copy)]
pub struct Rope<'a> {
    pub cos: &'a [f32],
    pub sin: &'a [f32],
}

/// Cross-attention K and V for one block and conditioning sequence. Reuse
/// across denoising steps; prepare separately for each CFG condition.
pub struct ContextKv {
    block_index: usize,
    heads: usize,
    head_dim: usize,
    tokens: usize,
    key: Vec<f32>,
    value: Vec<f32>,
}

/// Packed weights for a block. Projections use `[row, channel]` batches;
/// the attention callback uses this crate's `[head, token, channel]` layout.
pub struct Block {
    index: usize,
    heads: usize,
    head_dim: usize,
    width: usize,
    context_width: usize,
    modulation: Vec<f32>,
    self_qkv: Linear,
    self_out: Linear,
    self_q_gamma: Vec<f32>,
    self_k_gamma: Vec<f32>,
    cross_q: Linear,
    cross_kv: Linear,
    cross_out: Linear,
    cross_q_gamma: Vec<f32>,
    cross_k_gamma: Vec<f32>,
    cross_norm_weight: Vec<f32>,
    cross_norm_bias: Vec<f32>,
    mlp_up: Linear,
    mlp_down: Linear,
}

impl Block {
    pub fn load(
        model: &mut Gguf,
        index: usize,
        heads: usize,
        head_dim: usize,
        context_width: usize,
    ) -> io::Result<Self> {
        let width = heads
            .checked_mul(head_dim)
            .filter(|width| *width > 0 && *width <= usize::MAX / 6)
            .ok_or_else(|| invalid("invalid SS block width"))?;
        if !head_dim.is_multiple_of(2) || context_width == 0 {
            return Err(invalid("invalid SS block head or context width"));
        }
        let prefix = format!("blocks.{index}");
        let sa = format!("{prefix}.self_attn");
        let ca = format!("{prefix}.cross_attn");
        let up = format!("{prefix}.mlp.mlp.0");
        let ff_width = model
            .tensors()
            .get(&format!("{up}.weight"))
            .and_then(|t| t.dims.get(1))
            .and_then(|&n| usize::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| invalid(format!("invalid tensor {up}.weight")))?;
        let gamma_dims = [head_dim as u64, heads as u64];
        let norm_dims = [width as u64];
        Ok(Self {
            index,
            heads,
            head_dim,
            width,
            context_width,
            modulation: constant(
                model,
                &format!("{prefix}.modulation"),
                &[(6 * width) as u64],
            )?,
            self_qkv: Linear::load(model, &format!("{sa}.to_qkv"), width, 3 * width)?,
            self_out: Linear::load(model, &format!("{sa}.to_out"), width, width)?,
            self_q_gamma: constant(model, &format!("{sa}.q_rms_norm.gamma"), &gamma_dims)?,
            self_k_gamma: constant(model, &format!("{sa}.k_rms_norm.gamma"), &gamma_dims)?,
            cross_q: Linear::load(model, &format!("{ca}.to_q"), width, width)?,
            cross_kv: Linear::load(model, &format!("{ca}.to_kv"), context_width, 2 * width)?,
            cross_out: Linear::load(model, &format!("{ca}.to_out"), width, width)?,
            cross_q_gamma: constant(model, &format!("{ca}.q_rms_norm.gamma"), &gamma_dims)?,
            cross_k_gamma: constant(model, &format!("{ca}.k_rms_norm.gamma"), &gamma_dims)?,
            cross_norm_weight: constant(model, &format!("{prefix}.norm2.weight"), &norm_dims)?,
            cross_norm_bias: constant(model, &format!("{prefix}.norm2.bias"), &norm_dims)?,
            mlp_up: Linear::load(model, &up, width, ff_width)?,
            mlp_down: Linear::load(model, &format!("{prefix}.mlp.mlp.2"), ff_width, width)?,
        })
    }

    /// Project raw token-major image conditioning and apply cross K RMSNorm.
    pub fn prepare_context(
        &self,
        context: &[f32],
        project: &mut impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<ContextKv> {
        let tokens = row_count(context, self.context_width, "SS context")?;
        let kv = self.cross_kv.run(context, project)?;
        let key = self.to_heads(&kv, tokens, 2, 0, Some(&self.cross_k_gamma), None);
        let value = self.to_heads(&kv, tokens, 2, 1, None, None);
        Ok(ContextKv {
            block_index: self.index,
            heads: self.heads,
            head_dim: self.head_dim,
            tokens,
            key,
            value,
        })
    }

    /// Update the token-major hidden state in place. Modulation is the shared
    /// timestep projection, before adding this block's learned offset.
    pub fn forward(
        &self,
        h: &mut [f32],
        modulation: &[f32],
        context: &ContextKv,
        rope: Rope<'_>,
        project: &mut impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
        attend: &mut impl FnMut(AttentionShape, &[f32], &[f32], &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<()> {
        let tokens = row_count(h, self.width, "SS hidden state")?;
        if modulation.len() != 6 * self.width {
            return Err(invalid("invalid SS shared modulation length"));
        }
        if (self.index, self.heads, self.head_dim)
            != (context.block_index, context.heads, context.head_dim)
        {
            return Err(invalid("SS context cache belongs to a different block"));
        }
        let rope_count = tokens * (self.head_dim / 2);
        if rope.cos.len() != rope_count || rope.sin.len() != rope_count {
            return Err(invalid("invalid SS rotary table length"));
        }

        let modulated: Vec<_> = modulation
            .iter()
            .zip(&self.modulation)
            .map(|(shared, local)| shared + local)
            .collect();
        let mut rows = modulated.chunks_exact(self.width);
        let shift_self = rows.next().unwrap();
        let scale_self = rows.next().unwrap();
        let gate_self = rows.next().unwrap();
        let shift_mlp = rows.next().unwrap();
        let scale_mlp = rows.next().unwrap();
        let gate_mlp = rows.next().unwrap();
        let mut hh = vec![0.0; h.len()];

        normalize(h, &mut hh, shift_self, scale_self, true);
        let self_attention = {
            let qkv = self.self_qkv.run(&hh, project)?;
            let q = self.to_heads(&qkv, tokens, 3, 0, Some(&self.self_q_gamma), Some(rope));
            let k = self.to_heads(&qkv, tokens, 3, 1, Some(&self.self_k_gamma), Some(rope));
            let v = self.to_heads(&qkv, tokens, 3, 2, None, None);
            attend(self.attention_shape(tokens, tokens), &q, &k, &v)?
        };
        self.copy_head_rows(&self_attention, &mut hh, tokens)?;
        add_residual(h, self.self_out.run(&hh, project)?, Some(gate_self));

        normalize(
            h,
            &mut hh,
            &self.cross_norm_bias,
            &self.cross_norm_weight,
            false,
        );
        let cross_attention = {
            let q = self.cross_q.run(&hh, project)?;
            let q = self.to_heads(&q, tokens, 1, 0, Some(&self.cross_q_gamma), None);
            attend(
                self.attention_shape(tokens, context.tokens),
                &q,
                &context.key,
                &context.value,
            )?
        };
        self.copy_head_rows(&cross_attention, &mut hh, tokens)?;
        add_residual(h, self.cross_out.run(&hh, project)?, None);

        normalize(h, &mut hh, shift_mlp, scale_mlp, true);
        let mut inner = self.mlp_up.run(&hh, project)?;
        inner.iter_mut().for_each(|x| *x = gelu(*x));
        add_residual(h, self.mlp_down.run(&inner, project)?, Some(gate_mlp));
        Ok(())
    }

    fn attention_shape(&self, query_tokens: usize, key_tokens: usize) -> AttentionShape {
        AttentionShape {
            heads: self.heads,
            query_tokens,
            key_tokens,
            channels: self.head_dim,
        }
    }

    /// Pick one part of a fused projection, optionally normalize/rotate, and
    /// transpose to head-major order in one pass.
    fn to_heads(
        &self,
        fused: &[f32],
        tokens: usize,
        parts: usize,
        part: usize,
        gamma: Option<&[f32]>,
        rope: Option<Rope<'_>>,
    ) -> Vec<f32> {
        let mut result = vec![0.0; tokens * self.width];
        let half = self.head_dim / 2;
        for (token, row) in fused.chunks_exact(parts * self.width).enumerate() {
            let x = &row[part * self.width..(part + 1) * self.width];
            for (head, x) in x.chunks_exact(self.head_dim).enumerate() {
                let base = (head * tokens + token) * self.head_dim;
                let dst = &mut result[base..base + self.head_dim];
                dst.copy_from_slice(x);
                if let Some(gamma) = gamma {
                    let start = head * self.head_dim;
                    rms_norm(dst, &gamma[start..start + self.head_dim]);
                }
                if let Some(rope) = rope {
                    for j in 0..half {
                        let cos = rope.cos[token * half + j];
                        let sin = rope.sin[token * half + j];
                        let (a, b) = (dst[2 * j], dst[2 * j + 1]);
                        dst[2 * j] = a * cos - b * sin;
                        dst[2 * j + 1] = b * cos + a * sin;
                    }
                }
            }
        }
        result
    }

    fn copy_head_rows(&self, source: &[f32], rows: &mut [f32], tokens: usize) -> io::Result<()> {
        if source.len() != rows.len() {
            return Err(invalid("invalid SS attention output length"));
        }
        for (token, row) in rows.chunks_exact_mut(self.width).enumerate() {
            for (head, dst) in row.chunks_exact_mut(self.head_dim).enumerate() {
                let start = (head * tokens + token) * self.head_dim;
                dst.copy_from_slice(&source[start..start + self.head_dim]);
            }
        }
        Ok(())
    }
}

struct Linear {
    input: usize,
    output: usize,
    packed: Vec<u8>,
    bias: Vec<f32>,
}

impl Linear {
    fn load(model: &mut Gguf, name: &str, input: usize, output: usize) -> io::Result<Self> {
        let name_weight = format!("{name}.weight");
        if tensor_kind(model, &name_weight, &[input as u64, output as u64])? != Kind::Q4_0 {
            return Err(invalid(format!("{name_weight} is not Q4_0")));
        }
        let packed = model.read_tensor(&name_weight)?;
        Matrix::new(&packed, input, output)?;
        let bias = constant(model, &format!("{name}.bias"), &[output as u64])?;
        Ok(Self {
            input,
            output,
            packed,
            bias,
        })
    }

    fn run(
        &self,
        input: &[f32],
        project: &mut impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
    ) -> io::Result<Vec<f32>> {
        let rows = row_count(input, self.input, "SS projection input")?;
        let matrix = Matrix::new(&self.packed, self.input, self.output)?;
        let mut projected = project(&matrix, input)?;
        if Some(projected.len()) != rows.checked_mul(self.output) {
            return Err(invalid("invalid SS projection output length"));
        }
        for row in projected.chunks_exact_mut(self.output) {
            for (v, bias) in row.iter_mut().zip(&self.bias) {
                *v += bias;
            }
        }
        Ok(projected)
    }
}

fn invalid(message: impl Into<String>) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.into())
}

fn row_count(values: &[f32], width: usize, name: &str) -> io::Result<usize> {
    if values.is_empty() || !values.len().is_multiple_of(width) {
        return Err(invalid(format!("invalid {name} length")));
    }
    Ok(values.len() / width)
}

fn tensor_kind(model: &Gguf, name: &str, dims: &[u64]) -> io::Result<Kind> {
    model
        .tensors()
        .get(name)
        .filter(|tensor| tensor.dims == dims)
        .map(|tensor| tensor.kind)
        .ok_or_else(|| {
            invalid(format!(
                "missing or mis-shaped tensor {name}; expected {dims:?}"
            ))
        })
}

fn constant(model: &mut Gguf, name: &str, dims: &[u64]) -> io::Result<Vec<f32>> {
    let kind = tensor_kind(model, name, dims)?;
    let bytes = model.read_tensor(name)?;
    match kind {
        Kind::F32 => Ok(bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&b| f32::from_le_bytes(b))
            .collect()),
        Kind::F16 => Ok(bytes
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&b| f16::from_le_bytes(b).to_f32())
            .collect()),
        Kind::Q4_0 => {
            let mut result = Vec::with_capacity(bytes.len() / BLOCK_BYTES * BLOCK_WIDTH);
            for block in bytes.as_chunks::<BLOCK_BYTES>().0 {
                let scale = f16::from_le_bytes([block[0], block[1]]).to_f32();
                for shift in [0, 4] {
                    result.extend(
                        block[2..]
                            .iter()
                            .map(|byte| f32::from(i16::from((byte >> shift) & 15) - 8) * scale),
                    );
                }
            }
            Ok(result)
        }
        _ => Err(invalid(format!("unsupported encoding for {name}"))),
    }
}

fn normalize(src: &[f32], dst: &mut [f32], bias: &[f32], scale: &[f32], adaptive: bool) {
    let width = scale.len();
    for (src, dst) in src.chunks_exact(width).zip(dst.chunks_exact_mut(width)) {
        let mean = (src.iter().map(|&x| f64::from(x)).sum::<f64>() / width as f64) as f32;
        let mut var = 0.0_f64;
        for (&x, y) in src.iter().zip(dst.iter_mut()) {
            *y = x - mean;
            var += f64::from(*y * *y);
        }
        let inv = 1.0 / ((var / width as f64) as f32 + LN_EPSILON).sqrt();
        for ((y, &bias), &scale) in dst.iter_mut().zip(bias).zip(scale) {
            let gain = if adaptive { 1.0 + scale } else { scale };
            *y = (*y * inv) * gain + bias;
        }
    }
}

fn rms_norm(x: &mut [f32], gamma: &[f32]) {
    let sum = x.iter().map(|&a| f64::from(a * a)).sum::<f64>();
    let inv = 1.0 / ((sum / x.len() as f64) as f32 + RMS_EPSILON).sqrt();
    for (x, &gamma) in x.iter_mut().zip(gamma) {
        *x = (*x * inv) * gamma;
    }
}

fn add_residual(h: &mut [f32], residual: Vec<f32>, gate: Option<&[f32]>) {
    if let Some(gate) = gate {
        for ((dst, src), gate) in h.iter_mut().zip(residual).zip(gate.iter().cycle()) {
            *dst += src * gate;
        }
    } else {
        for (dst, src) in h.iter_mut().zip(residual) {
            *dst += src;
        }
    }
}

fn gelu(x: f32) -> f32 {
    // GGML GELU (OpenAI tanh approximation), not erf GELU or QuickGELU.
    0.5 * x * (1.0 + (0.797_884_6 * x * (1.0 + 0.044_715 * x * x)).tanh())
}
