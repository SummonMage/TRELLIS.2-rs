//! Bounded Vulkan evaluation of the TRELLIS.2 occupancy decoder.
use super::trellis_gpu_weights::{Projector, sparse_conv::Grid};
use crate::{
    gguf::{Gguf, Kind},
    ss_decoder::{COORD_SIDE, LATENT_CHANNELS, LATENT_SIDE, LOGIT_SIDE},
};
use candle_core::{Device, Tensor};
use std::{io, path::Path};

struct Decoder<'a> {
    model: Gguf,
    gpu: &'a Projector,
    budget: usize,
    cancel: &'a dyn Fn() -> io::Result<()>,
}

impl Decoder<'_> {
    fn read(&mut self, name: &str, kind: Kind, dims: &[u64]) -> io::Result<Vec<u8>> {
        if !self
            .model
            .tensors()
            .get(name)
            .is_some_and(|t| t.kind == kind && t.dims == dims)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("invalid structure decoder tensor {name}"),
            ));
        }
        self.model.read_tensor(name)
    }

    fn vector(&mut self, name: &str, len: usize) -> io::Result<Vec<f32>> {
        Ok(self
            .read(name, Kind::F32, &[len as u64])?
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| f32::from_le_bytes(v))
            .collect())
    }

    fn conv(
        &mut self,
        name: &str,
        x: &[f32],
        side: usize,
        ci: usize,
        co: usize,
    ) -> io::Result<Vec<f32>> {
        let weights = self.read(
            &format!("{name}.weight"),
            Kind::F16,
            &[3, 3, 3, (ci * co) as u64],
        )?;
        let bias = self.vector(&format!("{name}.bias"), co)?;
        let mut output = Vec::with_capacity(side.pow(3) * co);
        self.gpu.sparse_conv(
            self.budget,
            &weights,
            x,
            Grid::Dense(side),
            ci,
            co,
            self.cancel,
            |_, values| output.extend(values.iter().zip(bias.iter().cycle()).map(|(x, b)| x + b)),
        )?;
        Ok(output)
    }

    fn norm_silu(&mut self, name: &str, x: Vec<f32>, c: usize) -> io::Result<Vec<f32>> {
        let scale = self.vector(&format!("{name}.weight"), c)?;
        let bias = self.vector(&format!("{name}.bias"), c)?;
        let n = x.len() / c;
        let forward = || -> candle_core::Result<_> {
            let x = Tensor::from_vec(x, (n, c), &Device::Cpu)?;
            let scale = Tensor::from_vec(scale, c, &Device::Cpu)?;
            let bias = Tensor::from_vec(bias, c, &Device::Cpu)?;
            let mean = x.mean_keepdim(1)?;
            let centered = x.broadcast_sub(&mean)?;
            let variance = centered.sqr()?.mean_keepdim(1)?;
            centered
                .broadcast_div(&(variance + 1e-5)?.sqrt()?)?
                .broadcast_mul(&scale)?
                .broadcast_add(&bias)?
                .silu()?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        forward().map_err(io::Error::other)
    }

    fn block(&mut self, name: &str, x: &mut [f32], side: usize, c: usize) -> io::Result<()> {
        (self.cancel)()?;
        let h = self.norm_silu(&format!("{name}.norm1"), x.to_vec(), c)?;
        let h = self.conv(&format!("{name}.conv1"), &h, side, c, c)?;
        let h = self.norm_silu(&format!("{name}.norm2"), h, c)?;
        let h = self.conv(&format!("{name}.conv2"), &h, side, c, c)?;
        for (x, h) in x.iter_mut().zip(h) {
            *x += h;
        }
        Ok(())
    }

    fn up(
        &mut self,
        name: &str,
        x: &[f32],
        side: usize,
        ci: usize,
        co: usize,
    ) -> io::Result<Vec<f32>> {
        let x = self.conv(name, x, side, ci, co * 8)?;
        let shuffle = || -> candle_core::Result<_> {
            Tensor::from_vec(x, (side.pow(3), co * 8), &Device::Cpu)?
                .reshape(&[side, side, side, co, 2, 2, 2])?
                .permute(&[0, 4, 1, 5, 2, 6, 3][..])?
                .flatten_all()?
                .to_vec1::<f32>()
        };
        shuffle().map_err(io::Error::other)
    }
}

pub(super) fn logits(
    path: &Path,
    x: &[f32],
    gpu: &Projector,
    budget: usize,
    cancel: &dyn Fn() -> io::Result<()>,
) -> io::Result<Vec<f32>> {
    let mut d = Decoder {
        model: Gguf::open(path)?,
        gpu,
        budget,
        cancel,
    };
    let mut h = d.conv("input_layer", x, LATENT_SIDE, LATENT_CHANNELS, 512)?;
    for name in ["middle_block.0", "middle_block.1", "blocks.0", "blocks.1"] {
        d.block(name, &mut h, LATENT_SIDE, 512)?;
    }
    let mut h = d.up("blocks.2.conv", &h, LATENT_SIDE, 512, 128)?;
    for name in ["blocks.3", "blocks.4"] {
        d.block(name, &mut h, COORD_SIDE, 128)?;
    }
    let mut h = d.up("blocks.5.conv", &h, COORD_SIDE, 128, 32)?;
    for name in ["blocks.6", "blocks.7"] {
        d.block(name, &mut h, LOGIT_SIDE, 32)?;
    }
    let h = d.norm_silu("out_layer.0", h, 32)?;
    d.conv("out_layer.2", &h, LOGIT_SIDE, 32, 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore = "requires local TRELLIS checkpoint and hardware Vulkan"]
    fn occupancy_decoder_matches_cpu() -> io::Result<()> {
        let path = std::path::PathBuf::from(
            std::env::var_os("TRELLIS_TEST_MODELS").expect("local checkpoint path"),
        )
        .join("ss_dec.gguf");
        let vk = crate::gpu::Vulkan::open(None, false)?;
        let gpu = Projector::open(vk.info())?;
        let x = crate::seeded_noise(23, LATENT_SIDE.pow(3) * LATENT_CHANNELS);
        let start = std::time::Instant::now();
        let actual = logits(&path, &x, &gpu, 1 << 30, &|| Ok(()))?;
        eprintln!(
            "Vulkan occupancy decode: {:.2}s",
            start.elapsed().as_secs_f64()
        );
        let expected = crate::ss_decoder::SparseStructureDecoder::load(path)?.logits(&x)?;
        assert_eq!(actual.len(), expected.len());
        assert!(actual.iter().all(|v| v.is_finite()));
        let rms = (actual
            .iter()
            .zip(&expected)
            .map(|(a, b)| f64::from(a - b).powi(2))
            .sum::<f64>()
            / actual.len() as f64)
            .sqrt();
        let found = crate::ss_decoder::active_coords(&actual)?;
        let want = crate::ss_decoder::active_coords(&expected)?;
        let differences = found
            .iter()
            .filter(|v| want.binary_search(v).is_err())
            .count()
            + want
                .iter()
                .filter(|v| found.binary_search(v).is_err())
                .count();
        eprintln!(
            "Occupancy parity: RMS {rms:.6}, {differences} differing cells ({} CPU active)",
            want.len()
        );
        assert!(rms < 0.02 && differences <= 1 + want.len() / 100);
        Ok(())
    }
}
