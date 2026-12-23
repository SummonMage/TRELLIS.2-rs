//! DINOv3 ViT-L/16 input embeddings from TRELLIS's `dinov3.gguf`.
//!
//! This stops before the transformer blocks, RoPE, and final non-affine
//! layer norm in trellis.cpp v0.8.1. There are no positional embeddings
//! added at this stage.

use std::{fs::File, io::BufReader, path::Path};

use candle_core::quantized::{GgmlDType, gguf_file::Content};
use candle_core::{DType, Device, Result, Tensor, bail};

const PATCH_SIZE: usize = 16;
const WIDTH: usize = 1024;
const REGISTERS: usize = 4;

/// Holds just the patch projection and learned prefix from a DINOv3 checkpoint.
pub struct DinoPatchEmbed {
    weight: Tensor,
    bias: Tensor,
    prefix: Tensor,
    patch_size: usize,
}

impl DinoPatchEmbed {
    /// Read the four embedding tensors from the GGUF; transformer weights
    /// remain on disk.
    pub fn load(path: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let mut reader = BufReader::new(File::open(path)?);
        let content = Content::read(&mut reader)?;
        // Candle has already reversed the GGML dimension order.
        let mut read = |name, shape: &[usize], dtype| {
            let Some(info) = content.tensor_infos.get(name) else {
                bail!("DINOv3 checkpoint is missing {name}");
            };
            if info.shape.dims() != shape || info.ggml_dtype != dtype {
                bail!(
                    "DINOv3 {name}: expected {dtype:?} {shape:?}, got {:?} {:?}",
                    info.ggml_dtype,
                    info.shape.dims()
                );
            }
            content
                .tensor(&mut reader, name, &Device::Cpu)?
                .dequantize(device)
        };

        let weight = read(
            "patch_embed.proj.weight",
            &[WIDTH, 3, PATCH_SIZE, PATCH_SIZE],
            GgmlDType::F16,
        )?;
        let bias = read("patch_embed.proj.bias", &[WIDTH], GgmlDType::F32)?;
        let cls = read("cls_token", &[1, 1, WIDTH], GgmlDType::F16)?;
        let registers = read("reg_token", &[1, REGISTERS, WIDTH], GgmlDType::F16)?;
        Ok(Self {
            weight,
            bias,
            prefix: Tensor::cat(&[&cls, &registers], 1)?,
            patch_size: PATCH_SIZE,
        })
    }

    /// Embed F32 RGB `[batch, 3, height, width]` on the weights' device.
    ///
    /// Supply already resized and ImageNet-normalized pixels: subtract
    /// `[0.485, 0.456, 0.406]` from RGB in `[0, 1]` and divide by
    /// `[0.229, 0.224, 0.225]` per channel. trellis.cpp resizes the cutout
    /// before this normalization, to 512 (and to 1024 in cascade mode).
    ///
    /// Height and width must be positive multiples of 16. Returns F32
    /// `[batch, 5 + (height / 16) * (width / 16), 1024]`, ordered class
    /// token, four register tokens, then patch tokens in row-major order.
    pub fn forward(&self, normalized_rgb: &Tensor) -> Result<Tensor> {
        let (batch, channels, height, width) = normalized_rgb.dims4()?;
        if normalized_rgb.dtype() != DType::F32 {
            bail!("DINOv3 expects F32 normalized RGB");
        }
        if !normalized_rgb.device().same_device(self.weight.device()) {
            bail!("DINOv3 input and weights must be on the same device");
        }
        let stride = self.patch_size;
        if channels != 3
            || batch == 0
            || height == 0
            || width == 0
            || height % stride != 0
            || width % stride != 0
        {
            bail!(
                "DINOv3 expects [batch, 3, H, W] with nonzero batch and H, W multiples of {stride}"
            );
        }

        // The pinned GGML convolution uses F16 im2col with F16 kernels.
        // Round the image the same way, then use Candle's F32 convolution.
        let rgb = normalized_rgb.to_dtype(DType::F16)?.to_dtype(DType::F32)?;
        let grid = rgb.conv2d(&self.weight, 0, stride, 1, 1)?;
        let (_, features, rows, cols) = grid.dims4()?;
        let patches = grid
            .permute((0, 2, 3, 1))?
            .reshape((batch, rows * cols, features))?
            .broadcast_add(&self.bias)?;
        let (_, prefix_len, _) = self.prefix.dims3()?;
        let prefix = self.prefix.broadcast_as((batch, prefix_len, features))?;
        Tensor::cat(&[&prefix, &patches], 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patch_projection_and_prefix_order() -> Result<()> {
        let dev = &Device::Cpu;
        // Channel 0, top-right and channel 1, bottom-left are the only
        // active coefficients. A 2x3 patch grid reveals transposed order.
        let mut kernel = [0f32; 24];
        kernel[1] = 2.;
        kernel[12 + 4 + 2] = -1.;
        let embed = DinoPatchEmbed {
            weight: Tensor::from_slice(&kernel, (2, 3, 2, 2), dev)?,
            bias: Tensor::new(&[1f32, -2.], dev)?,
            prefix: Tensor::from_slice(
                &[10f32, 11., 20., 21., 30., 31., 40., 41., 50., 51.],
                (1, 5, 2),
                dev,
            )?,
            patch_size: 2,
        };
        let image = Tensor::arange(0f32, 144., dev)?.reshape((2, 3, 4, 6))?;
        let output = embed.forward(&image)?.to_vec3::<f32>()?;
        for (sample, tokens) in output.iter().enumerate() {
            assert_eq!(
                &tokens[..5],
                &[[10., 11.], [20., 21.], [30., 31.], [40., 41.], [50., 51.]],
            );
            let offset = (sample * 72) as f32;
            assert_eq!(
                &tokens[5..],
                &[
                    [3. + 2. * offset, -32. - offset],
                    [7. + 2. * offset, -34. - offset],
                    [11. + 2. * offset, -36. - offset],
                    [27. + 2. * offset, -44. - offset],
                    [31. + 2. * offset, -46. - offset],
                    [35. + 2. * offset, -48. - offset],
                ],
            );
        }
        assert!(
            embed
                .forward(&Tensor::zeros((1, 3, 4, 5), DType::F32, dev)?)
                .is_err()
        );
        Ok(())
    }
}
