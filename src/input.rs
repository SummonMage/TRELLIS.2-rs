//! Prepare an externally masked RGBA PNG for DINOv3.

use std::{error::Error, io, path::Path};

use candle_core::{Device, Tensor};
use image::{Rgb, RgbImage, RgbaImage, imageops};

const MEAN: [f32; 3] = [0.485, 0.456, 0.406];
const STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Mask-aware square crop with the reference's 10% margin and black composite.
/// Fully opaque inputs are rejected; this is not a background-removal model.
pub fn crop_masked(image: &RgbaImage) -> io::Result<RgbImage> {
    let (width, height) = image.dimensions();
    let mut bounds = None::<(u32, u32, u32, u32)>;
    let mut has_alpha = false;
    for (x, y, pixel) in image.enumerate_pixels() {
        has_alpha |= pixel[3] < 250;
        if pixel[3] > 204 {
            bounds = Some(match bounds {
                None => (x, y, x, y),
                Some((x0, y0, x1, y1)) => (x.min(x0), y.min(y0), x.max(x1), y.max(y1)),
            });
        }
    }
    let Some((x0, y0, x1, y1)) = bounds.filter(|_| has_alpha) else {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a masked image with foreground and transparent background",
        ));
    };
    let half = (((x1 - x0).max(y1 - y0) / 2 + 1) as f32 * 1.1) as u32;
    let side = 2 * half;
    let left = (i64::from(x0) + i64::from(x1)) / 2 - i64::from(half);
    let top = (i64::from(y0) + i64::from(y1)) / 2 - i64::from(half);
    Ok(RgbImage::from_fn(side, side, |x, y| {
        let src_x = left + i64::from(x);
        let src_y = top + i64::from(y);
        if !(0..i64::from(width)).contains(&src_x) || !(0..i64::from(height)).contains(&src_y) {
            return Rgb([0; 3]);
        }
        let pixel = image.get_pixel(src_x as u32, src_y as u32);
        Rgb(std::array::from_fn(|c| {
            (u16::from(pixel[c]) * u16::from(pixel[3]) / 255) as u8
        }))
    }))
}

/// Resize with the Rust image crate's Catmull-Rom filter (not bit-identical
/// to stb's downsampling), then normalize to batch-major CHW on the CPU.
pub fn normalize(rgb: &RgbImage, side: u32) -> Result<Tensor, Box<dyn Error + Send + Sync>> {
    if side == 0 || !side.is_multiple_of(16) || rgb.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "expected a nonempty image and a positive size divisible by 16",
        )
        .into());
    }
    let resized = imageops::resize(rgb, side, side, imageops::FilterType::CatmullRom);
    let data: Vec<f32> = (0..3)
        .flat_map(|c| {
            resized
                .pixels()
                .map(move |p| (f32::from(p[c]) / 255.0 - MEAN[c]) / STD[c])
        })
        .collect();
    Ok(Tensor::from_vec(
        data,
        (1, 3, side as usize, side as usize),
        &Device::Cpu,
    )?)
}

pub fn load_masked(
    path: impl AsRef<Path>,
    side: u32,
) -> Result<Tensor, Box<dyn Error + Send + Sync>> {
    let image = image::open(path)?.into_rgba8();
    normalize(&crop_masked(&image)?, side)
}

#[cfg(test)]
mod tests {
    use super::*;
    use image::Rgba;

    #[test]
    fn crop_uses_alpha_not_hidden_rgb() {
        let mut source = RgbaImage::from_pixel(7, 5, Rgba([255, 255, 255, 0]));
        for y in 1..4 {
            source.put_pixel(2, y, Rgba([200, 42, 17, 255]));
            source.put_pixel(3, y, Rgba([220, 44, 20, 150]));
        }
        let crop = crop_masked(&source).unwrap();
        assert_eq!(crop.dimensions(), (4, 4));
        assert_eq!(crop.get_pixel(2, 2).0, [200, 42, 17]);
        assert_eq!(crop.get_pixel(3, 2).0, [129, 25, 11]);
        assert_eq!(crop.get_pixel(0, 0).0, [0; 3]);
        assert!(crop_masked(&RgbaImage::from_pixel(1, 1, Rgba([0, 0, 0, 255]))).is_err());
    }

    #[test]
    fn normalization_is_planar() {
        let rgb = RgbImage::from_pixel(16, 16, Rgb([0, 255, 128]));
        let t = normalize(&rgb, 16).unwrap();
        assert_eq!(t.dims(), [1, 3, 16, 16]);
        let data = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(data[0], -MEAN[0] / STD[0]);
        assert_eq!(data[256], (1.0 - MEAN[1]) / STD[1]);
        assert_eq!(data[512], (128.0 / 255.0 - MEAN[2]) / STD[2]);
    }
}
