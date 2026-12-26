//! Decode a denormalized texture latent on the input mesh's sparse support.

use std::{collections::HashMap, error::Error, io, path::Path};

use crate::{
    q4::Matrix,
    sparse::{Coord, Subdivision},
    texture_grid::Grid,
    trellis_shape_decoder::{ConvDevice, ShapeDecoder},
};

/// C2S emits rows in parent/slot order, which can differ from the encoder's
/// sorted levels. Always index the current decoder coordinates, not a level.
fn subdivision(parents: &[Coord], children: &[Coord]) -> io::Result<Subdivision> {
    let rows: HashMap<_, _> = parents.iter().enumerate().map(|(i, &p)| (p, i)).collect();
    let mut mask = vec![0; parents.len() * 8];
    for &child in children {
        let parent = child.map(|v| v.div_euclid(2));
        let row = rows
            .get(&parent)
            .ok_or_else(|| io::Error::other("missing texture voxel parent"))?;
        let [x, y, z] = child.map(|v| (v & 1) as usize);
        let slot = x | (y << 1) | (z << 2);
        let active = &mut mask[row * 8 + slot];
        if *active != 0 {
            return Err(io::Error::other("duplicate texture voxel"));
        }
        *active = 1;
    }
    if mask.chunks_exact(8).any(|m| !m.contains(&1)) {
        return Err(io::Error::other("texture voxel has no children"));
    }
    Subdivision::from_mask(parents, &mask)
}

/// Restore the original surface cell order for the texture sampler.
fn pbr(surface: &[Coord], coords: &[Coord], raw: &[f32]) -> io::Result<Vec<[f32; 6]>> {
    if coords.len() != surface.len() || coords.len().checked_mul(6) != Some(raw.len()) {
        return Err(io::Error::other("incorrect texture decoder output shape"));
    }
    let rows: HashMap<_, _> = coords.iter().copied().zip(raw.chunks_exact(6)).collect();
    surface
        .iter()
        .map(|coord| {
            let values = rows
                .get(coord)
                .ok_or_else(|| io::Error::other("missing texture surface voxel"))?;
            if !values.iter().all(|v| v.is_finite()) {
                return Err(io::Error::other("non-finite texture decoder output"));
            }
            Ok(std::array::from_fn(|i| {
                (values[i] * 0.5 + 0.5).clamp(0., 1.)
            }))
        })
        .collect()
}

/// Returns [red, green, blue, metallic, roughness, alpha] in grid.levels[0] order.
pub(crate) fn decode(
    weights: &Path,
    grid: &Grid,
    latent: &[f32],
    device: &ConvDevice<'_>,
    project: impl FnMut(&Matrix<'_>, &[f32]) -> io::Result<Vec<f32>>,
) -> Result<Vec<[f32; 6]>, Box<dyn Error>> {
    let coarse = &grid.levels[4];
    if coarse.is_empty()
        || coarse.len().checked_mul(32) != Some(latent.len())
        || !latent.iter().all(|v| v.is_finite())
    {
        return Err(io::Error::other("invalid texture latent").into());
    }
    let (coords, raw) = ShapeDecoder::load(weights)?.decode_guided(
        latent,
        coarse,
        device,
        project,
        |stage, parents| subdivision(parents, &grid.levels[3 - stage]),
    )?;
    Ok(pbr(&grid.levels[0], &coords, &raw)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn guided_slots_and_pbr_follow_surface_order() {
        let parents = [[1, 0, 0], [0, 0, 0]];
        let surface = [[0, 0, 1], [3, 1, 0], [2, 0, 0]];
        let sub = subdivision(&parents, &surface).unwrap();
        assert_eq!(sub.gather_indices(), &[0, 3, 12]);
        let raw = [[-2.; 6], [-1., -0.5, 0., 0.5, 1., 2.], [0.; 6]];
        let values = pbr(&surface, sub.coords(), raw.as_flattened()).unwrap();
        assert_eq!(values[0], [0.5; 6]);
        assert_eq!(values[1], [0., 0.25, 0.5, 0.75, 1., 1.]);
        assert_eq!(values[2], [0.; 6]);
    }

    #[test]
    fn rejects_inconsistent_support_and_invalid_features() {
        let parent = [[0; 3]];
        assert!(subdivision(&parent, &[[2, 0, 0]]).is_err());
        assert!(subdivision(&parent, &[[0; 3]; 2]).is_err());
        assert!(subdivision(&parent, &[]).is_err());
        assert!(pbr(&parent, &parent, &[f32::NAN; 6]).is_err());
        assert!(pbr(&parent, &parent, &[0.; 5]).is_err());
    }

    #[test]
    #[ignore = "requires local TRELLIS texture decoder checkpoint"]
    fn decode_tiny_surface() -> io::Result<()> {
        let weights = std::path::PathBuf::from(
            std::env::var_os("TRELLIS_TEST_MODELS").expect("set the checkpoint directory"),
        )
        .join("tex_dec.gguf");
        let cpu = ConvDevice {
            gpu: None,
            budget: 0,
            cancel: &|| Ok(()),
        };
        let surface = [[1, 1, 0], [0, 0, 0]];
        let (coords, raw) = ShapeDecoder::load(weights)?.decode_guided(
            &[0.; 32],
            &[[0; 3]],
            &cpu,
            |m, x| m.project(x),
            |stage, parents| {
                let children: &[Coord] = if stage == 3 { &surface } else { &[[0; 3]] };
                subdivision(parents, children)
            },
        )?;
        let values = pbr(&surface, &coords, &raw)?;
        assert_ne!(values[0], values[1]);
        Ok(())
    }
}
