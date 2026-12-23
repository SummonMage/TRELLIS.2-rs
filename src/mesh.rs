//! Geometry-only TRELLIS.2 dual-grid extraction and binary glTF export.
//!
//! This ports the raw triangulation and untextured GLB coordinate convention
//! from trellis.cpp v0.8.1. It does not do hole filling, remeshing, simplification,
//! UV generation, or material baking.

use std::{
    collections::HashMap,
    fs::File,
    io::{self, BufWriter, Write},
    path::Path,
};

const EDGE_NEIGHBORS: [[[i32; 3]; 3]; 3] = [
    [[0, 0, 1], [0, 1, 1], [0, 1, 0]], // x-edge
    [[1, 0, 0], [1, 0, 1], [0, 0, 1]], // y-edge
    [[0, 1, 0], [1, 1, 0], [1, 0, 0]], // z-edge
];

#[derive(Debug, Default)]
pub struct Mesh {
    /// World-space XYZ positions, in decoder voxel order.
    pub vertices: Vec<[f32; 3]>,
    /// Zero-based triangle indices, in trellis.cpp dual-grid winding.
    pub triangles: Vec<[u32; 3]>,
}

/// Triangulate shape-decoder output, using resolution 512 for the 512 model.
///
/// `feats7[7*i..7*i+7]` holds the three offset logits, three edge-intersection
/// logits, and one diagonal weight logit for `coords[i]`. Edges are emitted only
/// when their intersection logits are positive and all four voxels are present.
/// Coordinates must be unique, with each component in `0..resolution`.
pub fn dual_grid_to_mesh(coords: &[[i32; 3]], feats7: &[f32], resolution: u32) -> io::Result<Mesh> {
    let resolution = i32::try_from(resolution)
        .ok()
        .filter(|&value| value > 0)
        .ok_or_else(|| invalid("invalid dual-grid resolution"))?;
    if coords.len().checked_mul(7) != Some(feats7.len()) {
        return Err(invalid("dual-grid requires seven features per voxel"));
    }
    if u32::try_from(coords.len()).is_err() {
        return Err(invalid("too many dual-grid vertices for u32 indices"));
    }

    let scale = 1.0 / resolution as f32;
    let mut mesh = Mesh {
        vertices: Vec::with_capacity(coords.len()),
        triangles: Vec::new(),
    };
    let mut index = HashMap::with_capacity(coords.len());
    let mut weights = Vec::with_capacity(coords.len());
    for (i, (&coord, row)) in coords.iter().zip(feats7.as_chunks::<7>().0).enumerate() {
        if !coord.iter().all(|c| (0..resolution).contains(c)) {
            return Err(invalid("dual-grid coordinate outside its resolution"));
        }
        if index.insert(coord, i as u32).is_some() {
            return Err(invalid("duplicate dual-grid coordinate"));
        }
        if !row.iter().all(|v| v.is_finite()) {
            return Err(invalid("non-finite dual-grid feature"));
        }
        mesh.vertices.push(std::array::from_fn(|axis| {
            let offset = 2.0 / (1.0 + (-row[axis]).exp()) - 0.5;
            (coord[axis] as f32 + offset) * scale - 0.5
        }));
        let logit = row[6];
        weights.push(if logit > 20.0 {
            logit
        } else {
            logit.exp().ln_1p()
        });
    }

    for (i, (&[x, y, z], row)) in coords.iter().zip(feats7.as_chunks::<7>().0).enumerate() {
        for (axis, offsets) in EDGE_NEIGHBORS.iter().enumerate() {
            if row[3 + axis] <= 0.0 {
                continue;
            }
            let [Some(&q1), Some(&q2), Some(&q3)] =
                offsets.map(|[dx, dy, dz]| index.get(&[x + dx, y + dy, z + dz]))
            else {
                continue;
            };
            let q0 = i as u32;
            if weights[i] * weights[q2 as usize] > weights[q1 as usize] * weights[q3 as usize] {
                mesh.triangles.extend([[q0, q1, q2], [q0, q2, q3]]);
            } else {
                mesh.triangles.extend([[q0, q1, q3], [q3, q1, q2]]);
            }
        }
    }
    Ok(mesh)
}

/// Write an untextured GLB 2.0 with one indexed triangle primitive.
///
/// Like trellis.cpp, this maps positions `(x, y, z)` to `(x, z, -y)` without
/// changing triangle order. Meshes with no triangles cannot be exported.
pub fn write_glb(path: impl AsRef<Path>, mesh: &Mesh) -> io::Result<()> {
    let layout = GlbLayout::new(mesh)?;
    let mut out = BufWriter::new(File::create(path)?);
    layout.write(&mut out, mesh)?;
    out.flush()
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn gltf_position([x, y, z]: [f32; 3]) -> [f32; 3] {
    [x, z, -y]
}

struct GlbLayout {
    json: String,
    bin_len: u32,
    total_len: u32,
}

impl GlbLayout {
    fn new(mesh: &Mesh) -> io::Result<Self> {
        let vertex_count = mesh.vertices.len();
        if vertex_count == 0 || mesh.triangles.is_empty() {
            return Err(invalid("GLB needs at least one triangle"));
        }
        let too_large = || invalid("mesh exceeds the GLB 32-bit byte length limit");
        let chunk_size = |count: usize| {
            count
                .checked_mul(12)
                .and_then(|bytes| u32::try_from(bytes).ok())
                .ok_or_else(too_large)
        };
        let pos_len = chunk_size(vertex_count)?;
        let index_len = chunk_size(mesh.triangles.len())?;
        let index_count = index_len / 4;
        let bin_len = pos_len.checked_add(index_len).ok_or_else(too_large)?;
        if mesh
            .triangles
            .iter()
            .flatten()
            .any(|&index| index as usize >= vertex_count)
        {
            return Err(invalid("triangle index out of bounds"));
        }
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for &vertex in &mesh.vertices {
            for (axis, value) in gltf_position(vertex).into_iter().enumerate() {
                if !value.is_finite() {
                    return Err(invalid("GLB position must be finite"));
                }
                min[axis] = min[axis].min(value);
                max[axis] = max[axis].max(value);
            }
        }
        let [min_x, min_y, min_z] = min.map(f64::from);
        let [max_x, max_y, max_z] = max.map(f64::from);
        let mut json = format!(
            concat!(
                r#"{{"asset":{{"version":"2.0","generator":"TRELLIS.2-rs"}},"scene":0,"#,
                r#""scenes":[{{"nodes":[0]}}],"nodes":[{{"mesh":0}}],"#,
                r#""meshes":[{{"primitives":[{{"attributes":{{"POSITION":0}},"indices":1,"mode":4}}]}}],"#,
                r#""accessors":[{{"bufferView":0,"componentType":5126,"count":{vertex_count},"type":"VEC3","#,
                r#""min":[{min_x},{min_y},{min_z}],"max":[{max_x},{max_y},{max_z}]}}, "#,
                r#"{{"bufferView":1,"componentType":5125,"count":{index_count},"type":"SCALAR"}}],"#,
                r#""bufferViews":[{{"buffer":0,"byteLength":{pos_len},"target":34962}},"#,
                r#"{{"buffer":0,"byteOffset":{pos_len},"byteLength":{index_len},"target":34963}}],"#,
                r#""buffers":[{{"byteLength":{bin_len}}}]}}"#,
            ),
            vertex_count = vertex_count,
            min_x = min_x,
            min_y = min_y,
            min_z = min_z,
            max_x = max_x,
            max_y = max_y,
            max_z = max_z,
            index_count = index_count,
            pos_len = pos_len,
            index_len = index_len,
            bin_len = bin_len,
        );
        while json.len() % 4 != 0 {
            json.push(' ');
        }
        // Header (12 bytes) and two chunk headers (8 bytes each).
        let total_len = bin_len
            .checked_add(json.len() as u32 + 28)
            .ok_or_else(too_large)?;
        Ok(Self {
            json,
            bin_len,
            total_len,
        })
    }

    fn write(&self, out: &mut impl Write, mesh: &Mesh) -> io::Result<()> {
        out.write_all(b"glTF")?;
        out.write_all(&2u32.to_le_bytes())?;
        out.write_all(&self.total_len.to_le_bytes())?;
        out.write_all(&(self.json.len() as u32).to_le_bytes())?;
        out.write_all(b"JSON")?;
        out.write_all(self.json.as_bytes())?;
        out.write_all(&self.bin_len.to_le_bytes())?;
        out.write_all(b"BIN\0")?;
        for &vertex in &mesh.vertices {
            for value in gltf_position(vertex) {
                out.write_all(&value.to_le_bytes())?;
            }
        }
        for &index in mesh.triangles.iter().flatten() {
            out.write_all(&index.to_le_bytes())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vertex_offset_and_axis_winding_follow_the_reference() {
        // Shuffled relative to the quad order on all three axes. The three
        // quads have equal diagonal weights and take the reference tie split.
        let coords = [
            [13, 21, 35], // 0, base
            [13, 22, 35], // 1, +y
            [14, 21, 36], // 2, +x+z
            [13, 21, 36], // 3, +z
            [14, 22, 35], // 4, +x+y
            [13, 22, 36], // 5, +y+z
            [14, 21, 35], // 6, +x
        ];
        let mut features = [0.0; 49];
        features[..6].copy_from_slice(&[0.0, 3.0f32.ln(), -3.0f32.ln(), 1.0, 1.0, 1.0]);
        let mesh = dual_grid_to_mesh(&coords, &features, 512).unwrap();
        assert_eq!(mesh.vertices.len(), coords.len());
        assert_eq!(
            mesh.vertices[0],
            [13.5 / 512.0 - 0.5, 22.0 / 512.0 - 0.5, 35.0 / 512.0 - 0.5]
        );
        assert_eq!(
            mesh.triangles,
            [
                [0, 3, 1],
                [1, 3, 5],
                [0, 6, 3],
                [3, 6, 2],
                [0, 1, 6],
                [6, 1, 4]
            ]
        );
    }

    #[test]
    fn softplus_weight_selects_diagonal_and_incomplete_quads_are_skipped() {
        let coords = [[0, 0, 0], [0, 0, 1], [0, 1, 1], [0, 1, 0]];
        let mut features = [0.0; 28];
        features[3] = 0.01;
        features[4] = 1.0; // y quad is missing the +x neighbors
        features[6] = 1.0;
        features[13] = -2.0;
        features[20] = 1.0;
        features[27] = -2.0;
        // The raw products select the other diagonal; softplus selects q0-q2.
        let mesh = dual_grid_to_mesh(&coords, &features, 512).unwrap();
        assert_eq!(mesh.triangles, [[0, 1, 2], [0, 2, 3]]);
        features[3] = -0.01;
        assert!(
            dual_grid_to_mesh(&coords, &features, 512)
                .unwrap()
                .triangles
                .is_empty()
        );
    }

    #[test]
    fn malformed_grids_are_rejected() {
        assert!(dual_grid_to_mesh(&[[0; 3]], &[0.0; 6], 512).is_err());
        assert!(dual_grid_to_mesh(&[[0; 3]; 2], &[0.0; 14], 512).is_err());
        assert!(dual_grid_to_mesh(&[[512, 0, 0]], &[0.0; 7], 512).is_err());
        assert!(dual_grid_to_mesh(&[[0; 3]], &[f32::NAN; 7], 512).is_err());
        assert!(dual_grid_to_mesh(&[], &[], 0).is_err());
    }

    #[test]
    fn glb_positions_rotate_without_reordering_indices() {
        let mesh = Mesh {
            vertices: vec![[-0.25, 0.125, 0.0], [0.0, -0.5, 0.25], [0.5, 0.25, -0.125]],
            triangles: vec![[2, 0, 1]],
        };
        let layout = GlbLayout::new(&mesh).unwrap();
        let mut glb = Vec::new();
        layout.write(&mut glb, &mesh).unwrap();
        let word = |i| u32::from_le_bytes(glb[i..i + 4].try_into().unwrap());
        assert_eq!(&glb[..4], b"glTF");
        assert_eq!(word(4), 2);
        assert_eq!(word(8) as usize, glb.len());
        assert_eq!(&glb[16..20], b"JSON");
        assert_eq!(word(12) % 4, 0);
        let json_end = 20 + word(12) as usize;
        let json = std::str::from_utf8(&glb[20..json_end]).unwrap();
        assert!(json.contains(r#""attributes":{"POSITION":0},"indices":1,"mode":4"#));
        assert!(json.contains(r#""min":[-0.25,-0.125,-0.25],"max":[0.5,0.25,0.5]"#));
        assert!(json.contains(r#""byteOffset":36,"byteLength":12,"target":34963"#));
        assert_eq!(&glb[json_end + 4..json_end + 8], b"BIN\0");
        assert_eq!(word(json_end), 48);
        let start = json_end + 8;
        let positions: Vec<_> = (0..9)
            .map(|i| f32::from_bits(word(start + 4 * i)))
            .collect();
        assert_eq!(
            positions,
            [-0.25, 0.0, -0.125, 0.0, 0.25, 0.5, 0.5, -0.125, -0.25]
        );
        assert_eq!(
            [word(start + 36), word(start + 40), word(start + 44)],
            [2, 0, 1]
        );
    }

    #[test]
    fn invalid_meshes_cannot_produce_glbs() {
        let mut mesh = Mesh::default();
        assert!(GlbLayout::new(&mesh).is_err());
        mesh.vertices = vec![[0.0; 3]; 3];
        mesh.triangles.push([0, 1, 3]);
        assert!(GlbLayout::new(&mesh).is_err());
        mesh.triangles[0][2] = 2;
        mesh.vertices[2][0] = f32::INFINITY;
        assert!(GlbLayout::new(&mesh).is_err());
    }
}
