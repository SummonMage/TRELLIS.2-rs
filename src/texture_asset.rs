//! Geometry I/O and CPU texture baking. All sampling stays in input mesh space.

use gltf::{Semantic, binary::Glb};
use image::{ImageEncoder, Rgb, RgbImage, Rgba, RgbaImage, codecs::png::PngEncoder};
use serde_json::json;
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

type Point = [f32; 3];
type Uv = [f32; 2];
type FaceUvs = [Uv; 3];

#[derive(Debug, Default)]
pub struct Mesh {
    pub vertices: Vec<[f32; 3]>,
    pub triangles: Vec<[usize; 3]>,
    // UV seams need not coincide with position seams. A missing UV set or a
    // degenerate chart requests a new atlas, not a sample at the origin.
    pub texcoords: Vec<FaceUvs>,
}

fn invalid(message: impl ToString) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, message.to_string())
}

impl Mesh {
    fn validate(&self) -> io::Result<()> {
        if self.triangles.is_empty() {
            return Err(invalid("mesh contains no triangles"));
        }
        if self.vertices.iter().flatten().any(|p| !p.is_finite()) {
            return Err(invalid("non-finite mesh position"));
        }
        if self.triangles.iter().flatten().any(|&i| i >= self.vertices.len()) {
            return Err(invalid("triangle index outside vertex array"));
        }
        Ok(())
    }
}

pub fn read_obj(path: &Path) -> io::Result<Mesh> {
    parse_obj(BufReader::new(File::open(path)?))
}

fn parse_obj(input: impl BufRead) -> io::Result<Mesh> {
    let mut mesh = Mesh::default();
    let mut uvs = Vec::new();
    let mut face = Vec::new();
    for (line_no, line) in input.lines().enumerate() {
        let line = line?;
        let mut words = line.split('#').next().unwrap().split_whitespace();
        let error = || invalid(format!("invalid OBJ data on line {}", line_no + 1));
        let number = |word: Option<&str>| {
            word.and_then(|s| s.parse::<f32>().ok())
                .filter(|x| x.is_finite())
                .ok_or_else(error)
        };
        let index = |s: &str, len: usize| -> io::Result<usize> {
            let i = s.parse::<isize>().map_err(|_| error())?;
            match i {
                1.. if i as usize <= len => Ok(i as usize - 1),
                ..=-1 => len.checked_add_signed(i).ok_or_else(error),
                _ => Err(error()),
            }
        };
        match words.next() {
            Some("v") => mesh.vertices.push([
                number(words.next())?,
                number(words.next())?,
                number(words.next())?,
            ]),
            Some("vt") => {
                let u = number(words.next())?;
                let v = number(words.next().or(Some("0")))?;
                uvs.push([u, 1.0 - v]); // OBJ has a bottom-left texture origin.
            }
            Some("f") => {
                face.clear();
                for word in words {
                    let mut parts = word.split('/');
                    let v = index(parts.next().unwrap(), mesh.vertices.len())?;
                    let uv = match parts.next() {
                        None | Some("") => None,
                        Some(s) => Some(uvs[index(s, uvs.len())?]),
                    };
                    face.push((v, uv));
                }
                if face.len() < 3 {
                    return Err(error());
                }
                for pair in face[1..].windows(2) {
                    let corners = [face[0], pair[0], pair[1]];
                    mesh.triangles.push(corners.map(|(v, _)| v));
                    mesh.texcoords.push(match corners.map(|(_, uv)| uv) {
                        [Some(a), Some(b), Some(c)] => [a, b, c],
                        _ => [[0.0; 2]; 3],
                    });
                }
            }
            _ => {}
        }
    }
    mesh.validate()?;
    Ok(mesh)
}

type Matrix = [[f32; 4]; 4];

fn transform(m: &Matrix, [x, y, z, w]: [f32; 4]) -> [f32; 4] {
    std::array::from_fn(|i| x * m[0][i] + y * m[1][i] + z * m[2][i] + w * m[3][i])
}

/// Flatten static triangle primitives in the default scene, including instances.
/// Geometry must be in the GLB binary chunk; no external resources are fetched.
pub fn read_glb(path: &Path) -> io::Result<Mesh> {
    parse_glb(&std::fs::read(path)?)
}

fn parse_glb(bytes: &[u8]) -> io::Result<Mesh> {
    if bytes.len() < 20 || u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize != bytes.len() {
        return Err(invalid("invalid GLB length"));
    }
    let glb = Glb::from_slice(bytes).map_err(invalid)?;
    let root: gltf::json::Root = serde_json::from_slice(&glb.json).map_err(invalid)?;
    // gltf 1.4's validation hook indexes POSITION before validating the index.
    let position = gltf::json::validation::Checked::Valid(Semantic::Positions);
    for p in root.meshes.iter().flat_map(|m| &m.primitives) {
        if p.attributes.get(&position).is_some_and(|i| i.value() >= root.accessors.len()) {
            return Err(invalid("invalid GLB POSITION accessor"));
        }
    }
    let doc = gltf::Document::from_json(root).map_err(invalid)?;
    let bin = glb.bin.as_deref().ok_or_else(|| invalid("no GLB binary chunk"))?;
    let identity = gltf::scene::Transform::Decomposed {
        translation: [0.0; 3],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
    }.matrix();
    let mut mesh = Mesh::default();
    if let Some(scene) = doc.default_scene().or_else(|| doc.scenes().next()) {
        let mut stack: Vec<_> = scene.nodes().map(|node| (node, identity)).collect();
        let mut visited = vec![false; doc.nodes().len()];
        while let Some((node, parent)) = stack.pop() {
            if std::mem::replace(&mut visited[node.index()], true) {
                return Err(invalid("repeated or cyclic GLB node"));
            }
            let world = node.transform().matrix().map(|column| transform(&parent, column));
            if let Some(model) = node.mesh() {
                append_model(&mut mesh, model, bin, &world)?;
            }
            stack.extend(node.children().map(|child| (child, world)));
        }
    } else {
        for model in doc.meshes() {
            append_model(&mut mesh, model, bin, &identity)?;
        }
    }
    mesh.validate()?;
    Ok(mesh)
}

// Check bounds and layout before handing an accessor to gltf's typed iterators.
fn check_accessor(a: &gltf::Accessor<'_>, bin: &[u8]) -> io::Result<()> {
    let view = a.view().ok_or_else(|| invalid("missing GLB buffer view"))?;
    let stride = view.stride().unwrap_or(a.size());
    if !matches!(view.buffer().source(), gltf::buffer::Source::Bin)
        || a.sparse().is_some()
        || a.count() == 0
        || stride < a.size()
        || view.offset().saturating_add(view.length()) > bin.len()
        || a.offset().saturating_add((a.count() - 1).saturating_mul(stride))
            .saturating_add(a.size()) > view.length()
    {
        return Err(invalid("unsupported or out-of-bounds GLB accessor"));
    }
    Ok(())
}

fn append_model(mesh: &mut Mesh, model: gltf::Mesh<'_>, bin: &[u8], world: &Matrix) -> io::Result<()> {
    use gltf::accessor::{DataType::*, Dimensions::*};
    for p in model.primitives() {
        if p.mode() != gltf::mesh::Mode::Triangles {
            return Err(invalid("expected GLB triangle primitives"));
        }
        let pos = p.get(&Semantic::Positions).ok_or_else(|| invalid("missing GLB positions"))?;
        check_accessor(&pos, bin)?;
        if (pos.data_type(), pos.dimensions()) != (F32, Vec3) {
            return Err(invalid("expected float VEC3 positions"));
        }
        let reader = p.reader(|_| Some(bin));
        let base = mesh.vertices.len();
        let positions = reader.read_positions().ok_or_else(|| invalid("invalid GLB positions"))?;
        mesh.vertices.extend(positions.map(|[x, y, z]| {
            let [x, y, z, _] = transform(world, [x, y, z, 1.0]);
            [x, y, z]
        }));
        let mut uvs = Vec::new();
        if let Some(uv) = p.get(&Semantic::TexCoords(0)) {
            check_accessor(&uv, bin)?;
            if uv.count() != pos.count() || !matches!((uv.data_type(), uv.dimensions()), (F32 | U8 | U16, Vec2)) {
                return Err(invalid("invalid GLB UV accessor"));
            }
            uvs.extend(reader.read_tex_coords(0).ok_or_else(|| invalid("invalid GLB UVs"))?.into_f32());
        }
        let mut indices: Box<dyn Iterator<Item = usize>> = if let Some(idx) = p.indices() {
            check_accessor(&idx, bin)?;
            if !matches!((idx.data_type(), idx.dimensions()), (U8 | U16 | U32, Scalar)) {
                return Err(invalid("invalid GLB index accessor"));
            }
            let values = reader.read_indices().ok_or_else(|| invalid("invalid GLB indices"))?;
            Box::new(values.into_u32().map(|v| v as usize))
        } else {
            Box::new(0..pos.count())
        };
        while let Some(a) = indices.next() {
            let (Some(b), Some(c)) = (indices.next(), indices.next()) else {
                return Err(invalid("incomplete GLB triangle"));
            };
            let face = [a, b, c];
            if face.iter().any(|&i| i >= pos.count()) {
                return Err(invalid("GLB index outside primitive"));
            }
            mesh.triangles.push(face.map(|i| base + i));
            mesh.texcoords.push(face.map(|i| uvs.get(i).copied().unwrap_or_default()));
        }
    }
    Ok(())
}

struct Maps {
    color: RgbaImage,
    material: RgbImage,
    transparent: bool,
}

impl Maps {
    fn new(side: u32) -> Self {
        Self {
            color: RgbaImage::new(side, side),
            material: RgbImage::new(side, side),
            transparent: false,
        }
    }

    fn put(&mut self, x: u32, y: u32, channels: [f32; 6]) {
        let [r, g, b, metal, rough, alpha] =
            channels.map(|v| (v.clamp(0.0, 1.0) * 255.0).round() as u8);
        self.color.put_pixel(x, y, Rgba([r, g, b, alpha]));
        // glTF packs roughness in G and metallic in B. Leave occlusion white.
        self.material.put_pixel(x, y, Rgb([255, rough, metal]));
        self.transparent |= alpha < 255;
    }
}

fn interpolate([a, b, c]: [Point; 3], [u, v, w]: Point) -> Point {
    std::array::from_fn(|i| a[i] * u + b[i] * v + c[i] * w)
}

fn edge(a: Uv, b: Uv, p: Uv) -> f32 {
    (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
}

/// Rasterize a supplied UV set. Overlapping, tiled or subpixel charts cannot
/// reliably represent distinct 3D samples, so request a fresh atlas instead.
fn bake_uvs(mesh: &Mesh, side: u32, sample: &impl Fn(Point) -> [f32; 6]) -> Option<Maps> {
    if mesh.texcoords.len() != mesh.triangles.len()
        || mesh.texcoords.iter().flatten().flatten().any(|v| !(0.0..=1.0).contains(v))
        || mesh.texcoords.iter().any(|&[a,b,c]| edge(a,b,c) == 0.0)
    {
        return None;
    }
    let mut maps = Maps::new(side);
    let mut covered = vec![false; (side * side) as usize];
    let mut budget = 16 * (side as usize).pow(2);
    for (&ids, &uv) in mesh.triangles.iter().zip(&mesh.texcoords) {
        let points = ids.map(|i| mesh.vertices[i]);
        let [a, b, c] = uv.map(|p| p.map(|t| t * side as f32));
        let area = edge(a, b, c);
        let bounds = |i: usize| {
            let start = a[i].min(b[i]).min(c[i]).floor() as u32;
            let end = a[i].max(b[i]).max(c[i]).ceil() as u32;
            start..end
        };
        let (xs, ys) = (bounds(0), bounds(1));
        budget = budget.checked_sub(xs.len() * ys.len())?;
        let mut hit = false;
        for y in ys {
            for x in xs.clone() {
                let p = [x as f32 + 0.5, y as f32 + 0.5];
                let weights = [edge(b,c,p), edge(c,a,p), edge(a,b,p)].map(|s| s / area);
                if weights.iter().any(|&w| w < 0.0) {
                    continue;
                }
                let slot = &mut covered[(y * side + x) as usize];
                if *slot && weights.iter().all(|&w| w > 1e-5) {
                    return None;
                }
                *slot = true;
                hit = true;
                maps.put(x, y, sample(interpolate(points, weights)));
            }
        }
        if !hit {
            return None;
        }
    }
    // Extend border colors by one texel for bilinear filtering. Use the original
    // coverage mask rather than alpha; transparent samples are valid too.
    for y in 0..side {
        for x in 0..side {
            if covered[(y * side + x) as usize] {
                continue;
            }
            'near: for j in y.saturating_sub(1)..=(y + 1).min(side - 1) {
                for i in x.saturating_sub(1)..=(x + 1).min(side - 1) {
                    if covered[(j * side + i) as usize] {
                        maps.color.put_pixel(x, y, *maps.color.get_pixel(i, j));
                        maps.material.put_pixel(x, y, *maps.material.get_pixel(i, j));
                        break 'near;
                    }
                }
            }
        }
    }
    Some(maps)
}

/// One right triangle per square. Its corners sit at texel centers, and we
/// extend edge samples into the unused half to prevent filtering across seams.
fn bake_atlas(mesh: &Mesh, resolution: u32, sample: &impl Fn(Point) -> [f32; 6]) -> io::Result<(Vec<FaceUvs>, Maps)> {
    let cols = (mesh.triangles.len() as f64).sqrt().ceil() as u32;
    let tile = (resolution / cols).clamp(2, 1024);
    let side = tile * cols;
    if side > 4096 {
        return Err(invalid("too many triangles for 4096px atlas"));
    }
    let mut maps = Maps::new(side);
    let mut uvs = Vec::with_capacity(mesh.triangles.len());
    let last = tile - 1;
    for (i, ids) in mesh.triangles.iter().enumerate() {
        let points = ids.map(|v| mesh.vertices[v]);
        let left = i as u32 % cols * tile;
        let top = i as u32 / cols * tile;
        let uv = |x, y| {
            [(left + x) as f32 + 0.5, (top + y) as f32 + 0.5].map(|v| v / side as f32)
        };
        uvs.push([uv(0, 0), uv(last, 0), uv(0, last)]);
        for y in 0..tile {
            for x in 0..tile {
                let scale = (x + y).max(last) as f32;
                let weights = [last.saturating_sub(x + y) as f32 / scale, x as f32 / scale, y as f32 / scale];
                maps.put(left + x, top + y, sample(interpolate(points, weights)));
            }
        }
    }
    Ok((uvs, maps))
}

/// Bake RGBA and metallic/roughness PNGs into a self-contained GLB.
pub fn write_glb(path: &Path, mesh: &Mesh, sample: impl Fn([f32; 3]) -> [f32; 6]) -> io::Result<()> {
    let model = bake(mesh, 2048, sample)?;
    model.to_writer(File::create(path)?).map_err(io::Error::other)
}

fn bake(mesh: &Mesh, resolution: u32, sample: impl Fn(Point) -> [f32; 6]) -> io::Result<Glb<'static>> {
    mesh.validate()?;
    let generated;
    let (uvs, maps) = match bake_uvs(mesh, resolution, &sample) {
        Some(maps) => (&mesh.texcoords, maps),
        None => {
            let (atlas, maps) = bake_atlas(mesh, resolution, &sample)?;
            generated = atlas;
            (&generated, maps)
        }
    };

    // Non-indexed geometry allows independent UVs on both sides of each seam.
    let count = mesh.triangles.len() * 3;
    let mut bin = Vec::with_capacity(count * 20);
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for (ids, face) in mesh.triangles.iter().zip(uvs) {
        for (&i, &uv) in ids.iter().zip(face) {
            let p = mesh.vertices[i];
            for axis in 0..3 {
                min[axis] = min[axis].min(p[axis]);
                max[axis] = max[axis].max(p[axis]);
            }
            for v in p.into_iter().chain(uv) {
                bin.extend_from_slice(&v.to_le_bytes());
            }
        }
    }
    let mut views = vec![json!({
        "buffer":0, "byteLength":bin.len(), "byteStride":20, "target":34962
    })];
    let (width, height) = maps.color.dimensions();
    for (pixels, format) in [
        (maps.color.as_raw(), image::ExtendedColorType::Rgba8),
        (maps.material.as_raw(), image::ExtendedColorType::Rgb8),
    ] {
        bin.resize(bin.len().next_multiple_of(4), 0);
        let offset = bin.len();
        PngEncoder::new(&mut bin)
            .write_image(pixels, width, height, format)
            .map_err(io::Error::other)?;
        views.push(json!({"buffer":0, "byteOffset":offset, "byteLength":bin.len()-offset}));
    }
    let doc = json!({
        "asset":{"version":"2.0", "generator":"TRELLIS.2-rs"},
        "scene":0, "scenes":[{"nodes":[0]}], "nodes":[{"mesh":0}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0, "TEXCOORD_0":1}, "material":0}]}],
        "accessors":[
            {"bufferView":0, "componentType":5126, "type":"VEC3", "count":count, "min":min, "max":max},
            {"bufferView":0, "byteOffset":12, "componentType":5126, "type":"VEC2", "count":count}
        ],
        "materials":[{
            "doubleSided":true, "alphaMode":if maps.transparent {"BLEND"} else {"OPAQUE"},
            "pbrMetallicRoughness":{"baseColorTexture":{"index":0}, "metallicRoughnessTexture":{"index":1}}
        }],
        "textures":[{"sampler":0,"source":0},{"sampler":0,"source":1}],
        "samplers":[{"magFilter":9729,"minFilter":9729,"wrapS":33071,"wrapT":33071}],
        "images":[{"bufferView":1,"mimeType":"image/png"},{"bufferView":2,"mimeType":"image/png"}],
        "bufferViews":views,
        "buffers":[{"byteLength":bin.len()}]
    });
    let json = serde_json::to_vec(&doc)?;
    let length = 28 + json.len().next_multiple_of(4) + bin.len().next_multiple_of(4);
    Ok(Glb {
        header: gltf::binary::Header {
            magic: *b"glTF",
            version: 2,
            length: length.try_into().map_err(|_| invalid("GLB exceeds 4 GiB"))?,
        },
        json: json.into(),
        bin: Some(bin.into()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const TRIANGLE: &str = "v 2 -1 4\nv 3 -1 4\nv 2 0 4\nf 1 2 3";

    #[test]
    fn obj_polygons_relative_indices_and_corner_uvs() {
        let obj = b"v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n\
                    vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\n\
                    f -4/-4/1 -3/-3/1 -2/-2/1 -1/-1/1 # quad\n\
                    f 1/2 2/3 3/4";
        let m = parse_obj(&obj[..]).unwrap();
        assert_eq!(m.triangles, [[0, 1, 2], [0, 2, 3], [0, 1, 2]]);
        assert_eq!(m.texcoords[0], [[0., 1.], [1., 1.], [1., 0.]]);
        assert_eq!(m.texcoords[2][0], [1., 1.]);
    }

    #[test]
    fn malformed_geometry_is_an_error() {
        for line in ["f 0 2 3", "f -4 1 2", "f 1 2 4", "f 1 2", "f 1/1 2 3", "v NaN 2 3"] {
            let obj = format!("{TRIANGLE}\n{line}");
            assert_eq!(parse_obj(obj.as_bytes()).unwrap_err().kind(), io::ErrorKind::InvalidData);
        }
        assert!(parse_glb(b"glTF").is_err());
        let mut mesh = parse_obj(TRIANGLE.as_bytes()).unwrap();
        mesh.triangles[0][1] = 9;
        assert!(bake(&mesh, 8, |_| panic!("invalid mesh reached sampler")).is_err());
    }

    #[test]
    fn uv_rasterization_interpolates_positions_and_detects_overlap() {
        let mut mesh = parse_obj(TRIANGLE.as_bytes()).unwrap();
        let uv = [[0., 0.], [1., 0.], [0., 1.]];
        mesh.texcoords[0] = uv;
        let sample = |[x, y, _]: Point| [x - 2.0, y + 1.0, 0., 0., 1., 1.];
        let maps = bake_uvs(&mesh, 4, &sample).unwrap();
        assert_eq!(maps.color.get_pixel(1, 0).0, [96, 32, 0, 255]);
        assert!(!maps.transparent);
        mesh.triangles.push([0, 1, 2]);
        mesh.texcoords.push(uv);
        assert!(bake_uvs(&mesh, 4, &sample).is_none());
        let (atlas, _) = bake_atlas(&mesh, 4, &sample).unwrap();
        assert_ne!(atlas[0], atlas[1]);
    }

    #[test]
    fn no_uv_round_trip_bakes_rgba_and_packed_pbr_in_input_space() {
        let mesh = parse_obj(TRIANGLE.as_bytes()).unwrap();
        let glb = bake(&mesh, 8, |[x, y, z]| [x - 2., y + 1., z, 0.25, 0.75, 0.5]).unwrap();
        let bytes = glb.to_vec().unwrap();
        let out = parse_glb(&bytes).unwrap();
        assert_eq!(out.vertices, mesh.vertices);
        assert_eq!(out.triangles, mesh.triangles);
        assert_eq!(out.texcoords[0][0], [0.0625; 2]);

        let model = gltf::Gltf::from_slice(&bytes).unwrap();
        let material = model.materials().next().unwrap();
        assert_eq!(material.alpha_mode(), gltf::material::AlphaMode::Blend);
        let pbr = material.pbr_metallic_roughness();
        let png = |texture: gltf::texture::Info<'_>| {
            let gltf::image::Source::View { view, mime_type } = texture.texture().source().source() else {
                panic!("PNG not embedded");
            };
            assert_eq!(mime_type, "image/png");
            assert_eq!(view.offset() % 4, 0);
            let data = &model.blob.as_ref().unwrap()[view.offset()..][..view.length()];
            image::load_from_memory(data).unwrap()
        };
        let color = png(pbr.base_color_texture().unwrap()).to_rgba8();
        assert_eq!(color.get_pixel(0, 0).0, [0, 0, 255, 128]);
        assert_eq!(color.get_pixel(7, 0).0, [255, 0, 255, 128]);
        assert_eq!(color.get_pixel(0, 7).0, [0, 255, 255, 128]);
        let mr = png(pbr.metallic_roughness_texture().unwrap()).to_rgb8();
        assert_eq!(mr.get_pixel(3, 2).0, [255, 191, 64]);
    }

    #[test]
    fn indexed_glb_applies_world_transforms_and_checks_primitive_bounds() {
        let mesh = parse_obj(TRIANGLE.as_bytes()).unwrap();
        let mut glb = bake(&mesh, 4, |_| [1.; 6]).unwrap();
        let mut doc: serde_json::Value = serde_json::from_slice(&glb.json).unwrap();
        let bin = glb.bin.as_mut().unwrap().to_mut();
        bin.resize(bin.len().next_multiple_of(4), 0);
        let offset = bin.len();
        bin.extend_from_slice(&[2, 0, 1]);
        doc["buffers"][0]["byteLength"] = json!(bin.len());
        doc["bufferViews"].as_array_mut().unwrap().push(json!({
            "buffer":0, "byteOffset":offset, "byteLength":3
        }));
        doc["accessors"].as_array_mut().unwrap().push(json!({
            "bufferView":3, "componentType":5121, "count":3, "type":"SCALAR"
        }));
        doc["meshes"][0]["primitives"][0]["indices"] = json!(2);
        doc["nodes"] = json!([
            {"translation":[2,3,4], "children":[1]},
            {"scale":[2,2,2], "mesh":0}
        ]);
        glb.json = serde_json::to_vec(&doc).unwrap().into();
        let out = parse_glb(&glb.to_vec().unwrap()).unwrap();
        assert_eq!(out.triangles, [[2, 0, 1]]);
        assert_eq!(out.vertices[0], [6., 1., 12.]);
        glb.bin.as_mut().unwrap().to_mut()[offset] = 3;
        assert!(parse_glb(&glb.to_vec().unwrap()).is_err());
    }
}
