//! TRELLIS.2 texturing: mesh preprocessing and the o-voxel flexible dual grid.
//! Work in voxel units throughout; uniform scaling leaves the QEF minimizer
//! unchanged. Only cells incident to an intersected grid edge are active.

use std::array::from_fn;
use std::collections::HashMap;
use std::io::{self, ErrorKind};

const SIZE: i32 = 512;
type Point = [f64; 3];
type Coord = [i32; 3];

pub struct Grid {
    /// Surface cells in feature order, followed by the four encoder strides.
    /// The decoder must use exactly the same sparse support in reverse.
    pub levels: [Vec<Coord>; 5],
    /// Row-major FDG encoder input: local dual vertex, then x/y/z edge flags,
    /// with 0.5 subtracted from all six channels.
    pub features: Vec<f32>,
    center: Point,
    scale: f64,
}

impl Grid {
    /// Map a point in the *original* mesh frame to texture sampling coordinates.
    pub fn position(&self, original: [f32; 3]) -> [f32; 3] {
        let [x, y, z] = from_fn(|i| (f64::from(original[i]) - self.center[i]) * self.scale);
        [x, -z, y].map(|v| (v as f32 + 0.5) * SIZE as f32)
    }
}

fn sub(a: Point, b: Point) -> Point {
    from_fn(|i| a[i] - b[i])
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn cross(a: Point, b: Point) -> Point {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// Squared distances represented as xᵀAx − 2bᵀx, omitting constants.
#[derive(Default)]
struct Qef {
    a: [Point; 3],
    b: Point,
}

impl Qef {
    fn plane(n: Point, p: Point) -> Self {
        let d = dot(n, p);
        Self {
            a: n.map(|x| n.map(|y| x * y)),
            b: n.map(|x| x * d),
        }
    }

    fn add(&mut self, other: &Self) {
        for i in 0..3 {
            self.b[i] += other.b[i];
            for j in 0..3 {
                self.a[i][j] += other.a[i][j];
            }
        }
    }

    fn solve(&self, coord: Coord) -> Point {
        // The intersection-mean regularizer makes A positive definite. Shift
        // the origin to the cell before comparing constrained solutions.
        let a = self.a;
        let b = sub(self.b, a.map(|row| dot(row, coord.map(f64::from))));
        let cof = [cross(a[1], a[2]), cross(a[2], a[0]), cross(a[0], a[1])];
        let det = dot(a[0], cof[0]);
        let unconstrained = cof.map(|row| dot(row, b) / det);
        let inside = |p: Point| p.iter().all(|v| (0.0..=1.0).contains(v));
        if inside(unconstrained) {
            return unconstrained;
        }

        // Clamping the unconstrained solution is not optimal when the axes
        // are coupled. Minimize on all six faces and twelve closed edges;
        // clamping the 1D edge minima also covers the eight corners.
        let mut best = [0.0; 3];
        let mut cost = f64::INFINITY;
        let mut consider = |p: Point| {
            let value = dot(p, a.map(|row| dot(row, p))) - 2.0 * dot(p, b);
            if value < cost {
                cost = value;
                best = p;
            }
        };
        for k in 0..3 {
            let (i, j) = ((k + 1) % 3, (k + 2) % 3);
            for side in [0.0, 1.0] {
                let mut p = [0.0; 3];
                p[k] = side;
                let bi = b[i] - a[i][k] * side;
                let bj = b[j] - a[j][k] * side;
                p[i] = (bi * a[j][j] - bj * a[i][j]) / cof[k][k];
                p[j] = (bj * a[i][i] - bi * a[i][j]) / cof[k][k];
                if inside(p) {
                    consider(p);
                }
                for end in [0.0, 1.0] {
                    p[i] = end;
                    p[j] = ((bj - a[j][i] * end) / a[j][j]).clamp(0.0, 1.0);
                    consider(p);
                }
            }
        }
        best
    }
}

#[derive(Default)]
struct Cell {
    qef: Qef,
    sum: Point,
    hits: u32,
    flags: [bool; 3],
}

impl Cell {
    fn features(mut self, coord: Coord) -> [f32; 6] {
        // 0.01 * hits * ||x − mean(intersections)||².
        for i in 0..3 {
            self.qef.a[i][i] += 0.01 * f64::from(self.hits);
            self.qef.b[i] += 0.01 * self.sum[i];
        }
        let [x, y, z] = self.qef.solve(coord).map(|v| v as f32 - 0.5);
        let [ix, iy, iz] = self.flags.map(|v| if v { 0.5 } else { -0.5 });
        [x, y, z, ix, iy, iz]
    }
}

#[derive(Default)]
struct Cells {
    index: HashMap<Coord, usize>,
    coords: Vec<Coord>,
    data: Vec<Cell>,
}

impl Cells {
    fn get_mut(&mut self, coord: Coord) -> Option<&mut Cell> {
        self.index.get(&coord).map(|&i| &mut self.data[i])
    }

    fn intersect(&mut self, p: Point, axis: usize, plane: &Qef) {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        for du in [1, 0] {
            for dv in [1, 0] {
                let mut c = p.map(|x| x as i32);
                c[u] -= du;
                c[v] -= dv;
                let idx = self.index.entry(c).or_insert_with(|| {
                    self.coords.push(c);
                    self.data.push(Cell::default());
                    self.data.len() - 1
                });
                let cell = &mut self.data[*idx];
                cell.qef.add(plane);
                cell.hits += 1;
                for (sum, x) in cell.sum.iter_mut().zip(p) {
                    *sum += x;
                }
                // All four cells share this crossing, but only the cell at
                // the low corner of the projected quad owns its edge bit.
                cell.flags[axis] |= du == 1 && dv == 1;
            }
        }
    }

    fn scan(&mut self, mut t: [Point; 3], axis: usize, plane: &Qef) {
        let (u, v) = ((axis + 1) % 3, (axis + 2) % 3);
        t.sort_by(|a, b| a[v].total_cmp(&b[v]));
        let [lo, mid, hi] = t;
        // Each projected interval includes the high grid line but not the
        // low one. Shared triangle edges should not produce duplicate hits.
        for (start, end, a, b) in [(lo, mid, lo, hi), (mid, hi, hi, lo)] {
            for row in start[v] as i32 + 1..=end[v] as i32 {
                let y = f64::from(row);
                let span = |q: Point| {
                    let s = (y - a[v]) / (q[v] - a[v]);
                    [u, axis].map(|i| (1.0 - s) * a[i] + s * q[i])
                };
                let (mut left, mut right) = (span(mid), span(b));
                if left[0] > right[0] {
                    std::mem::swap(&mut left, &mut right);
                }
                for col in left[0] as i32 + 1..=right[0] as i32 {
                    let x = f64::from(col);
                    let s = (x - left[0]) / (right[0] - left[0]);
                    let mut p = [0.0; 3];
                    p[u] = x;
                    p[v] = y;
                    p[axis] = (1.0 - s) * left[1] + s * right[1];
                    self.intersect(p, axis, plane);
                }
            }
        }
    }

    /// Add one face constraint per overlapping *active* voxel, independent
    /// of the number of edge intersections found for this particular face.
    fn face(&mut self, t: [Point; 3], n: Point, plane: &Qef) {
        let lo = [0, 1, 2].map(|i| t[0][i].min(t[1][i]).min(t[2][i]) as i32);
        let hi = [0, 1, 2].map(|i| t[0][i].max(t[1][i]).max(t[2][i]) as i32);
        // Three projected edge half-spaces in each of XY, YZ and ZX. The
        // support of the unit cube expands each test from points to boxes.
        let mut tests = [([0.0; 3], 0.0); 9];
        for i in 0..3 {
            let edge = sub(t[(i + 1) % 3], t[i]);
            for axis in 0..3 {
                let mut unit = [0.0; 3];
                unit[axis] = if n[axis] < 0.0 { -1.0 } else { 1.0 };
                let h = cross(unit, edge);
                let support = h.iter().map(|v| v.max(0.0)).sum::<f64>();
                tests[3 * i + axis] = (h, dot(h, t[i]) - support);
            }
        }
        // Scan only a slab about the plane, not a potentially 512³ AABB.
        // On the dominant axis the plane varies by at most one cell from
        // the center of each projected unit square.
        let k = (0..3)
            .max_by(|&i, &j| n[i].abs().total_cmp(&n[j].abs()))
            .unwrap();
        let (u, v) = ((k + 1) % 3, (k + 2) % 3);
        let radius = n.iter().map(|x| x.abs()).sum::<f64>() * 0.5;
        let d = dot(n, t[0]);
        for x in lo[u]..=hi[u] {
            for y in lo[v]..=hi[v] {
                let mut c = [0; 3];
                c[u] = x;
                c[v] = y;
                let depth = (d - n[u] * (x as f64 + 0.5) - n[v] * (y as f64 + 0.5)) / n[k];
                let z = depth.floor() as i32;
                for layer in lo[k].max(z - 2)..=hi[k].min(z + 2) {
                    c[k] = layer;
                    let p = c.map(f64::from);
                    if (dot(n, p.map(|x| x + 0.5)) - d).abs() > radius + 1e-10 {
                        continue;
                    }
                    if tests.iter().any(|&(h, b)| dot(h, p) < b - 1e-10) {
                        continue;
                    }
                    if let Some(cell) = self.get_mut(c) {
                        cell.qef.add(plane);
                    }
                }
            }
        }
    }

    /// Traverse an open mesh edge by DDA, penalizing squared distance to
    /// its supporting line with the texturing pipeline's weight of 0.2.
    fn boundary(&mut self, a: Point, b: Point) {
        let delta = sub(b, a);
        let length = dot(delta, delta).sqrt();
        if length < 1e-6 * f64::from(SIZE) {
            return;
        }
        let dir = delta.map(|x| x / length);
        let matrix: [Point; 3] =
            from_fn(|i| from_fn(|j| 0.2 * (f64::from(i == j) - dir[i] * dir[j])));
        let line = Qef {
            a: matrix,
            b: matrix.map(|row| dot(row, a)),
        };
        let mut c = a.map(|x| x as i32);
        let step = dir.map(|x| if x > 0.0 { 1 } else { -1 });
        let stride = dir.map(|x| 1.0 / x.abs());
        let mut next: Point = from_fn(|i| {
            if dir[i] == 0.0 {
                return f64::INFINITY;
            }
            let border = c[i] + i32::from(step[i] > 0);
            (f64::from(border) - a[i]) / dir[i]
        });
        loop {
            if let Some(cell) = self.get_mut(c) {
                cell.qef.add(&line);
            }
            let mut k = if next[0] < next[1] { 0 } else { 1 };
            if next[2] <= next[k] {
                k = 2;
            }
            if next[k] > length {
                break;
            }
            c[k] += step[k];
            next[k] += stride[k];
        }
    }
}

pub fn voxelize(vertices: &[[f32; 3]], triangles: &[[usize; 3]]) -> io::Result<Grid> {
    let invalid = |msg| io::Error::new(ErrorKind::InvalidInput, msg);
    let mut lo = [f64::INFINITY; 3];
    let mut hi = [f64::NEG_INFINITY; 3];
    for p in vertices {
        for i in 0..3 {
            if !p[i].is_finite() {
                return Err(invalid("non-finite texture mesh vertex"));
            }
            lo[i] = lo[i].min(f64::from(p[i]));
            hi[i] = hi[i].max(f64::from(p[i]));
        }
    }
    let extent = sub(hi, lo).into_iter().fold(0.0, f64::max);
    if extent == 0.0 || triangles.is_empty() {
        return Err(invalid("empty or zero-extent texture mesh"));
    }
    if triangles.iter().flatten().any(|&i| i >= vertices.len()) {
        return Err(invalid("texture mesh triangle index out of bounds"));
    }
    let mut grid = Grid {
        levels: Default::default(),
        features: Vec::new(),
        center: from_fn(|i| (lo[i] + hi[i]) * 0.5),
        scale: 0.99999 / extent,
    };
    let points: Vec<Point> = vertices
        .iter()
        .map(|&p| grid.position(p).map(f64::from))
        .collect();
    let faces = || {
        triangles.iter().filter_map(|face| {
            let t = face.map(|i| points[i]);
            let n = cross(sub(t[1], t[0]), sub(t[2], t[1]));
            let len = dot(n, n).sqrt();
            (len > 0.0).then(|| (t, n.map(|x| x / len)))
        })
    };
    let mut cells = Cells::default();
    for (t, n) in faces() {
        let plane = Qef::plane(n, t[0]);
        for axis in 0..3 {
            cells.scan(t, axis, &plane);
        }
    }
    if cells.coords.is_empty() {
        return Err(invalid("texture mesh has no grid edge intersections"));
    }
    for (t, n) in faces() {
        cells.face(t, n, &Qef::plane(n, t[0]));
    }
    let mut edges = Vec::with_capacity(3 * triangles.len());
    for &[a, b, c] in triangles {
        for (i, j) in [(a, b), (b, c), (c, a)] {
            edges.push([i.min(j), i.max(j)]);
        }
    }
    edges.sort_unstable();
    for group in edges.chunk_by(|a, b| a == b) {
        if let &[[i, j]] = group {
            cells.boundary(points[i], points[j]);
        }
    }
    drop(edges);
    drop(cells.index);
    grid.levels[0] = cells.coords;
    grid.features.reserve(6 * grid.levels[0].len());
    for (&coord, cell) in grid.levels[0].iter().zip(cells.data) {
        grid.features.extend(cell.features(coord));
    }
    for i in 1..grid.levels.len() {
        let mut parents: Vec<_> = grid.levels[i - 1]
            .iter()
            .map(|coord| coord.map(|c| c.div_euclid(2)))
            .collect();
        parents.sort_unstable();
        parents.dedup();
        grid.levels[i] = parents;
    }
    Ok(grid)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn texturing_transform_and_open_sheet_features() {
        // Narrow sheet so this exercises the real 512 resolution cheaply.
        let h = 1.0 / 128.0;
        let vertices = [[4., 2., h], [6., 2., h], [6., 2., -h], [4., 2., -h]];
        let grid = voxelize(&vertices, &[[0, 1, 2], [0, 2, 3]]).unwrap();
        assert_eq!(grid.position([5., 2., 0.]), [256.; 3]);
        let [x, y, z] = grid.position([4., 2.5, h]);
        assert!((x - 0.00256).abs() < 1e-5);
        assert!((y - 254.00002).abs() < 1e-5);
        assert!((z - 383.99872).abs() < 1e-4);

        assert_eq!(grid.levels[0].len(), 512 * 4);
        assert_eq!(grid.levels[4].len(), 32 * 2);
        assert_eq!(grid.features.len(), 6 * grid.levels[0].len());
        let row = |c| {
            let i = grid.levels[0].iter().position(|&p| p == c).unwrap();
            &grid.features[6 * i..6 * i + 6]
        };
        assert_eq!(row([256, 256, 256]), &[0., 0., -0.5, -0.5, -0.5, 0.5]);
        assert_eq!(&row([511, 256, 256])[3..], &[-0.5; 3]);
        // The left boundary pulls against two unit-distance intersections.
        let expected = (0.2 * x + 0.02) / 0.22 - 0.5;
        assert!((row([0, 256, 256])[0] - expected).abs() < 1e-5);
    }

    #[test]
    fn one_crossing_marks_four_cells_but_only_one_edge() {
        for axis in 0..3 {
            let mut cells = Cells::default();
            let mut p = [42.; 3];
            p[axis] += 0.25;
            let mut n = [0.; 3];
            n[axis] = 1.;
            cells.intersect(p, axis, &Qef::plane(n, p));
            assert_eq!(cells.coords.len(), 4);
            for (i, cell) in cells.data.into_iter().enumerate() {
                let features = cell.features(cells.coords[i]);
                assert_eq!(features[axis], -0.25);
                assert_eq!(features[3 + axis], if i == 0 { 0.5 } else { -0.5 });
            }
        }
    }

    #[test]
    fn face_constraint_requires_plane_and_projected_triangle_overlap() {
        // z = x + 0.25. All three cells are in the triangle's bounding box,
        // but the second misses the plane and the third misses the triangle.
        let t = [[1.25, 1.25, 1.5], [4.25, 1.25, 4.5], [1.25, 4.25, 1.5]];
        let n = [-1., 0., 1.].map(|x| x / 2f64.sqrt());
        let plane = Qef::plane(n, t[0]);
        let mut cells = Cells::default();
        for c in [[2, 2, 2], [2, 2, 1], [4, 4, 4]] {
            cells.index.insert(c, cells.data.len());
            cells.data.push(Cell::default());
        }
        cells.face(t, n, &plane);
        assert_eq!(cells.data.len(), 3);
        assert_eq!(cells.data[0].qef.a, plane.a);
        assert_eq!(cells.data[1].qef.a, [[0.; 3]; 3]);
        assert_eq!(cells.data[2].qef.a, [[0.; 3]; 3]);
    }

    #[test]
    fn box_minimum_reoptimizes_free_axes() {
        let qef = Qef {
            a: [[2., 1., 0.], [1., 2., 0.], [0., 0., 1.]],
            b: [3., 2., 0.75],
        };
        assert_eq!(qef.solve([0; 3]), [1., 0.5, 0.75]);
        assert_eq!(qef.solve([0, 0, 1]), [1., 0.5, 0.]);
        assert_eq!(qef.solve([3; 3]), [0.; 3]);
    }

    #[test]
    fn rejects_unusable_meshes() {
        let v = [[0.; 3], [1.; 3], [2.; 3]];
        assert!(voxelize(&[], &[]).is_err());
        assert!(voxelize(&v, &[[0, 1, 3]]).is_err());
        assert!(voxelize(&v, &[[0, 1, 2]]).is_err());
        assert!(voxelize(&[[f32::NAN; 3]], &[[0; 3]]).is_err());
    }
}
