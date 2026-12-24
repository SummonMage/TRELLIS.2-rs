// The TRELLIS reference closes loops below 0.03 in its unit-width model space
// before remeshing. We only patch simple, consistently wound, tiny rims here:
// the raw decoder also emits non-manifold edges, which are not safe to bridge.
const MAX_PERIMETER: f64 = 0.03;
const MAX_RIM_EDGES: usize = 32;
const NONE: u32 = u32::MAX;

#[derive(Clone, Copy)]
struct RimVertex {
    next: u32,
    opposite: u32,
    incoming: u8,
    visited: bool,
}

pub(crate) fn close_pinholes(vertices: &mut Vec<[f32; 3]>, triangles: &mut Vec<[u32; 3]>) -> usize {
    let mut edges = Vec::with_capacity(triangles.len() * 3);
    for &[a, b, c] in triangles.iter() {
        // Store the reverse of the incident face winding for the cap.
        edges.extend([[b, a, c], [c, b, a], [a, c, b]]);
    }
    let edge_key = |&[a, b, _]: &[u32; 3]| (a.min(b), a.max(b));
    edges.sort_unstable_by_key(edge_key);

    let mut rim = vec![
        RimVertex {
            next: NONE,
            opposite: NONE,
            incoming: 0,
            visited: false,
        };
        vertices.len()
    ];
    for run in edges.chunk_by(|a, b| edge_key(a) == edge_key(b)) {
        if let [[from, to, opposite]] = *run {
            let end = &mut rim[to as usize];
            end.incoming = end.incoming.saturating_add(1);
            let start = &mut rim[from as usize];
            if start.opposite == NONE {
                start.next = to;
                start.opposite = opposite;
            } else {
                start.next = NONE;
            }
        }
    }
    drop(edges);

    let mut closed = 0;
    let mut ring = Vec::with_capacity(MAX_RIM_EDGES);
    for start in 0..rim.len() as u32 {
        ring.clear();
        let mut id = start;
        loop {
            let entry = &mut rim[id as usize];
            if entry.visited || entry.incoming != 1 || entry.next == NONE {
                break;
            }
            entry.visited = true;
            if ring.len() <= MAX_RIM_EDGES {
                ring.push(id);
            }
            id = entry.next;
        }
        if id != start
            || !(3..=MAX_RIM_EDGES).contains(&ring.len())
            // Do not double up a lone face or a patch bounded by the same rim.
            || ring.iter().all(|&a| ring.contains(&rim[a as usize].opposite))
        {
            continue;
        }
        let Some(center) = cap_center(vertices, &ring) else {
            continue;
        };
        if ring.len() == 3 {
            triangles.push([ring[0], ring[1], ring[2]]);
        } else {
            let Ok(center_index) = u32::try_from(vertices.len()) else {
                break;
            };
            vertices.push(center);
            triangles.extend(
                (0..ring.len()).map(|i| [ring[i], ring[(i + 1) % ring.len()], center_index]),
            );
        }
        closed += 1;
    }
    closed
}

fn cap_center(vertices: &[[f32; 3]], rim: &[u32]) -> Option<[f32; 3]> {
    let point = |a: u32| vertices[a as usize].map(f64::from);
    let mut center = [0.; 3];
    let pairs = || (0..rim.len()).map(|i| (point(rim[i]), point(rim[(i + 1) % rim.len()])));
    let mut perimeter = 0.;
    for (a, b) in pairs() {
        perimeter += (0..3).map(|i| (b[i] - a[i]).powi(2)).sum::<f64>().sqrt();
        for i in 0..3 {
            center[i] += a[i];
        }
    }
    if !perimeter.is_finite() || perimeter >= MAX_PERIMETER {
        return None;
    }
    // Test the actual f32 point to be emitted. Reject folded or zero-area fans
    // (including concave rings whose centroid lies outside the fan's kernel).
    let center = center.map(|v| (v / rim.len() as f64) as f32);
    let exact = center.map(f64::from);
    let normal = |(a, b): ([f64; 3], [f64; 3])| {
        [1, 2, 0].map(|i| {
            let j = (i + 1) % 3;
            (a[i] - exact[i]) * (b[j] - exact[j]) - (a[j] - exact[j]) * (b[i] - exact[i])
        })
    };
    let dot = |a: [f64; 3], b: [f64; 3]| (0..3).map(|i| a[i] * b[i]).sum::<f64>();
    let mut sum = [0.; 3];
    for n in pairs().map(normal) {
        for i in 0..3 {
            sum[i] += n[i];
        }
    }
    let axis = sum.map(|v| v / dot(sum, sum).sqrt());
    let mut sweep = 0.;
    for (a, b) in pairs() {
        let cross = dot(axis, normal((a, b)));
        if !cross.is_finite() || cross <= 0. {
            return None;
        }
        let a = std::array::from_fn(|i| a[i] - exact[i]);
        let b = std::array::from_fn(|i| b[i] - exact[i]);
        let projected_dot = dot(a, b) - dot(a, axis) * dot(b, axis);
        sweep += cross.atan2(projected_dot);
    }
    // Each projected fan angle is positive. A simple ring winds once around
    // the center; a star can pass the normal test but wind twice or more.
    ((sweep - std::f64::consts::TAU).abs() < 1e-6).then_some(center)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square_cone(scale: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        (
            vec![
                [0., 0., 0.],
                [scale, 0., 0.],
                [scale, scale, 0.],
                [0., scale, 0.],
                [scale / 2., scale / 2., scale],
            ],
            vec![[0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]],
        )
    }

    #[test]
    fn winds_small_cap_against_rim_and_preserves_existing_faces() {
        let (mut vertices, mut faces) = square_cone(0.005);
        let original = faces.clone();
        assert_eq!(close_pinholes(&mut vertices, &mut faces), 1);
        assert_eq!(&faces[..4], &original);
        assert_eq!(&faces[4..], &[[0, 3, 5], [3, 2, 5], [2, 1, 5], [1, 0, 5]]);
        assert_eq!(vertices[5], [0.0025, 0.0025, 0.]);
        assert_eq!(close_pinholes(&mut vertices, &mut faces), 0);
    }

    #[test]
    fn triangular_hole_needs_no_center_vertex() {
        let (mut vertices, _) = square_cone(0.005);
        let mut faces = vec![[0, 1, 4], [1, 2, 4], [2, 0, 4]];
        assert_eq!(close_pinholes(&mut vertices, &mut faces), 1);
        assert_eq!(faces[3], [0, 2, 1]);
        assert_eq!(vertices.len(), 5);
    }

    fn unchanged(mut vertices: Vec<[f32; 3]>, mut faces: Vec<[u32; 3]>) {
        let original = (vertices.clone(), faces.clone());
        assert_eq!(close_pinholes(&mut vertices, &mut faces), 0);
        assert_eq!((vertices, faces), original);
    }

    #[test]
    fn preserves_large_openings_and_open_sheets() {
        let (vertices, faces) = square_cone(0.01);
        unchanged(vertices, faces);
        let (vertices, _) = square_cone(0.005);
        unchanged(vertices, vec![[0, 1, 2], [0, 2, 3]]);
    }

    #[test]
    fn leaves_branching_and_inconsistently_wound_rims_alone() {
        let (mut vertices, mut faces) = square_cone(0.005);
        faces[1].swap(0, 1);
        unchanged(vertices.clone(), faces);
        let (_, mut faces) = square_cone(0.005);
        vertices.extend([[0.004, 0.005, -0.002], [0.002, 0.001, -0.001]]);
        faces.push([0, 5, 6]);
        unchanged(vertices, faces);
    }

    #[test]
    fn rejects_folded_fans() {
        let (mut vertices, faces) = square_cone(0.005);
        vertices.swap(1, 2);
        unchanged(vertices, faces);
    }

    #[test]
    fn rejects_self_intersecting_rims_with_consistent_fan_normals() {
        let mut vertices = (0..5)
            .map(|i| {
                let angle = i as f32 * std::f32::consts::TAU / 5.;
                [0.002 * angle.cos(), 0.002 * angle.sin(), 0.]
            })
            .collect::<Vec<_>>();
        vertices.push([0., 0., 0.002]);
        unchanged(vertices, (0..5).map(|i| [i, (i + 2) % 5, 5]).collect());
    }
}
