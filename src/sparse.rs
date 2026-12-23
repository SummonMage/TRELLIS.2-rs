//! Host-side sparse layouts shared by the shape stages. Matches trellis.cpp
//! v0.8.1 `src/sparse.cpp`: coordinates are unbatched XYZ and features are
//! contiguous per active row (`channel + channels * row`).

use std::collections::HashMap;
use std::io;
use std::ops::Range;

pub type Coord = [i32; 3];
pub const SUBM_TAPS: usize = 27;
pub const SUBDIV_CHILDREN: usize = 8;

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn size(rows: usize, channels: usize) -> io::Result<usize> {
    rows.checked_mul(channels)
        .ok_or_else(|| invalid("sparse tensor size overflow"))
}

fn check_features(features: &[f32], rows: usize, channels: usize) -> io::Result<()> {
    if channels == 0 || features.len() != size(rows, channels)? {
        return Err(invalid("incorrect sparse feature shape"));
    }
    Ok(())
}

fn coord_index(coords: &[Coord]) -> io::Result<HashMap<Coord, i32>> {
    i32::try_from(coords.len()).map_err(|_| invalid("too many sparse coordinates"))?;
    let mut index = HashMap::with_capacity(coords.len());
    for (row, &coord) in coords.iter().enumerate() {
        if index.insert(coord, row as i32).is_some() {
            return Err(invalid("duplicate sparse coordinate"));
        }
    }
    Ok(index)
}

/// Owned coordinate/feature rows. The constructor preserves row order and checks
/// the feature shape; topology builders additionally require unique coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseTensor {
    coords: Vec<Coord>,
    channels: usize,
    features: Vec<f32>,
}

impl SparseTensor {
    pub fn new(coords: Vec<Coord>, channels: usize, features: Vec<f32>) -> io::Result<Self> {
        check_features(&features, coords.len(), channels)?;
        Ok(Self {
            coords,
            channels,
            features,
        })
    }

    pub fn coords(&self) -> &[Coord] {
        &self.coords
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn features(&self) -> &[f32] {
        &self.features
    }

    pub fn into_parts(self) -> (Vec<Coord>, usize, Vec<f32>) {
        (self.coords, self.channels, self.features)
    }
}

/// 3x3x3 submanifold neighbors; the output topology is unchanged. Tap
/// `9*(dx+1) + 3*(dy+1) + dz+1` reads input at `output_xyz + [dx,dy,dz]`.
/// The table is tap-major (`tap * rows + row`), with missing entries set to
/// `rows`, the index of an extra all-zero input row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NeighborTable {
    rows: i32,
    indices: Vec<i32>,
}

impl NeighborTable {
    pub fn build(coords: &[Coord]) -> io::Result<Self> {
        let index = coord_index(coords)?;
        let rows = coords.len();
        let sentinel = rows as i32;
        let mut indices = vec![sentinel; size(SUBM_TAPS, rows)?];
        for tap in 0..SUBM_TAPS {
            let dx = (tap / 9) as i32 - 1;
            let dy = (tap / 3 % 3) as i32 - 1;
            let dz = (tap % 3) as i32 - 1;
            let tap_indices = &mut indices[tap * rows..(tap + 1) * rows];
            for (&[x, y, z], out) in coords.iter().zip(tap_indices) {
                if let (Some(x), Some(y), Some(z)) =
                    (x.checked_add(dx), y.checked_add(dy), z.checked_add(dz))
                    && let Some(&source) = index.get(&[x, y, z])
                {
                    *out = source;
                }
            }
        }
        Ok(Self {
            rows: sentinel,
            indices,
        })
    }

    pub fn rows(&self) -> usize {
        self.rows as usize
    }

    pub fn sentinel(&self) -> i32 {
        self.rows
    }

    pub fn indices(&self) -> &[i32] {
        &self.indices
    }

    /// Remap a contiguous output range to just the input rows it references.
    /// Like the reference streamed decoder, source rows are numbered by first
    /// occurrence in tap-major order. The local sentinel is `source_rows().len()`.
    pub fn compact(&self, rows: Range<usize>) -> io::Result<CompactNeighbors> {
        check_range(&rows, self.rows())?;
        let n = rows.len();
        let mut indices = vec![-1; size(SUBM_TAPS, n)?];
        let mut remap = HashMap::new();
        let mut sources = Vec::new();
        for tap in 0..SUBM_TAPS {
            let start = tap * self.rows() + rows.start;
            for (&global, local) in self.indices[start..start + n]
                .iter()
                .zip(&mut indices[tap * n..(tap + 1) * n])
            {
                if global == self.sentinel() {
                    continue;
                }
                *local = *remap.entry(global).or_insert_with(|| {
                    let local = sources.len() as i32;
                    sources.push(global);
                    local
                });
            }
        }
        let sentinel = sources.len() as i32;
        for index in &mut indices {
            if *index < 0 {
                *index = sentinel;
            }
        }
        Ok(CompactNeighbors {
            output_rows: rows,
            indices,
            sources,
            input_rows: self.rows(),
        })
    }
}

fn check_range(rows: &Range<usize>, total: usize) -> io::Result<()> {
    if rows.start > rows.end || rows.end > total {
        return Err(invalid("invalid sparse output row range"));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompactNeighbors {
    output_rows: Range<usize>,
    indices: Vec<i32>,
    sources: Vec<i32>,
    input_rows: usize,
}

impl CompactNeighbors {
    pub fn output_rows(&self) -> Range<usize> {
        self.output_rows.clone()
    }

    pub fn source_rows(&self) -> &[i32] {
        &self.sources
    }

    pub fn sentinel(&self) -> i32 {
        self.sources.len() as i32
    }

    pub fn indices(&self) -> &[i32] {
        &self.indices
    }

    /// Gather the compact input rows and append their all-zero sentinel.
    pub fn gather_padded(&self, input: &[f32], channels: usize) -> io::Result<Vec<f32>> {
        check_features(input, self.input_rows, channels)?;
        let mut out = Vec::with_capacity(size(self.sources.len() + 1, channels)?);
        for &row in &self.sources {
            let start = row as usize * channels;
            out.extend_from_slice(&input[start..start + channels]);
        }
        out.resize(out.len() + channels, 0.0);
        Ok(out)
    }
}

/// CPU reference convolution for finite features and F32 weights, with bias
/// added after summing all taps. The checkpoint kernel layout is flattened as
/// `((out_channel * 27 + tap) * in_channels + in_channel)`.
pub fn submanifold_conv3d(
    table: &NeighborTable,
    input: &[f32],
    in_channels: usize,
    weights: &[f32],
    bias: &[f32],
) -> io::Result<Vec<f32>> {
    submanifold_conv3d_range(table, 0..table.rows(), input, in_channels, weights, bias)
}

/// Same convolution for only the given output rows, preserving their order.
pub fn submanifold_conv3d_range(
    table: &NeighborTable,
    rows: Range<usize>,
    input: &[f32],
    in_channels: usize,
    weights: &[f32],
    bias: &[f32],
) -> io::Result<Vec<f32>> {
    check_range(&rows, table.rows())?;
    check_features(input, table.rows(), in_channels)?;
    let out_channels = bias.len();
    if out_channels == 0 || weights.len() != size(size(out_channels, SUBM_TAPS)?, in_channels)? {
        return Err(invalid("incorrect sparse convolution weight shape"));
    }
    let mut out = vec![0.0; size(rows.len(), out_channels)?];
    for tap in 0..SUBM_TAPS {
        for (row, output) in rows.clone().zip(out.chunks_exact_mut(out_channels)) {
            let source = table.indices[tap * table.rows() + row];
            if source == table.sentinel() {
                continue;
            }
            let start = source as usize * in_channels;
            let features = &input[start..start + in_channels];
            for (channel, value) in output.iter_mut().enumerate() {
                let start = (channel * SUBM_TAPS + tap) * in_channels;
                let mut dot = 0.0;
                for (&x, &w) in features.iter().zip(&weights[start..start + in_channels]) {
                    dot += x * w;
                }
                *value += dot;
            }
        }
    }
    for (value, &b) in out.iter_mut().zip(bias.iter().cycle()) {
        *value += b;
    }
    Ok(out)
}

/// Active children for one factor-2 channel-to-spatial stage. Mask values are
/// byte booleans in parent-major order; a reference guide enables any nonzero
/// byte. Child traversal is parent order, then ascending slot
/// `dx + 2*dy + 4*dz`, where `(dx,dy,dz)` are the low XYZ bits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Subdivision {
    mask: Vec<u8>,
    coords: Vec<Coord>,
    gather_indices: Vec<usize>,
    parent_offsets: Vec<usize>,
}

impl Subdivision {
    /// Strictly positive logits select children; zero (including negative zero)
    /// does not. Non-finite predictions are rejected, as in the reference.
    pub fn from_logits(parents: &[Coord], logits: &[f32]) -> io::Result<Self> {
        if logits.len() != size(parents.len(), SUBDIV_CHILDREN)? {
            return Err(invalid("incorrect subdivision logit shape"));
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite subdivision logit"));
        }
        let mask = logits.iter().map(|&v| u8::from(v > 0.0)).collect();
        Self::build(parents, mask)
    }

    pub fn from_mask(parents: &[Coord], mask: &[u8]) -> io::Result<Self> {
        if mask.len() != size(parents.len(), SUBDIV_CHILDREN)? {
            return Err(invalid("incorrect subdivision mask shape"));
        }
        Self::build(parents, mask.to_vec())
    }

    fn build(parents: &[Coord], mask: Vec<u8>) -> io::Result<Self> {
        // Unique parents and checked factor-2 arithmetic imply unique children.
        coord_index(parents)?;
        let children = mask.iter().filter(|&&on| on != 0).count();
        let mut coords = Vec::with_capacity(children);
        let mut gather_indices = Vec::with_capacity(children);
        let mut parent_offsets = Vec::with_capacity(parents.len() + 1);
        parent_offsets.push(0);
        for (row, &parent) in parents.iter().enumerate() {
            for slot in 0..SUBDIV_CHILDREN {
                let index = row * SUBDIV_CHILDREN + slot;
                if mask[index] == 0 {
                    continue;
                }
                let mut child = [0; 3];
                for axis in 0..3 {
                    let bit = ((slot >> axis) & 1) as i32;
                    child[axis] = parent[axis]
                        .checked_mul(2)
                        .and_then(|v| v.checked_add(bit))
                        .ok_or_else(|| invalid("subdivision coordinate overflow"))?;
                }
                coords.push(child);
                gather_indices.push(index);
            }
            parent_offsets.push(coords.len());
        }
        Ok(Self {
            mask,
            coords,
            gather_indices,
            parent_offsets,
        })
    }

    pub fn coords(&self) -> &[Coord] {
        &self.coords
    }

    pub fn mask(&self) -> &[u8] {
        &self.mask
    }

    /// Child rows of parent `i` are `offsets[i]..offsets[i+1]`.
    pub fn parent_offsets(&self) -> &[usize] {
        &self.parent_offsets
    }

    /// Source row of each child in an input reframed as `[parents * 8, width]`.
    pub fn gather_indices(&self) -> &[usize] {
        &self.gather_indices
    }

    /// Gather C2S activations (`conv1` has `8 * child_channels` outputs).
    /// Slots group consecutive channels, not every eighth channel.
    pub fn gather(&self, packed: &[f32], child_channels: usize) -> io::Result<Vec<f32>> {
        self.gather_repeated(packed, child_channels, 1)
    }

    /// Gather and repeat each selected scalar consecutively, as in the C2S
    /// residual: `child_channels = Cin / 8`, `repeat = Cout / child_channels`.
    pub fn gather_repeated(
        &self,
        packed: &[f32],
        child_channels: usize,
        repeat: usize,
    ) -> io::Result<Vec<f32>> {
        check_features(packed, self.mask.len(), child_channels)?;
        if repeat == 0 {
            return Err(invalid("subdivision channel repeat must be positive"));
        }
        let channels = size(child_channels, repeat)?;
        let mut out = Vec::with_capacity(size(self.coords.len(), channels)?);
        for &index in &self.gather_indices {
            let start = index * child_channels;
            let source = &packed[start..start + child_channels];
            if repeat == 1 {
                out.extend_from_slice(source);
            } else {
                for &value in source {
                    out.extend(std::iter::repeat_n(value, repeat));
                }
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neighbors_are_xyz_cross_correlation_with_tap_major_storage() {
        // Deliberately unsorted, with two different rows sharing the same x.
        let coords = [[4, 7, 2], [5, 7, 2], [4, 6, 2], [4, 7, 3]];
        let table = NeighborTable::build(&coords).unwrap();
        let mut expected = [4; 27 * 4];
        expected[4 * 4 + 3] = 0; // -z
        expected[5 * 4 + 3] = 1;
        expected[4 + 3] = 2;
        expected[10 * 4] = 2; // -y
        expected[9 * 4 + 1] = 2;
        expected[12 * 4 + 1] = 0; // -x
        expected[13 * 4..14 * 4].copy_from_slice(&[0, 1, 2, 3]); // center
        expected[14 * 4] = 1; // +x
        expected[16 * 4 + 2] = 0; // +y
        expected[17 * 4 + 2] = 1;
        expected[21 * 4 + 1] = 3;
        expected[22 * 4] = 3; // +z
        expected[25 * 4 + 2] = 3;
        let expected: Vec<_> = (0..27)
            .flat_map(|tap| {
                let swapped = (tap % 3) * 9 + (tap / 3 % 3) * 3 + tap / 9;
                expected[swapped * 4..(swapped + 1) * 4].iter().copied()
            })
            .collect();
        assert_eq!(table.indices(), expected);
        assert_eq!(table.sentinel(), 4);
    }

    #[test]
    fn compact_gather_uses_first_seen_rows_and_a_local_zero_sentinel() {
        let table = NeighborTable::build(&[[4, 7, 2], [5, 7, 2], [4, 6, 2], [4, 7, 3]]).unwrap();
        let local = table.compact(0..1).unwrap();
        assert_eq!(local.output_rows(), 0..1);
        assert_eq!(local.source_rows(), [2, 0, 3, 1]);
        let mut expected = [4; 27];
        for (index, tap) in [10, 13, 14, 22].into_iter().enumerate() {
            expected[tap] = index as i32;
        }
        assert_eq!(local.indices(), expected);
        assert_eq!(
            local
                .gather_padded(&[1., 2., 3., 4., 5., 6., 7., 8.], 2)
                .unwrap(),
            [5., 6., 1., 2., 7., 8., 3., 4., 0., 0.]
        );
        assert_eq!(table.compact(2..2).unwrap().sentinel(), 0);
        assert!(table.compact(0..5).is_err());
    }

    #[test]
    fn convolution_reads_checkpoint_kzyxc_and_adds_bias_after_taps() {
        let table = NeighborTable::build(&[[11, 0, 0], [10, 0, 0]]).unwrap();
        let mut weights = [0.0; 2 * 27 * 2];
        for (tap, w) in [(4, [2., 5.]), (13, [7., 11.]), (22, [13., 17.])] {
            weights[tap * 2..tap * 2 + 2].copy_from_slice(&w);
        }
        let out1 = 27 * 2 + 13 * 2;
        weights[out1..out1 + 2].copy_from_slice(&[19., 23.]);
        let input = [2., 3., 5., 7.];
        let bias = [29., 31.];
        assert_eq!(
            submanifold_conv3d(&table, &input, 2, &weights, &bias).unwrap(),
            [121., 138., 218., 287.]
        );
        assert_eq!(
            submanifold_conv3d_range(&table, 1..2, &input, 2, &weights, &bias).unwrap(),
            [218., 287.]
        );
        assert!(submanifold_conv3d(&table, &input, 2, &weights[1..], &bias).is_err());

        let mut weights = [0.0; 27];
        weights[13] = 1e20;
        weights[22] = -1e20;
        assert_eq!(
            submanifold_conv3d_range(&table, 1..2, &[1., 1.], 1, &weights, &[3.]).unwrap(),
            [3.]
        );
    }

    #[test]
    fn subdivision_order_threshold_gather_and_skip_match_the_reference() {
        let parents = [[8, -1, 4], [7, 0, 3], [0, 1, -2]];
        let mut logits = [-1.; 24];
        logits[0] = -0.0;
        logits[8] = 0.0;
        for index in [1, 2, 4, 7, 16, 22] {
            logits[index] = 1.;
        }
        let split = Subdivision::from_logits(&parents, &logits).unwrap();
        assert_eq!(
            split.coords(),
            [
                [17, -2, 8],
                [16, -1, 8],
                [16, -2, 9],
                [17, -1, 9],
                [0, 2, -4],
                [0, 3, -3],
            ]
        );
        assert_eq!(split.gather_indices(), [1, 2, 4, 7, 16, 22]);
        assert_eq!(split.parent_offsets(), [0, 4, 4, 6]);
        let input: Vec<_> = (0..48).map(|x| x as f32).collect();
        assert_eq!(
            split.gather(&input, 2).unwrap(),
            [2., 3., 4., 5., 8., 9., 14., 15., 32., 33., 44., 45.]
        );
        assert_eq!(
            split.gather_repeated(&input, 2, 2).unwrap(),
            [
                2., 2., 3., 3., 4., 4., 5., 5., 8., 8., 9., 9., 14., 14., 15., 15., 32., 32., 33.,
                33., 44., 44., 45., 45.,
            ]
        );
        let guide = Subdivision::from_mask(&parents, split.mask()).unwrap();
        assert_eq!(split, guide);
        let mut guide = split.mask().to_vec();
        guide[22] = 255;
        assert_eq!(
            Subdivision::from_mask(&parents, &guide).unwrap().coords(),
            split.coords()
        );
        assert!(split.gather(&input[..47], 2).is_err());
        assert!(split.gather_repeated(&input, 2, 0).is_err());
    }

    #[test]
    fn empty_sparse_rows_are_supported_and_bad_topologies_are_rejected() {
        let tensor = SparseTensor::new(vec![], 3, vec![]).unwrap();
        let table = NeighborTable::build(tensor.coords()).unwrap();
        assert!(table.indices().is_empty());
        assert!(
            submanifold_conv3d(&table, tensor.features(), 3, &[0.; 81], &[0.])
                .unwrap()
                .is_empty()
        );
        assert_eq!(
            Subdivision::from_mask(&[], &[]).unwrap().parent_offsets(),
            [0]
        );
        assert!(SparseTensor::new(vec![[0; 3]], 2, vec![0.]).is_err());
        assert!(NeighborTable::build(&[[1; 3], [1; 3]]).is_err());
        let edge = NeighborTable::build(&[[i32::MAX, 0, 0], [i32::MIN, 0, 0]]).unwrap();
        assert_eq!(&edge.indices()[12 * 2..15 * 2], [2, 2, 0, 1, 2, 2]);
        assert!(Subdivision::from_mask(&[[i32::MAX, 0, 0]], &[1; 8]).is_err());
        assert!(Subdivision::from_mask(&[[0; 3]], &[0; 7]).is_err());
        assert!(Subdivision::from_logits(&[[0; 3]], &[f32::NAN; 8]).is_err());
        assert!(
            Subdivision::from_mask(&[[0; 3]], &[0; 8])
                .unwrap()
                .gather(&[0.; 8], 1)
                .unwrap()
                .is_empty()
        );
    }
}
