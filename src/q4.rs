//! GGML Q4_0: 32 weights per 18-byte block, with a shared binary16 scale.

use std::io;

pub const BLOCK_WIDTH: usize = 32;
pub const BLOCK_BYTES: usize = 18;

pub struct Matrix<'a> {
    bytes: &'a [u8],
    inputs: usize,
    outputs: usize,
}

impl<'a> Matrix<'a> {
    pub fn new(bytes: &'a [u8], inputs: usize, outputs: usize) -> io::Result<Self> {
        if inputs == 0
            || outputs == 0
            || !inputs.is_multiple_of(BLOCK_WIDTH)
            || (inputs / BLOCK_WIDTH)
                .checked_mul(BLOCK_BYTES)
                .and_then(|stride| stride.checked_mul(outputs))
                != Some(bytes.len())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid Q4_0 matrix dimensions or byte length",
            ));
        }
        Ok(Self {
            bytes,
            inputs,
            outputs,
        })
    }

    pub fn inputs(&self) -> usize {
        self.inputs
    }

    pub fn outputs(&self) -> usize {
        self.outputs
    }

    pub fn bytes(&self) -> &'a [u8] {
        self.bytes
    }

    pub fn batch_size(&self, activations: &[f32]) -> io::Result<usize> {
        let batch = activations.len() / self.inputs;
        if batch == 0 || !activations.len().is_multiple_of(self.inputs) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "activations must have shape [nonzero batch, inputs]",
            ));
        }
        Ok(batch)
    }

    /// Scalar reference, with f64 accumulation to assess GPU accumulation error.
    pub fn project(&self, activations: &[f32]) -> io::Result<Vec<f32>> {
        let batch = self.batch_size(activations)?;
        let len = batch
            .checked_mul(self.outputs)
            .ok_or_else(|| io::Error::other("projection output length overflow"))?;
        let mut output = Vec::new();
        output.try_reserve_exact(len).map_err(io::Error::other)?;
        for x in activations.chunks_exact(self.inputs) {
            for row in self.bytes.chunks_exact(self.bytes.len() / self.outputs) {
                let mut dot = 0.0f64;
                for (q, x) in row
                    .as_chunks::<BLOCK_BYTES>()
                    .0
                    .iter()
                    .zip(x.as_chunks::<BLOCK_WIDTH>().0)
                {
                    let d = half::f16::from_le_bytes([q[0], q[1]]).to_f64();
                    for i in 0..16 {
                        dot += d * f64::from(i32::from(q[2 + i] & 15) - 8) * f64::from(x[i]);
                        dot += d * f64::from(i32::from(q[2 + i] >> 4) - 8) * f64::from(x[i + 16]);
                    }
                }
                output.push(dot as f32);
            }
        }
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scale_sign_nibble_order_and_batches() {
        let mut bytes = [0x1b; BLOCK_BYTES * 2];
        bytes[..2].copy_from_slice(&half::f16::from_f32(-0.5).to_le_bytes());
        bytes[BLOCK_BYTES..BLOCK_BYTES + 2]
            .copy_from_slice(&half::f16::from_f32(2.0).to_le_bytes());
        let mut activations = [0.0; 64];
        activations[3] = 2.0;
        activations[32 + 16 + 3] = 1.0;
        let matrix = Matrix::new(&bytes, 32, 2).unwrap();
        assert_eq!(
            matrix.project(&activations).unwrap(),
            [-3.0, 12.0, 3.5, -14.0]
        );
    }

    #[test]
    fn rejects_mismatched_shape() {
        assert!(Matrix::new(&[0; 18], 31, 1).is_err());
        assert!(Matrix::new(&[0; 18], 32, 2).is_err());
        let m = Matrix::new(&[0; 18], 32, 1).unwrap();
        assert!(m.project(&[]).is_err());
        assert!(m.project(&[0.0; 33]).is_err());
    }
}
