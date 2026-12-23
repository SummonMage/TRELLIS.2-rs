//! The MT19937 and polar normal sequence used by the Linux reference CLI.

pub(crate) struct Noise {
    state: [u32; 624],
    next: usize,
    saved: Option<f32>,
}

impl Noise {
    pub(crate) fn new(seed: u32) -> Self {
        let mut state = [0; 624];
        state[0] = seed;
        for i in 1..state.len() {
            let p = state[i - 1];
            state[i] = 1_812_433_253u32
                .wrapping_mul(p ^ (p >> 30))
                .wrapping_add(i as u32);
        }
        Self {
            state,
            next: 624,
            saved: None,
        }
    }

    fn uniform(&mut self) -> f32 {
        if self.next == 624 {
            for i in 0..624 {
                let bits =
                    (self.state[i] & 0x8000_0000) | (self.state[(i + 1) % 624] & 0x7fff_ffff);
                let feedback = if bits & 1 == 0 { 0 } else { 0x9908_b0df };
                self.state[i] = self.state[(i + 397) % 624] ^ (bits >> 1) ^ feedback;
            }
            self.next = 0;
        }
        let mut bits = self.state[self.next];
        self.next += 1;
        bits ^= bits >> 11;
        bits ^= (bits << 7) & 0x9d2c_5680;
        bits ^= (bits << 15) & 0xefc6_0000;
        bits ^= bits >> 18;
        // Conversion to F32 can round the largest 32-bit integers up to 1.
        (bits as f32 / 4_294_967_296.0).min(f32::from_bits(1.0f32.to_bits() - 1))
    }

    fn normal(&mut self) -> f32 {
        if let Some(x) = self.saved.take() {
            return x;
        }
        loop {
            let x = 2.0 * self.uniform() - 1.0;
            let y = 2.0 * self.uniform() - 1.0;
            let r = x * x + y * y;
            if r > 1.0 || r == 0.0 {
                continue;
            }
            let scale = (-2.0 * r.ln() / r).sqrt();
            self.saved = Some(x * scale);
            return y * scale;
        }
    }

    pub(crate) fn latent(&mut self, elements: usize) -> Vec<f32> {
        (0..elements).map(|_| self.normal()).collect()
    }

    pub(crate) fn skip(&mut self, elements: usize) {
        for _ in 0..elements {
            self.normal();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_libstdcxx_seed_42() {
        let mut noise = Noise::new(42);
        let first = noise.latent(3);
        let second = noise.latent(5);
        let expected = [
            0x3f9c67eb, 0xbf0457c3, 0x3f5ea076, 0x3f38a942, 0x3fcb55d0, 0x3fcf21bd, 0xbe3f9d9d,
            0xbf981a80,
        ];
        for (x, bits) in first.into_iter().chain(second).zip(expected) {
            assert!(
                x.to_bits().abs_diff(bits) <= 1,
                "{x} != {}",
                f32::from_bits(bits)
            );
        }
    }
}
