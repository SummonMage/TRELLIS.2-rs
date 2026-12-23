//! TRELLIS.2 flow-matching Euler sampler for one flattened latent at a time.
//!
//! See `docs/spec/03-samplers.md` and `src/flow_runner.cpp::sample_flow` in
//! [trellis.cpp v0.8.1](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1).

/// Which conditioning to supply to the model on a forward pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Conditioning {
    Positive,
    Negative,
}

/// Integrates a caller-provided initial latent from noise (`t = 1`) to clean
/// (`t = 0`). Dense and sparse stages both use this sampler: for sparse stages,
/// pass all voxel features and keep coordinates in the model callback.
///
/// Unlike the official Python implementation, this follows the default Q4
/// trellis.cpp v0.8.1 guards: a zero guided variance or non-finite rescale ratio
/// uses a ratio of `1`, other ratios are clamped to `[0.2, 5]`, and non-finite
/// velocities are set to `0` before the Euler update. The guards are always on;
/// there is no `TRELLIS_NOFIX` environment override.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FlowEulerGuidanceIntervalSampler {
    /// Minimum noise scale of the flow interpolant.
    pub sigma_min: f32,
    /// Number of Euler steps; zero leaves the latent unchanged.
    pub steps: usize,
    /// Positive time-warp factor; `1` gives a uniform schedule.
    pub rescale_t: f32,
    /// `1` is positive-only, `0` is negative-only, otherwise mix both.
    pub guidance_strength: f32,
    /// Positive values enable clean-estimate standard-deviation rescaling.
    pub guidance_rescale: f32,
    /// Inclusive `(lo, hi)` interval in warped time, not model time.
    pub guidance_interval: (f32, f32),
}

impl FlowEulerGuidanceIntervalSampler {
    /// Update `latent` in place. `forward` receives the current latent, model
    /// time (`1000 * t`), the conditioning branch, and an equally sized
    /// reusable output buffer. Write every output element with model velocity
    /// on success. Any model error stops sampling before updating that step.
    pub fn sample<E>(
        &self,
        latent: &mut [f32],
        forward: impl FnMut(&[f32], f32, Conditioning, &mut [f32]) -> Result<(), E>,
    ) -> Result<(), E> {
        self.sample_with_trace(latent, forward, |_, _, _| {})
    }

    /// Like [`Self::sample`], but call `trace(step, t_next, latent)` after each
    /// completed update. `step` is zero-based and `t_next` is warped, unscaled
    /// time. The sampler does not retain copies of the trace.
    pub fn sample_with_trace<E>(
        &self,
        latent: &mut [f32],
        mut forward: impl FnMut(&[f32], f32, Conditioning, &mut [f32]) -> Result<(), E>,
        mut trace: impl FnMut(usize, f32, &[f32]),
    ) -> Result<(), E> {
        if self.steps == 0 {
            return Ok(());
        }

        let mut velocity = vec![0.0; latent.len()];
        let mut positive = Vec::new();
        let mut t = warped_time(0, self.steps, self.rescale_t);
        let (lo, hi) = self.guidance_interval;
        for step in 0..self.steps {
            let t_next = warped_time(step + 1, self.steps, self.rescale_t);
            let model_time = 1000.0 * t;
            let strength = if lo <= t && t <= hi {
                self.guidance_strength
            } else {
                1.0
            };

            if strength == 1.0 {
                forward(latent, model_time, Conditioning::Positive, &mut velocity)?;
            } else if strength == 0.0 {
                forward(latent, model_time, Conditioning::Negative, &mut velocity)?;
            } else {
                // Allocate the second buffer only if the schedule needs both
                // passes. The negative output is replaced by the guided velocity.
                positive.resize(latent.len(), 0.0);
                forward(latent, model_time, Conditioning::Positive, &mut positive)?;
                forward(latent, model_time, Conditioning::Negative, &mut velocity)?;
                for (v, &pos) in velocity.iter_mut().zip(&positive) {
                    *v = strength * pos + (1.0 - strength) * *v;
                }
                if self.guidance_rescale > 0.0 {
                    rescale_guidance(
                        latent,
                        &mut positive,
                        &mut velocity,
                        t,
                        self.sigma_min,
                        self.guidance_rescale,
                    );
                }
            }

            let dt = t - t_next;
            for (x, &v) in latent.iter_mut().zip(&velocity) {
                let v = if v.is_finite() { v } else { 0.0 };
                *x -= dt * v;
            }
            trace(step, t_next, latent);
            t = t_next;
        }
        Ok(())
    }
}

fn warped_time(step: usize, steps: usize, rescale_t: f32) -> f32 {
    let t = 1.0 - step as f32 / steps as f32;
    rescale_t * t / (1.0 + (rescale_t - 1.0) * t)
}

fn rescale_guidance(
    latent: &[f32],
    positive: &mut [f32],
    guided: &mut [f32],
    t: f32,
    sigma_min: f32,
    amount: f32,
) {
    if latent.is_empty() {
        return;
    }

    let a = 1.0 - sigma_min;
    let b = sigma_min + a * t;
    let mut positive_sum = 0.0_f64;
    let mut guided_sum = 0.0_f64;
    // Reuse the two velocity buffers for the positive and guided x_0 estimates.
    for ((&x, pos), cfg) in latent
        .iter()
        .zip(positive.iter_mut())
        .zip(guided.iter_mut())
    {
        *pos = a * x - b * *pos;
        *cfg = a * x - b * *cfg;
        positive_sum += f64::from(*pos);
        guided_sum += f64::from(*cfg);
    }

    // One sample: reduce over all features (including every voxel for sparse
    // latents). Use f64 accumulators and sample std (N - 1) as in trellis.cpp.
    let n = latent.len() as f64;
    let positive_mean = positive_sum / n;
    let guided_mean = guided_sum / n;
    let mut positive_sq = 0.0;
    let mut guided_sq = 0.0;
    for (&pos, &cfg) in positive.iter().zip(guided.iter()) {
        let pos_delta = f64::from(pos) - positive_mean;
        let cfg_delta = f64::from(cfg) - guided_mean;
        positive_sq += pos_delta * pos_delta;
        guided_sq += cfg_delta * cfg_delta;
    }
    let ratio = if guided_sq > 0.0 {
        ((positive_sq / (n - 1.0)).sqrt() / (guided_sq / (n - 1.0)).sqrt()) as f32
    } else {
        1.0
    };
    let ratio = if ratio.is_finite() { ratio } else { 1.0 }.clamp(0.2, 5.0);

    for (&x, cfg) in latent.iter().zip(guided) {
        let rescaled = *cfg * ratio;
        let x0 = amount * rescaled + (1.0 - amount) * *cfg;
        *cfg = (a * x - x0) / b;
    }
}

#[cfg(test)]
mod tests {
    use super::{Conditioning, FlowEulerGuidanceIntervalSampler};
    use Conditioning::{Negative, Positive};

    fn sampler() -> FlowEulerGuidanceIntervalSampler {
        FlowEulerGuidanceIntervalSampler {
            sigma_min: 0.25,
            steps: 1,
            rescale_t: 1.0,
            guidance_strength: 2.0,
            guidance_rescale: 0.0,
            guidance_interval: (0.0, 1.0),
        }
    }

    fn close(actual: f32, expected: f32) {
        assert!((actual - expected).abs() < 1e-5, "{actual} != {expected}");
    }

    #[test]
    fn warped_schedule_gates_both_inclusive_endpoints_and_traces_updates() {
        let flow = FlowEulerGuidanceIntervalSampler {
            steps: 4,
            rescale_t: 2.0,
            guidance_interval: (2.0 / 3.0, 6.0 / 7.0),
            ..sampler()
        };
        let mut latent = [10.0];
        let mut calls = Vec::new();
        let mut trace = Vec::new();
        flow.sample_with_trace(
            &mut latent,
            |x, model_time, branch, v| {
                calls.push((model_time, branch, x[0]));
                v.fill(if branch == Positive { 2.0 } else { 1.0 });
                Ok::<_, ()>(())
            },
            |step, t, x| trace.push((step, t, x[0])),
        )
        .unwrap();

        let times = [1.0, 6.0 / 7.0, 2.0 / 3.0, 2.0 / 5.0, 0.0];
        let branches: [&[_]; 4] = [
            &[Positive],
            &[Positive, Negative],
            &[Positive, Negative],
            &[Positive],
        ];
        assert_eq!(calls.len(), 6);
        assert_eq!(trace.len(), 4);
        let mut expected = 10.0;
        let mut call_idx = 0;
        for (step, branches) in branches.into_iter().enumerate() {
            for &branch in branches {
                let (t_model, actual, x) = calls[call_idx];
                close(t_model / 1000.0, times[step]);
                assert_eq!(actual, branch);
                close(x, expected);
                call_idx += 1;
            }
            let velocity = if branches.len() == 1 { 2.0 } else { 3.0 };
            expected -= (times[step] - times[step + 1]) * velocity;
            let (trace_step, trace_t, trace_x) = trace[step];
            assert_eq!(trace_step, step);
            close(trace_t, times[step + 1]);
            close(trace_x, expected);
        }
        close(latent[0], expected);
    }

    #[test]
    fn zero_and_unit_guidance_use_only_the_requested_branch() {
        for (guidance_strength, expected_branch) in [(0.0, Negative), (1.0, Positive)] {
            let flow = FlowEulerGuidanceIntervalSampler {
                guidance_strength,
                guidance_rescale: 1.0,
                ..sampler()
            };
            let mut latent = [10.0, 20.0];
            let mut calls = 0;
            flow.sample(&mut latent, |_, _, branch, v| {
                assert_eq!(branch, expected_branch);
                calls += 1;
                v.copy_from_slice(&[1.0, 2.0]);
                Ok::<_, ()>(())
            })
            .unwrap();
            assert_eq!(calls, 1);
            assert_eq!(latent, [9.0, 18.0]);
        }
    }

    fn rescaled(
        mut latent: [f32; 2],
        positive: [f32; 2],
        negative: [f32; 2],
        guidance_rescale: f32,
    ) -> [f32; 2] {
        let flow = FlowEulerGuidanceIntervalSampler {
            guidance_rescale,
            ..sampler()
        };
        flow.sample(&mut latent, |_, _, branch, v| {
            v.copy_from_slice(if branch == Positive {
                &positive
            } else {
                &negative
            });
            Ok::<_, ()>(())
        })
        .unwrap();
        latent
    }

    #[test]
    fn rescale_blends_clean_estimates_using_their_std_ratio() {
        let result = rescaled([2.0, 4.0], [0.0, 1.0], [1.0, 0.0], 0.75);
        close(result[0], 1.75);
        close(result[1], 1.5);
    }

    #[test]
    fn rescale_uses_current_time_and_sigma_min_in_the_flow_interpolant() {
        let flow = FlowEulerGuidanceIntervalSampler {
            steps: 2,
            guidance_rescale: 0.75,
            guidance_interval: (0.5, 0.5),
            ..sampler()
        };
        let mut latent = [2.0, 4.0];
        flow.sample(&mut latent, |_, t, branch, v| {
            v.copy_from_slice(match (t, branch) {
                (1000.0, Positive) => &[0.0, 0.0],
                (500.0, Positive) => &[0.0, 1.0],
                (500.0, Negative) => &[1.0, 0.0],
                _ => panic!("unexpected model call at {t} with {branch:?}"),
            });
            Ok::<_, ()>(())
        })
        .unwrap();
        // At t = 0.5, b = 0.625. The clean-estimate std ratio is 7/3,
        // giving a blended clean estimate of [4.25, 3.5].
        close(latent[0], 4.2);
        close(latent[1], 4.4);
    }

    #[test]
    fn q4_rescale_guard_clamps_both_tails_and_handles_zero_variance() {
        assert_eq!(
            rescaled([0.0; 2], [0.0, 100.0], [0.0, 199.0], 1.0),
            [0.0, -5.0]
        );
        assert_eq!(rescaled([0.0; 2], [0.0; 2], [0.0, -10.0], 1.0), [0.0, -2.0]);
        assert_eq!(
            rescaled([0.0; 2], [1.0, 2.0], [0.0, 2.0], 1.0),
            [-2.0, -2.0]
        );
    }

    #[test]
    fn q4_rescale_guard_defaults_non_finite_ratio_to_one() {
        let large = f32::MAX;
        // Positive x_0 overflows in the first element, while guided x_0
        // remains finite with nonzero variance. The ratio becomes NaN.
        assert_eq!(
            rescaled(
                [large, 0.0],
                [-0.375 * large, 1.0],
                [-0.75 * large, 1.0],
                1.0,
            ),
            [large, -1.0]
        );
    }

    #[test]
    fn q4_velocity_guard_drops_non_finite_elements() {
        let flow = FlowEulerGuidanceIntervalSampler {
            guidance_strength: 1.0,
            ..sampler()
        };
        let mut latent = [1.0, 2.0, 3.0, 4.0];
        flow.sample(&mut latent, |_, _, _, v| {
            v.copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0]);
            Ok::<_, ()>(())
        })
        .unwrap();
        assert_eq!(latent, [1.0, 2.0, 3.0, 3.0]);
    }

    #[test]
    fn model_error_leaves_the_failed_step_unapplied() {
        let mut latent = [10.0];
        let mut traced = false;
        let result = sampler().sample_with_trace(
            &mut latent,
            |_, _, branch, v| {
                v.fill(2.0);
                if branch == Negative {
                    Err("model failed")
                } else {
                    Ok(())
                }
            },
            |_, _, _| traced = true,
        );
        assert_eq!(result, Err("model failed"));
        assert_eq!(latent, [10.0]);
        assert!(!traced);
    }

    #[test]
    fn zero_steps_never_call_the_model() {
        let flow = FlowEulerGuidanceIntervalSampler {
            steps: 0,
            ..sampler()
        };
        let mut latent = [10.0];
        flow.sample::<()>(&mut latent, |_, _, _, _| panic!("unexpected model call"))
            .unwrap();
        assert_eq!(latent, [10.0]);
    }
}
