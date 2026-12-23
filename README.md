# TRELLIS.2-rs

Work-in-progress native Rust port of TRELLIS.2. This crate does **not** yet generate
a mesh. It does not invoke Python, `trellis.cpp`, CUDA, or any cloud service.

## Vulkan bring-up

`wgpu` runs the quantized projections on Vulkan. The Q4_0 shader uses FP32
accumulation and unpacks the half-precision scales from the packed bytes without
requiring shader FP16, subgroups, or a vendor-specific extension. Weights are
not expanded into an FP16 or FP32 GPU buffer. Candle runs the DINOv3 patch
embedding and host tensor operations for timestep conditioning. The Rust
Euler sampler supports interval guidance and the reference Q4 rescale guards.
The Vulkan attention kernel streams softmax blocks without allocating a
query-by-key score matrix.

| Target | Hardware validation |
| --- | --- |
| AMD RADV | Radeon RX 7900 XT: Q4_0 projections, streaming attention, and timestep conditioning |
| NVIDIA Vulkan | Not yet tested |
| Intel Vulkan | Not yet tested |

The backend targets all three vendors through the same shader path. Automatic
software fallback is disabled. A single projection is not a measurement of the
complete model's VRAM usage.

## Test

Install a Vulkan loader and the GPU's Vulkan driver. The following commands use
the [tested Q4 GGUF revision][weights]:

```sh
cargo test --locked
cargo run --locked -- adapters
cargo test --locked --test vulkan -- --ignored --nocapture
cargo run --locked -- verify-q4 /path/to/ss_flow.gguf adaLN_modulation.1.weight
TRELLIS_SS_FLOW=/path/to/ss_flow.gguf TRELLIS_DINO=/path/to/dinov3.gguf \
  cargo test --locked --test checkpoint -- --ignored --nocapture
```

Set `TRELLIS_ADAPTER` for hardware tests or pass `--adapter <index>` to
`verify-q4` to select a device from the adapter list.

The known-good end-to-end reference is
[`trellis.cpp` v0.8.1](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1). It
is not a build or runtime dependency. Before adding Studio integration, the
Rust runner needs to reproduce 512 geometry with the same masked input and
sampler, then reproduce the 1024 geometry / 512 texture preset and measure
its peak VRAM.

[weights]: https://huggingface.co/ilintar/trellis2-gguf/tree/b351a711f70feb136c98297c501a69b28586e594/q4
