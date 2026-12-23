# TRELLIS.2-rs

Work-in-progress native Rust port of TRELLIS.2. The experimental 512³ pipeline
targets untextured GLB geometry. It does not invoke Python, `trellis.cpp`, CUDA,
or any cloud service.

## Vulkan bring-up

`wgpu` runs the quantized projections on Vulkan. The Q4_0 shader uses FP32
accumulation and unpacks the half-precision scales from the packed bytes without
requiring shader FP16, subgroups, or a vendor-specific extension. Weights are
not expanded into an FP16 or FP32 GPU buffer. Candle runs DINOv3's patch
embedding and host tensor operations; Vulkan runs its projections and
attention through all 24 blocks. The Rust Euler sampler supports interval
guidance and the reference Q4 rescale guards.
The Vulkan attention kernel streams softmax blocks without allocating a
query-by-key score matrix.

| Target | Hardware validation |
| --- | --- |
| AMD RADV | Radeon RX 7900 XT: DINOv3, Q4_0 projections, attention, and timestep conditioning |
| NVIDIA Vulkan | Not yet tested |
| Intel Vulkan | Not yet tested |

The backend targets all three vendors through the same shader path. Automatic
software fallback is disabled. The masked mage image at 512² completed the
DINOv3 stage in 37.94 s in a debug build, with a sampled peak of 0.200 GiB
process-resident VRAM. This is not a measurement of the complete model.

## Test

Install a Vulkan loader and the GPU's Vulkan driver. The following commands use
the [tested Q4 GGUF revision][weights]:

```sh
cargo test --locked
cargo run --locked -- adapters
cargo test --locked --test vulkan -- --ignored --nocapture
cargo run --locked -- verify-q4 /path/to/ss_flow.gguf adaLN_modulation.1.weight
cargo run --locked -- encode-dino /path/to/dinov3.gguf masked.png features.f32le
TRELLIS_SS_FLOW=/path/to/ss_flow.gguf TRELLIS_DINO=/path/to/dinov3.gguf \
  cargo test --locked -- --ignored --nocapture
```

`encode-dino` takes a PNG with an existing alpha mask. It writes raw
little-endian F32 features in token-major order: `[1,1029,1024]` at 512²
(default), or `[1,4101,1024]` with `--size 1024`. It will not overwrite an
existing output.

To try the 512³ pipeline, put `dinov3.gguf`, `ss_flow.gguf`, `ss_dec.gguf`,
`shape_flow_512.gguf`, and `shape_dec.gguf` from the same Q4 revision in one
directory:

```sh
cargo run --release --locked -- generate-512 /path/to/models masked.png mesh.glb
```

The input needs an alpha mask. The default seed is 42; each flow uses 12 Euler
steps. The GLB contains raw dual-grid triangles without simplification, hole
filling, or textures.

Set `TRELLIS_ADAPTER` for hardware tests or pass `--adapter <index>` to
`verify-q4` to select a device from the adapter list.

The known-good end-to-end reference is
[`trellis.cpp` v0.8.1](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1). It
is not a build or runtime dependency. The 1024 geometry / 512 texture preset
and Studio integration are not implemented.

[weights]: https://huggingface.co/ilintar/trellis2-gguf/tree/b351a711f70feb136c98297c501a69b28586e594/q4
