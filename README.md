# TRELLIS.2-rs

Work-in-progress native Rust port of TRELLIS.2. The experimental 512³ pipeline
targets untextured GLB geometry. It does not invoke Python, `trellis.cpp`, CUDA,
or any cloud service.

## Vulkan bring-up

Cargo fetches a pinned revision of [MAGE-Inference-rs](https://github.com/SummonMage/MAGE-Inference-rs).
It provides the shared Vulkan kernels,
weight readers, image preprocessing and noise generator.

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
| NVIDIA Vulkan | GeForce GTX 1080: end-to-end 512³ GLB generation, Vulkan tests, and checkpoint tests |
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
  TRELLIS_SHAPE_DEC=/path/to/shape_dec.gguf \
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
steps. The GLB contains dual-grid triangles; small pinholes are capped without
simplifying the mesh or adding textures.

`generate-512` runs the shared Rust generation pipeline. Use `--seed <u32>` or
`--steps <count>` to override the defaults and `--adapter <index>` to select a
Vulkan device. `--vram-mib <mib>` sets the application's GPU allocation budget
in MiB (default: 8192). It does not reserve VRAM or cap driver-reported usage.
Pass `--vram-mib 0` for CPU-only generation; no Vulkan adapter is opened.

For an untextured mesh targeting 2048³, use the same options with
`generate-2048`:

```sh
cargo run --release --locked -- generate-2048 /path/to/models masked.png mesh.glb
```

The cascade reuses the 512 shape stage, then uses 1024 image conditioning
and `shape_flow_1024.gguf` for the finer latent grid. If that grid reaches
49,152 unique shape tokens, the cascade tries smaller grids in steps of 128
down to 1024³, which can accept up to 65,535 tokens. Generation reports the
actual grid used.

### Verified 512³ generation

On Windows with a GeForce GTX 1080 (8 GB, NVIDIA driver 582.66), a release
build generated a chess pawn from a masked PNG using the [pinned Q4 weights][weights],
seed 42, and four Euler steps per flow:

```sh
cargo run --release --locked -- generate-512 models pawn-masked.png pawn.glb --seed 42 --steps 4 --adapter 0
```

The run took 17 min 10 s and exported a GLB with 648,897 vertices and
1,263,874 triangles. The exported positions were finite and the triangle
indices were in range. Blender 5.2 imported all 1,263,874 triangles. All 37
standard tests and all 7 opt-in Vulkan and checkpoint tests passed in release mode.

Set `TRELLIS_ADAPTER` for hardware tests or pass `--adapter <index>` to
`verify-q4` to select a device from the adapter list.

The known-good end-to-end reference is
[`trellis.cpp` v0.8.1](https://github.com/pwilkin/trellis.cpp/tree/v0.8.1). It
is not a build or runtime dependency. The CLI exports untextured meshes.

[weights]: https://huggingface.co/ilintar/trellis2-gguf/tree/b351a711f70feb136c98297c501a69b28586e594/q4
