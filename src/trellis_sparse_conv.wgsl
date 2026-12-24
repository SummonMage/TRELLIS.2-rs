struct Dimensions {
    channels: u32,
    outputs: u32,
    rows: u32,
    channel_major: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> activations: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@group(0) @binding(4) var<storage, read> neighbors: array<u32>;
@group(0) @binding(5) var<storage, read_write> transposed: array<u32>;

// Transpose output-major GGUF weights without expanding their F16 bits.
var<workgroup> transpose_tile: array<array<u32, 17>, 8>;
var<workgroup> inputs: array<array<f32, 33>, 32>;
var<workgroup> kernel: array<array<f32, 32>, 32>;

@compute @workgroup_size(16, 8)
fn expand_conv(@builtin(local_invocation_id) local: vec3<u32>,
               @builtin(workgroup_id) tile: vec3<u32>) {
    let depth = dims.channels * 27u;
    let k = tile.x * 16u + local.x;
    let col = tile.y * 16u + local.y * 2u;
    var bits = 0u;
    if k < depth {
        let offset = select(k, (k % dims.channels) * 27u + k / dims.channels, dims.channel_major != 0u);
        let shift = (offset % 2u) * 16u;
        if col < dims.outputs {
            bits = (weights[(col * depth + offset) / 2u] >> shift) & 0xffffu;
        }
        if col + 1u < dims.outputs {
            bits |= ((weights[((col + 1u) * depth + offset) / 2u] >> shift) & 0xffffu) << 16u;
        }
    }
    transpose_tile[local.y][local.x] = bits;
    workgroupBarrier();
    let dst_local_k = local.y + (local.x / 8u) * 8u;
    let dst_k = tile.x * 16u + dst_local_k;
    let dst_pair = tile.y * 8u + local.x % 8u;
    let pairs = (dims.outputs + 1u) / 2u;
    if dst_k < depth && dst_pair < pairs {
        transposed[dst_k * pairs + dst_pair] = transpose_tile[local.x % 8u][dst_local_k];
    }
}

@compute @workgroup_size(64)
fn project_conv(@builtin(local_invocation_index) flat: u32,
                @builtin(workgroup_id) tile: vec3<u32>) {
    let row = flat / 8u;
    let col = flat % 8u;
    let row_base = tile.y * 32u;
    let col_base = tile.x * 32u;
    let pairs = (dims.outputs + 1u) / 2u;
    var a = vec4<f32>(0.0);
    var b = vec4<f32>(0.0);
    var c = vec4<f32>(0.0);
    var d = vec4<f32>(0.0);
    for (var tap = 0u; tap < 27u; tap++) {
        for (var block = 0u; block < dims.channels; block += 32u) {
            for (var i = flat; i < 512u; i += 64u) {
                let pair = col_base / 2u + i % 16u;
                let k = tap * dims.channels + block + i / 16u;
                var w = vec2<f32>(0.0);
                if block + i / 16u < dims.channels && pair < pairs {
                    w = unpack2x16float(weights[k * pairs + pair]);
                }
                kernel[i / 16u][(i % 16u) * 2u] = w.x;
                kernel[i / 16u][(i % 16u) * 2u + 1u] = w.y;
            }
            for (var r = flat / 32u; r < 32u; r += 2u) {
                let k = flat % 32u;
                var x = 0.0;
                if block + k < dims.channels && row_base + r < dims.rows {
                    let source = neighbors[(row_base + r) * 27u + tap];
                    if source != 0xffffffffu {
                        let i = source * dims.channels + block + k;
                        x = unpack2x16float(activations[i / 2u])[i % 2u];
                    }
                }
                inputs[k][r] = x;
            }
            workgroupBarrier();
            for (var k = 0u; k < 32u; k++) {
                let w = vec4<f32>(kernel[k][col], kernel[k][col+8u],
                                  kernel[k][col+16u], kernel[k][col+24u]);
                a = fma(vec4<f32>(inputs[k][row]), w, a);
                b = fma(vec4<f32>(inputs[k][row+8u]), w, b);
                c = fma(vec4<f32>(inputs[k][row+16u]), w, c);
                d = fma(vec4<f32>(inputs[k][row+24u]), w, d);
            }
            workgroupBarrier();
        }
    }
    for (var i = 0u; i < 4u; i++) {
        let column = col_base + col + i * 8u;
        let r = row_base + row;
        if column < dims.outputs {
            if r < dims.rows { output[r * dims.outputs + column] = a[i]; }
            if r + 8u < dims.rows { output[(r+8u) * dims.outputs + column] = b[i]; }
            if r + 16u < dims.rows { output[(r+16u) * dims.outputs + column] = c[i]; }
            if r + 24u < dims.rows { output[(r+24u) * dims.outputs + column] = d[i]; }
        }
    }
}
