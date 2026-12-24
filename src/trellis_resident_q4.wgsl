struct Dimensions {
    blocks: u32,
    outputs: u32,
    rows: u32,
    reserved: u32,
}

@group(0) @binding(0) var<storage, read> packed: array<u32>;
@group(0) @binding(1) var<storage, read> activations: array<f32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;

var<workgroup> weights: array<array<f32, 32>, 32>;
var<workgroup> inputs: array<array<f32, 32>, 32>;
override expanded: bool = false;

fn unpack(column: u32, base: u32, k: u32) -> f32 {
    let offset = (column * dims.blocks + base) * 18u;
    let halves = unpack2x16float(packed[offset / 4u]);
    let scale = select(halves.x, halves.y, offset % 4u == 2u);
    let byte = offset + 2u + k % 16u;
    let shift = (byte % 4u) * 8u + (k / 16u) * 4u;
    let quant = (packed[byte / 4u] >> shift) & 15u;
    return (f32(quant) - 8.0) * scale;
}

fn load_packed(column: u32, block: u32, group: u32, local_col: u32) {
    var scale = 0.0;
    var quants = 0u;
    if column < dims.outputs {
        let offset = (column * dims.blocks + block) * 18u;
        let word = (offset + 2u) / 4u + group;
        let halves = unpack2x16float(packed[offset / 4u]);
        if offset % 4u == 2u {
            scale = halves.y;
            quants = packed[word];
        } else {
            scale = halves.x;
            quants = (packed[word] >> 16u) | (packed[word + 1u] << 16u);
        }
    }
    for (var i = 0u; i < 4u; i++) {
        let k = group * 4u + i;
        let byte = quants >> (i * 8u);
        weights[k][local_col] = f32(i32(byte & 15u) - 8) * scale;
        weights[k + 16u][local_col] = f32(i32((byte >> 4u) & 15u) - 8) * scale;
    }
}

@compute @workgroup_size(64)
fn expand(@builtin(global_invocation_id) pos: vec3<u32>) {
    if pos.x < dims.blocks * 32u {
        output[pos.x * dims.outputs + pos.y] =
            unpack(pos.y, pos.x / 32u, pos.x % 32u);
    }
}

fn activation(row: u32, k: u32) -> f32 {
    if row < dims.rows {
        return activations[row * dims.blocks * 32u + k];
    }
    return 0.0;
}

@compute @workgroup_size(64)
fn project(@builtin(local_invocation_index) flat: u32,
           @builtin(workgroup_id) tile: vec3<u32>) {
    let row = flat / 8u;
    let col = flat % 8u;
    let height = select(16u, 32u, expanded);
    let row_base = tile.y * height;
    let col_base = tile.x * 32u;
    var even = vec4<f32>(0.0);
    var odd = vec4<f32>(0.0);
    var third = vec4<f32>(0.0);
    var fourth = vec4<f32>(0.0);
    for (var block = 0u; block < dims.blocks; block++) {
        if expanded {
            for (var i = flat; i < 1024u; i += 64u) {
                let c = col_base + i % 32u;
                var w = 0.0;
                if c < dims.outputs {
                    w = bitcast<f32>(packed[(block * 32u + i / 32u) * dims.outputs + c]);
                }
                weights[i / 32u][i % 32u] = w;
            }
        } else {
            for (var c = flat / 4u; c < 32u; c += 16u) {
                load_packed(col_base + c, block, flat % 4u, c);
            }
        }
        for (var r = flat / 32u; r < height; r += 2u) {
            let k = flat % 32u;
            inputs[k][r] = activation(row_base + r, block * 32u + k);
        }
        workgroupBarrier();
        for (var k = 0u; k < 32u; k++) {
            let w = vec4<f32>(weights[k][col], weights[k][col+8u],
                              weights[k][col+16u], weights[k][col+24u]);
            even = fma(vec4<f32>(inputs[k][row]), w, even);
            odd = fma(vec4<f32>(inputs[k][row+8u]), w, odd);
            if expanded {
                third = fma(vec4<f32>(inputs[k][row+16u]), w, third);
                fourth = fma(vec4<f32>(inputs[k][row+24u]), w, fourth);
            }
        }
        workgroupBarrier();
    }
    for (var i = 0u; i < 4u; i++) {
        let c = col_base + col + i * 8u;
        let r = row_base + row;
        if c < dims.outputs {
            if r < dims.rows {
                output[r * dims.outputs + c] = even[i];
            }
            if r + 8u < dims.rows {
                output[(r + 8u) * dims.outputs + c] = odd[i];
            }
            if expanded {
                if r + 16u < dims.rows {
                    output[(r + 16u) * dims.outputs + c] = third[i];
                }
                if r + 24u < dims.rows {
                    output[(r + 24u) * dims.outputs + c] = fourth[i];
                }
            }
        }
    }
}
