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

var<workgroup> sums: array<f32, 64>;

// Small batches: dispatch one workgroup per (output column, input row).
// Each lane processes a byte's two quants together, applying their shared
// scale after summing the two products.
@compute @workgroup_size(64)
fn project(@builtin(local_invocation_index) flat: u32,
           @builtin(workgroup_id) cell: vec3<u32>) {
    let first_block = cell.x * dims.blocks;
    let row_base = cell.y * dims.blocks * 32u;
    var total = 0.0;
    for (var i = flat; i < dims.blocks * 16u; i += 64u) {
        let block = i / 16u;
        let pair = i % 16u;
        let offset = (first_block + block) * 18u;
        let halves = unpack2x16float(packed[offset / 4u]);
        let scale = halves[(offset & 2u) / 2u];
        let address = offset + 2u + pair;
        let byte = packed[address / 4u] >> ((address % 4u) * 8u);
        let k = row_base + block * 32u + pair;
        let lo = f32(i32(byte & 15u) - 8) * activations[k];
        let hi = f32(i32((byte >> 4u) & 15u) - 8) * activations[k + 16u];
        total += scale * (lo + hi);
    }

    sums[flat] = total;
    workgroupBarrier();
    for (var step = 32u; step != 0u; step >>= 1u) {
        if flat < step {
            sums[flat] += sums[flat + step];
        }
        workgroupBarrier();
    }
    if flat == 0u {
        output[cell.y * dims.outputs + cell.x] = sums[0];
    }
}

var<workgroup> weights: array<array<f32, 32>, 32>;
var<workgroup> inputs: array<array<f32, 16>, 32>;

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
        weights[k][local_col] = scale * f32(i32(byte & 15u) - 8);
        weights[k + 16u][local_col] = scale * f32(i32((byte >> 4u) & 15u) - 8);
    }
}

fn activation(row: u32, k: u32) -> f32 {
    if row < dims.rows {
        return activations[row * dims.blocks * 32u + k];
    }
    return 0.0;
}

// Larger batches: a workgroup covers 32 columns by 16 rows, with each
// invocation accumulating four columns for each of its two rows.
@compute @workgroup_size(64)
fn project_tiled(@builtin(local_invocation_index) flat: u32,
                 @builtin(workgroup_id) tile: vec3<u32>) {
    let row = flat / 8u;
    let col = flat % 8u;
    let row_base = tile.y * 16u;
    let col_base = tile.x * 32u;
    var even = vec4<f32>(0.0);
    var odd = vec4<f32>(0.0);
    for (var block = 0u; block < dims.blocks; block++) {
        for (var c = flat / 4u; c < 32u; c += 16u) {
            load_packed(col_base + c, block, flat % 4u, c);
        }
        for (var r = flat / 32u; r < 16u; r += 2u) {
            let k = flat % 32u;
            inputs[k][r] = activation(row_base + r, block * 32u + k);
        }
        workgroupBarrier();
        for (var k = 0u; k < 32u; k++) {
            let w = vec4<f32>(weights[k][col], weights[k][col + 8u],
                              weights[k][col + 16u], weights[k][col + 24u]);
            even = fma(vec4<f32>(inputs[k][row]), w, even);
            odd = fma(vec4<f32>(inputs[k][row + 8u]), w, odd);
        }
        workgroupBarrier();
    }
    let r = row_base + row;
    for (var i = 0u; i < 4u; i++) {
        let c = col_base + col + i * 8u;
        if c < dims.outputs {
            if r < dims.rows {
                output[r * dims.outputs + c] = even[i];
            }
            if r + 8u < dims.rows {
                output[(r + 8u) * dims.outputs + c] = odd[i];
            }
        }
    }
}
