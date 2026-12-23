struct Shape {
    blocks_per_row: u32,
    outputs: u32,
    batch: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> activations: array<f32>;
@group(0) @binding(2) var<storage, read_write> result: array<f32>;
@group(0) @binding(3) var<uniform> shape: Shape;

var<workgroup> partial: array<f32, 64>;

@compute @workgroup_size(64)
fn project(@builtin(workgroup_id) group: vec3<u32>,
           @builtin(local_invocation_index) lane: u32) {
    let blocks = shape.blocks_per_row;
    let weight_row = group.x * blocks;
    let input_row = group.y * blocks * 32u;
    var sum = 0.0;
    for (var item = lane; item < blocks * 16u; item += 64u) {
        let block = item / 16u;
        let in_block = item % 16u;
        // Blocks alternate between the lower and upper half of a u32.
        let base = (weight_row + block) * 18u;
        let scale_pair = unpack2x16float(weights[base / 4u]);
        let scale = scale_pair[(base % 4u) / 2u];
        let byte_offset = base + 2u + in_block;
        let packed = (weights[byte_offset / 4u] >> ((byte_offset % 4u) * 8u)) & 255u;
        let x = input_row + block * 32u + in_block;
        let lo = f32(i32(packed & 15u) - 8) * activations[x];
        let hi = f32(i32(packed >> 4u) - 8) * activations[x + 16u];
        sum += scale * (lo + hi);
    }
    partial[lane] = sum;
    workgroupBarrier();
    for (var stride = 32u; stride > 0u; stride /= 2u) {
        if lane < stride {
            partial[lane] += partial[lane + stride];
        }
        workgroupBarrier();
    }
    if lane == 0u {
        result[group.y * shape.outputs + group.x] = partial[0];
    }
}

// One workgroup produces 16 input rows x 32 output columns. Each K step
// expands only one Q4_0 block per column, and the tile reuses those weights
// across rows and each activation across columns. Shared tiles are K-major.
var<workgroup> tile_w: array<array<f32, 32>, 32>;
var<workgroup> tile_x: array<array<f32, 16>, 32>;

@compute @workgroup_size(64)
fn project_tiled(@builtin(workgroup_id) group: vec3<u32>,
                 @builtin(local_invocation_index) lane: u32) {
    let col_base = group.x * 32u;
    let row_base = group.y * 16u;
    let col_lane = lane % 8u;
    let row_lane = lane / 8u;
    let blocks = shape.blocks_per_row;
    var sum0 = vec4<f32>(0.0);
    var sum1 = vec4<f32>(0.0);

    for (var block = 0u; block < blocks; block++) {
        // Four lanes per output column read its four packed words. Compute
        // the scale independently rather than synchronizing a separate load.
        let pack = lane % 4u;
        for (var c = lane / 4u; c < 32u; c += 16u) {
            let col = col_base + c;
            var scale = 0.0;
            var packed = 0u;
            if col < shape.outputs {
                let base = (col * blocks + block) * 18u;
                let word = base / 4u;
                let pair = unpack2x16float(weights[word]);
                if (base & 2u) != 0u {
                    scale = pair.y;
                    packed = weights[word + 1u + pack];
                } else {
                    scale = pair.x;
                    packed = (weights[word + pack] >> 16u)
                           | (weights[word + pack + 1u] << 16u);
                }
            }
            for (var j = 0u; j < 4u; j++) {
                let k = pack * 4u + j;
                let byte = packed >> (j * 8u);
                tile_w[k][c] = scale * f32(i32(byte & 15u) - 8);
                tile_w[k + 16u][c] = scale * f32(i32((byte >> 4u) & 15u) - 8);
            }
        }
        for (var row = lane / 32u; row < 16u; row += 2u) {
            let k = lane % 32u;
            var x = 0.0;
            if row_base + row < shape.batch {
                x = activations[((row_base + row) * blocks + block) * 32u + k];
            }
            tile_x[k][row] = x;
        }
        workgroupBarrier();

        for (var k = 0u; k < 32u; k++) {
            let w = vec4<f32>(tile_w[k][col_lane], tile_w[k][col_lane + 8u],
                              tile_w[k][col_lane + 16u], tile_w[k][col_lane + 24u]);
            sum0 = fma(vec4<f32>(tile_x[k][row_lane]), w, sum0);
            sum1 = fma(vec4<f32>(tile_x[k][row_lane + 8u]), w, sum1);
        }
        workgroupBarrier();
    }

    let row0 = row_base + row_lane;
    let row1 = row0 + 8u;
    for (var i = 0u; i < 4u; i++) {
        let col = col_base + col_lane + 8u * i;
        if col < shape.outputs {
            if row0 < shape.batch {
                result[row0 * shape.outputs + col] = sum0[i];
            }
            if row1 < shape.batch {
                result[row1 * shape.outputs + col] = sum1[i];
            }
        }
    }
}
