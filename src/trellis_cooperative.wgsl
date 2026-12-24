enable f16;
enable wgpu_cooperative_matrix;

struct Dimensions {
    first: u32,
    outputs: u32,
    third: u32,
    reserved: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(0) var<storage, read> half_weights: array<f16>;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@group(0) @binding(4) var<storage, read> neighbors: array<u32>;
@group(0) @binding(5) var<storage, read_write> expanded_weights: array<u32>;

override expanded: bool = false;
var<workgroup> lhs: array<f16, 256>;
var<workgroup> rhs: array<f16, 256>;
var<workgroup> result: array<f32, 256>;

fn multiply(acc: coop_mat16x16<f32, C>) -> coop_mat16x16<f32, C> {
    let a = coopLoadT<coop_mat16x16<f16, A>>(&lhs[0], 16u);
    let b = coopLoadT<coop_mat16x16<f16, B>>(&rhs[0], 16u);
    return coopMultiplyAdd(a, b, acc);
}

fn write_result(lane: u32, tile: vec3<u32>, acc: coop_mat16x16<f32, C>, rows: u32) {
    coopStoreT(acc, &result[0], 16u);
    workgroupBarrier();
    for (var i = lane; i < 256u; i += 64u) {
        let row = tile.y * 16u + i / 16u;
        let col = tile.x * 16u + i % 16u;
        if row < rows && col < dims.outputs {
            output[row * dims.outputs + col] = result[i];
        }
    }
}

fn q4(k: u32, col: u32) -> f32 {
    let offset = (col * dims.first + k / 32u) * 18u;
    let scales = unpack2x16float(weights[offset / 4u]);
    let scale = scales[(offset % 4u) / 2u];
    let byte = offset + 2u + k % 16u;
    let shift = (byte % 4u) * 8u + ((k % 32u) / 16u) * 4u;
    let q = (weights[byte / 4u] >> shift) & 15u;
    return scale * f32(i32(q) - 8);
}

@compute @workgroup_size(64)
fn expand_half(@builtin(global_invocation_id) pos: vec3<u32>) {
    let col = pos.x * 2u;
    if col < dims.outputs {
        var hi = 0.0;
        if col + 1u < dims.outputs {
            hi = q4(pos.y, col + 1u);
        }
        expanded_weights[pos.y * ((dims.outputs + 1u) / 2u) + pos.x] =
            pack2x16float(vec2<f32>(q4(pos.y, col), hi));
    }
}

// A Q4 block covers 32 input channels. Stage both matrix tiles before
// multiplying, so the wave only synchronizes once per Q4 block in each
// direction, while retaining the original f16 inputs and f32 accumulator.
var<workgroup> project_lhs: array<f16, 512>;
var<workgroup> project_rhs: array<f16, 512>;

// Full output tiles with aligned rows can load the resident FP16 matrix
// directly. Keep shared-memory staging for packed Q4 and partial columns.
@compute @workgroup_size(64)
fn project_aligned(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) tile: vec3<u32>) {
    let depth = dims.first * 32u;
    let stride = dims.outputs;
    let row_base = tile.y * 16u;
    let full_rows = row_base + 16u <= dims.third;
    var acc = coopLoadT<coop_mat16x16<f32, C>>(&result[0], 16u);
    for (var start = 0u; start < depth; start += 32u) {
        for (var i = lane; i < 256u; i += 64u) {
            let row = row_base + i / 16u;
            var a = vec2<f32>(0.0);
            if row < dims.third {
                let index = row * depth + start + i % 16u;
                a = vec2<f32>(bitcast<f32>(input[index]), bitcast<f32>(input[index + 16u]));
            }
            project_lhs[i] = f16(a.x);
            project_lhs[256u + i] = f16(a.y);
        }
        workgroupBarrier();
        let b_index = start * stride + tile.x * 16u;
        let a0 = coopLoadT<coop_mat16x16<f16, A>>(&project_lhs[0], 16u);
        let b0 = coopLoadT<coop_mat16x16<f16, B>>(&half_weights[b_index], stride);
        acc = coopMultiplyAdd(a0, b0, acc);
        let a1 = coopLoadT<coop_mat16x16<f16, A>>(&project_lhs[256], 16u);
        let b1 = coopLoadT<coop_mat16x16<f16, B>>(&half_weights[b_index + 16u * stride], stride);
        acc = coopMultiplyAdd(a1, b1, acc);
        workgroupBarrier();
    }
    let output_base = row_base * stride + tile.x * 16u;
    // Check the whole tile and keep the index as a value operand for Naga's
    // SPIR-V cooperative store lowering.
    if full_rows && output_base + 15u * stride + 15u < arrayLength(&output) {
        coopStoreT(acc, &output[output_base], stride);
    } else {
        write_result(lane, tile, acc, dims.third);
    }
}

@compute @workgroup_size(64)
fn project(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) tile: vec3<u32>) {
    let depth = dims.first * 32u;
    var acc = coopLoadT<coop_mat16x16<f32, C>>(&result[0], 16u);
    for (var start = 0u; start < depth; start += 32u) {
        for (var i = lane; i < 256u; i += 64u) {
            let row = tile.y * 16u + i / 16u;
            let col = tile.x * 16u + i % 16u;
            var a = vec2<f32>(0.0);
            var b = vec2<f32>(0.0);
            if row < dims.third {
                let index = row * depth + start + i % 16u;
                a = vec2<f32>(bitcast<f32>(input[index]), bitcast<f32>(input[index + 16u]));
            }
            if expanded {
                // One lane loads both adjacent columns from each packed word.
                let stride = (dims.outputs + 1u) / 2u;
                let pair = tile.x * 8u + i % 8u;
                if pair < stride {
                    b = unpack2x16float(weights[(start + i / 8u) * stride + pair]);
                }
                project_rhs[2u * i] = f16(b.x);
                project_rhs[2u * i + 1u] = f16(b.y);
            } else {
                if col < dims.outputs {
                    let channel = i / 16u;
                    let offset = (col * dims.first + start / 32u) * 18u;
                    let scale = unpack2x16float(weights[offset / 4u])[(offset % 4u) / 2u];
                    let byte = offset + 2u + channel;
                    let packed = weights[byte / 4u] >> ((byte % 4u) * 8u);
                    b = scale * vec2<f32>(f32(i32(packed & 15u) - 8),
                                          f32(i32((packed >> 4u) & 15u) - 8));
                }
                project_rhs[i] = f16(b.x);
                project_rhs[256u + i] = f16(b.y);
            }
            project_lhs[i] = f16(a.x);
            project_lhs[256u + i] = f16(a.y);
        }
        workgroupBarrier();
        let a0 = coopLoadT<coop_mat16x16<f16, A>>(&project_lhs[0], 16u);
        let b0 = coopLoadT<coop_mat16x16<f16, B>>(&project_rhs[0], 16u);
        acc = coopMultiplyAdd(a0, b0, acc);
        let a1 = coopLoadT<coop_mat16x16<f16, A>>(&project_lhs[256], 16u);
        let b1 = coopLoadT<coop_mat16x16<f16, B>>(&project_rhs[256], 16u);
        acc = coopMultiplyAdd(a1, b1, acc);
        workgroupBarrier();
    }
    write_result(lane, tile, acc, dims.third);
}

// Same buffer layout as the scalar convolution; read paired F16 directly on
// the cooperative path. These aliases are used only by this entry point.
@group(0) @binding(0) var<storage, read> conv_weights: array<vec2<f16>>;
@group(0) @binding(1) var<storage, read> conv_input: array<vec2<f16>>;

@compute @workgroup_size(64)
fn convolution(@builtin(local_invocation_index) lane: u32, @builtin(workgroup_id) tile: vec3<u32>) {
    let channels = dims.first;
    let pairs = (dims.outputs + 1u) / 2u;
    var acc = coopLoadT<coop_mat16x16<f32, C>>(&result[0], 16u);
    for (var tap = 0u; tap < 27u; tap++) {
        for (var start = 0u; start < channels; start += 16u) {
            for (var i = lane; i < 128u; i += 64u) {
                let row = tile.y * 16u + i / 8u;
                let pair = tile.x * 8u + i % 8u;
                let ai = start + (i % 8u) * 2u;
                let bi = start + i / 8u;
                var a = vec2<f16>(0.0h);
                var b = vec2<f16>(0.0h);
                if row < dims.third && ai < channels {
                    let source = neighbors[row * 27u + tap];
                    if source != 0xffffffffu {
                        a = conv_input[(source * channels + ai) / 2u];
                    }
                }
                if pair < pairs && bi < channels {
                    b = conv_weights[(tap * channels + bi) * pairs + pair];
                }
                lhs[i * 2u] = a.x;
                lhs[i * 2u + 1u] = a.y;
                rhs[i * 2u] = b.x;
                rhs[i * 2u + 1u] = b.y;
            }
            workgroupBarrier();
            acc = multiply(acc);
            workgroupBarrier();
        }
    }
    write_result(lane, tile, acc, dims.third);
}
