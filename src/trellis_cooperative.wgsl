enable f16;
enable wgpu_cooperative_matrix;

struct Dimensions {
    first: u32,
    outputs: u32,
    third: u32,
    reserved: u32,
}

@group(0) @binding(0) var<storage, read> weights: array<u32>;
@group(0) @binding(1) var<storage, read> input: array<u32>;
@group(0) @binding(2) var<storage, read_write> output: array<f32>;
@group(0) @binding(3) var<uniform> dims: Dimensions;
@group(0) @binding(4) var<storage, read> neighbors: array<u32>;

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
    if expanded {
        return bitcast<f32>(weights[k * dims.outputs + col]);
    }
    let offset = (col * dims.first + k / 32u) * 18u;
    let scales = unpack2x16float(weights[offset / 4u]);
    let scale = scales[(offset % 4u) / 2u];
    let byte = offset + 2u + k % 16u;
    let shift = (byte % 4u) * 8u + ((k % 32u) / 16u) * 4u;
    let q = (weights[byte / 4u] >> shift) & 15u;
    return scale * f32(i32(q) - 8);
}

// A Q4 block covers 32 input channels. Stage both matrix tiles before
// multiplying, so the wave only synchronizes once per Q4 block in each
// direction, while retaining the original f16 inputs and f32 accumulator.
var<workgroup> project_lhs: array<f16, 512>;
var<workgroup> project_rhs: array<f16, 512>;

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
            if col < dims.outputs {
                let channel = i / 16u;
                if expanded {
                    b = vec2<f32>(q4(start + channel, col), q4(start + channel + 16u, col));
                } else {
                    let offset = (col * dims.first + start / 32u) * 18u;
                    let scale = unpack2x16float(weights[offset / 4u])[(offset % 4u) / 2u];
                    let byte = offset + 2u + channel;
                    let packed = weights[byte / 4u] >> ((byte % 4u) * 8u);
                    b = scale * vec2<f32>(f32(i32(packed & 15u) - 8),
                                          f32(i32((packed >> 4u) & 15u) - 8));
                }
            }
            project_lhs[i] = f16(a.x);
            project_lhs[256u + i] = f16(a.y);
            project_rhs[i] = f16(b.x);
            project_rhs[256u + i] = f16(b.y);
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
