// Token-major transformer operations. Only the attention interface transposes
// to head-major; all scratch is reused by the next block.
struct Params {
    a: vec4<u32>,
    b: vec4<u32>,
}
@group(0) @binding(0) var<storage, read> src: array<f32>;
@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<storage, read> constants: array<f32>;
@group(0) @binding(3) var<storage, read> modulation: array<f32>;
@group(0) @binding(4) var<storage, read> rope: array<vec2<f32>>;
@group(0) @binding(5) var<uniform> p: Params;

var<workgroup> sums: array<f32, 64>;

fn sum(value: f32, lane: u32) -> f32 {
    sums[lane] = value;
    workgroupBarrier();
    for (var span = 32u; span > 0u; span /= 2u) {
        if lane < span {
            sums[lane] += sums[lane + span];
        }
        workgroupBarrier();
    }
    return workgroupUniformLoad(&sums[0]);
}

@compute @workgroup_size(64)
fn norm(@builtin(workgroup_id) row: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let width = p.a.x;
    let base = row.x * width;
    var total = 0.0;
    for (var i = lane; i < width; i += 64u) {
        total += src[base + i];
    }
    let mean = sum(total, lane) / f32(width);
    total = 0.0;
    for (var i = lane; i < width; i += 64u) {
        let centered = src[base + i] - mean;
        total += centered * centered;
    }
    let inv = inverseSqrt(sum(total, lane) / f32(width) + select(1e-6, 1e-5, p.a.z == 2u));
    for (var i = lane; i < width; i += 64u) {
        var x = (src[base + i] - mean) * inv;
        if p.a.z == 0u {
            x = x * constants[p.b.y + i] + constants[p.b.x + i];
        } else if p.a.z == 1u {
            let shift = constants[p.a.w + p.b.x + i] + modulation[p.b.x + i];
            let scale = constants[p.a.w + p.b.y + i] + modulation[p.b.y + i];
            x = x * (1.0 + scale) + shift;
        }
        dst[base + i] = x;
    }
}

// Input may be one part of a fused projection. Add its bias before RMSNorm
// and rotary embedding, as in the reference block.
@compute @workgroup_size(64)
fn heads(@builtin(workgroup_id) row: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let width = p.a.x;
    let channels = p.a.y;
    let head_offset = row.y * channels;
    let part = p.b.w * width + head_offset;
    let base = row.x * width * p.b.z + part;
    let dst_base = (row.y * p.a.z + row.x) * channels;
    let normalized = (p.a.w & 1u) != 0u;
    let rotated = (p.a.w & 2u) != 0u;
    var total = 0.0;
    if normalized {
        for (var i = lane; i < channels; i += 64u) {
            let x = src[base + i] + constants[p.b.x + part + i];
            total += x * x;
        }
    }
    let inv = inverseSqrt(sum(total, lane) / f32(channels) + 1e-12);
    for (var i = lane * 2u; i < channels; i += 128u) {
        var a = src[base + i] + constants[p.b.x + part + i];
        var b = src[base + i + 1u] + constants[p.b.x + part + i + 1u];
        if normalized {
            a = (a * inv) * constants[p.b.y + head_offset + i];
            b = (b * inv) * constants[p.b.y + head_offset + i + 1u];
        }
        if rotated {
            let cs = rope[(row.x * channels + i) / 2u];
            let old = a;
            a = old * cs.x - b * cs.y;
            b = b * cs.x + old * cs.y;
        }
        dst[dst_base + i] = a;
        dst[dst_base + i + 1u] = b;
    }
}

@compute @workgroup_size(128)
fn rows(@builtin(global_invocation_id) id: vec3<u32>) {
    let channel = id.x;
    let token = id.y;
    if channel >= p.a.x { return; }
    dst[token * p.a.x + channel] =
        src[(channel / p.a.y * p.a.z + token) * p.a.y + channel % p.a.y];
}

@compute @workgroup_size(128)
fn residual(@builtin(global_invocation_id) id: vec3<u32>) {
    let i = id.x;
    if i >= p.a.x { return; }
    let offset = id.y * p.a.x + i;
    var x = src[offset] + constants[p.b.x + i];
    if p.a.z != 0u {
        x *= constants[p.a.w + p.b.y + i] + modulation[p.b.y + i];
    }
    dst[offset] += x;
}

@compute @workgroup_size(128)
fn gelu(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.a.x { return; }
    let i = id.y * p.a.x + id.x;
    let x = dst[i] + constants[p.b.x + id.x];
    dst[i] = 0.5 * x * (1.0 + tanh(0.7978846 * x * (1.0 + 0.044715 * x * x)));
}

@compute @workgroup_size(128)
fn bias(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.a.x { return; }
    dst[id.y * p.a.x + id.x] += constants[p.b.x + id.x];
}

@compute @workgroup_size(128)
fn dense(@builtin(global_invocation_id) id: vec3<u32>) {
    if id.x >= p.a.x { return; }
    var x = 0.0;
    for (var i = 0u; i < p.a.y; i++) {
        // GGML's F16 linear rounds its activation operand to F16.
        let value = src[id.y * p.a.y + i];
        let rounded = unpack2x16float(pack2x16float(vec2(value, 0.0))).x;
        x += rounded * constants[id.x * p.a.y + i];
    }
    dst[id.y * p.a.x + id.x] = x;
}
