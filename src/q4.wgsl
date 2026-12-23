struct Shape {
    blocks_per_row: u32,
    outputs: u32,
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
