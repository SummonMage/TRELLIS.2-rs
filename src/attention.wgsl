struct Params {
    query_tokens: u32,
    key_tokens: u32,
    channels: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> queries: array<f32>;
@group(0) @binding(1) var<storage, read> keys: array<f32>;
@group(0) @binding(2) var<storage, read> values: array<f32>;
@group(0) @binding(3) var<storage, read_write> result: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

const LANES: u32 = 64u;
const MAX_CHANNELS: u32 = 256u;
const CHANNELS_PER_LANE: u32 = MAX_CHANNELS / LANES;

var<workgroup> query: array<f32, MAX_CHANNELS>;
var<workgroup> block_weights: array<f32, LANES>;
var<workgroup> running_max: f32;
var<workgroup> running_norm: f32;
var<workgroup> previous_weight: f32;

// Each workgroup owns one output row. Lanes compute one dot product per key
// in a block, then switch to accumulating disjoint output channels.
@compute @workgroup_size(LANES)
fn attention(@builtin(workgroup_id) group: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let d = params.channels;
    let query_base = (group.y * params.query_tokens + group.x) * d;
    let key_base = group.y * params.key_tokens * d;
    for (var c = lane; c < d; c += LANES) {
        query[c] = queries[query_base + c];
    }
    workgroupBarrier();

    var acc: array<f32, CHANNELS_PER_LANE>;
    for (var block = 0u; block < params.key_tokens; block += LANES) {
        let count = min(LANES, params.key_tokens - block);
        if lane < count {
            var dot_product = 0.0;
            let base = key_base + (block + lane) * d;
            for (var c = 0u; c < d; c++) {
                dot_product += query[c] * keys[base + c];
            }
            block_weights[lane] = dot_product * params.scale;
        }
        workgroupBarrier();

        if lane == 0u {
            var next_max = block_weights[0];
            for (var k = 1u; k < count; k++) {
                next_max = max(next_max, block_weights[k]);
            }
            var old_norm = 0.0;
            if block != 0u {
                next_max = max(next_max, running_max);
                old_norm = running_norm * exp(running_max - next_max);
            }
            var norm = old_norm;
            for (var k = 0u; k < count; k++) {
                let weight = exp(block_weights[k] - next_max);
                block_weights[k] = weight;
                norm += weight;
            }
            // Keep the accumulated value normalized rather than growing in
            // magnitude with the number of keys.
            running_max = next_max;
            running_norm = norm;
            previous_weight = old_norm / norm;
            for (var k = 0u; k < count; k++) {
                block_weights[k] /= norm;
            }
        }
        workgroupBarrier();

        for (var c = lane; c < d; c += LANES) {
            let slot = c / LANES;
            var sum = acc[slot] * previous_weight;
            for (var k = 0u; k < count; k++) {
                sum += block_weights[k] * values[key_base + (block + k) * d + c];
            }
            acc[slot] = sum;
        }
        workgroupBarrier();
    }

    for (var c = lane; c < d; c += LANES) {
        result[query_base + c] = acc[c / LANES];
    }
}
