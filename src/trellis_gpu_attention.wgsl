struct Dimensions {
    queries: u32,
    keys: u32,
    width: u32,
    scale: f32,
}

@group(0) @binding(0) var<storage, read> q: array<f32>;
@group(0) @binding(1) var<storage, read> k: array<f32>;
@group(0) @binding(2) var<storage, read> v: array<f32>;
@group(0) @binding(3) var<storage, read_write> output: array<f32>;
@group(0) @binding(4) var<uniform> dim: Dimensions;

const WORKERS: u32 = 64u;
const DOT_WORKERS: u32 = 4u;
const TILE: u32 = WORKERS / DOT_WORKERS;
const MAX_WIDTH: u32 = 256u;

var<workgroup> query: array<f32, MAX_WIDTH>;
var<workgroup> partial: array<f32, WORKERS>;
var<workgroup> weights: array<f32, TILE>;
var<workgroup> retain: f32;
var<workgroup> normalizer: f32;

// A group owns one query and holds no sequence-sized scratch. Each tile starts
// with four workers per key; after scoring, the workers own output channels.
@compute @workgroup_size(WORKERS)
fn attend(@builtin(workgroup_id) row: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let width = dim.width;
    let dst = (row.y * dim.queries + row.x) * width;
    let kv = row.y * dim.keys * width;
    if dim.keys == 1u {
        // An unmasked one-key softmax is exactly one.
        for (var channel = lane; channel < width; channel += WORKERS) {
            output[dst + channel] = v[kv + channel];
        }
        return;
    }

    for (var channel = lane; channel < width; channel += WORKERS) {
        query[channel] = q[dst + channel];
    }
    workgroupBarrier();

    var running_max = 0.0;
    var running_mass = 0.0;
    var result: array<f32, MAX_WIDTH / WORKERS>;
    let tile_row = lane / DOT_WORKERS;
    let dot_worker = lane % DOT_WORKERS;
    for (var start = 0u; start < dim.keys; start += min(TILE, dim.keys - start)) {
        let count = min(TILE, dim.keys - start);
        var part = 0.0;
        if tile_row < count {
            let src = kv + (start + tile_row) * width;
            for (var channel = dot_worker; channel < width; channel += DOT_WORKERS) {
                part += query[channel] * k[src + channel];
            }
        }
        partial[lane] = part;
        workgroupBarrier();

        if lane == 0u {
            // Merge the old and current softmax distributions without ever
            // exponentiating an unshifted score.
            var tile_max: f32;
            for (var i = 0u; i < count; i++) {
                let base = i * DOT_WORKERS;
                let score = ((partial[base] + partial[base + 1u])
                    + (partial[base + 2u] + partial[base + 3u])) * dim.scale;
                weights[i] = score;
                if i == 0u || score > tile_max {
                    tile_max = score;
                }
            }
            var merged_max = tile_max;
            var historical_mass = 0.0;
            if start != 0u {
                merged_max = max(running_max, tile_max);
                historical_mass = running_mass * exp(running_max - merged_max);
            }
            var mass = historical_mass;
            for (var i = 0u; i < count; i++) {
                let weight = exp(weights[i] - merged_max);
                weights[i] = weight;
                mass += weight;
            }
            running_max = merged_max;
            running_mass = mass;
            normalizer = 1.0 / mass;
            retain = historical_mass * normalizer;
        }
        workgroupBarrier();

        for (var channel = lane; channel < width; channel += WORKERS) {
            let slot = channel / WORKERS;
            var sum = result[slot] * retain;
            for (var i = 0u; i < count; i++) {
                sum += (weights[i] * normalizer) * v[kv + (start + i) * width + channel];
            }
            result[slot] = sum;
        }
        workgroupBarrier();
    }

    for (var channel = lane; channel < width; channel += WORKERS) {
        output[dst + channel] = result[channel / WORKERS];
    }
}

// This entry point uses the same buffers through aligned vec4 views. It is
// dispatched only for 128-channel heads (32 vectors per token).
@group(0) @binding(0) var<storage, read> q4: array<vec4<f32>>;
@group(0) @binding(1) var<storage, read> k4: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> v4: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> output4: array<vec4<f32>>;

const QUERIES_128: u32 = 4u;
const VECTORS_128: u32 = 32u;
const KEYS_128: u32 = 16u;
const LANES_128: u32 = QUERIES_128 * VECTORS_128;
const KV_STRIDE_128: u32 = VECTORS_128 + 1u;
const LOWEST: f32 = -3.4028234663852886e38;

var<workgroup> queries4: array<vec4<f32>, LANES_128>;
// Reuse the same padded tile for K and V; total scratch stays below 16 KiB.
var<workgroup> kv4: array<vec4<f32>, KEYS_128 * KV_STRIDE_128>;
var<workgroup> products: array<f32, LANES_128>;
var<workgroup> scores: array<f32, QUERIES_128 * KEYS_128>;
var<workgroup> maxima: array<f32, QUERIES_128 * 4u>;
var<workgroup> exp_scores: array<f32, QUERIES_128 * KEYS_128>;

// Resident transformer projections consume token-major rows directly.
override ROW_OUTPUT: bool = false;

@compute @workgroup_size(LANES_128)
fn attend128(
    @builtin(workgroup_id) block: vec3<u32>,
    @builtin(num_workgroups) grid: vec3<u32>,
    @builtin(local_invocation_index) lane: u32,
) {
    let query_index = block.x * QUERIES_128 + lane / VECTORS_128;
    let channel = lane % VECTORS_128;
    let dst = (block.y * dim.queries + query_index) * VECTORS_128 + channel;
    let out = select(dst, (query_index * grid.y + block.y) * VECTORS_128 + channel, ROW_OUTPUT);
    let src = block.y * dim.keys * VECTORS_128;
    if dim.keys == 1u {
        if query_index < dim.queries {
            output4[out] = v4[src + channel];
        }
        return;
    }

    // Incomplete query groups still participate in every barrier.
    if query_index < dim.queries {
        queries4[lane] = q4[dst];
    }
    workgroupBarrier();

    let q_base = lane - channel;
    let key_index = channel % KEYS_128;
    let worker = channel / KEYS_128;
    let score_base = (lane / VECTORS_128) * KEYS_128;
    let max_base = (lane / VECTORS_128) * 4u;
    var running_max = LOWEST;
    var mass = 0.0;
    var result = vec4<f32>(0.0);
    for (var start = 0u; start < dim.keys; start += KEYS_128) {
        let count = min(KEYS_128, dim.keys - start);
        let tile_src = src + start * VECTORS_128;
        for (var i = lane; i < count * VECTORS_128; i += LANES_128) {
            kv4[i / VECTORS_128 * KV_STRIDE_128 + i % VECTORS_128] = k4[tile_src + i];
        }
        workgroupBarrier();

        var part = vec4<f32>(0.0);
        if key_index < count {
            let k_base = key_index * KV_STRIDE_128;
            for (var i = worker; i < VECTORS_128; i += 8u) {
                part += vec4<f32>(
                    dot(queries4[q_base + i], kv4[k_base + i]),
                    dot(queries4[q_base + i + 2u], kv4[k_base + i + 2u]),
                    dot(queries4[q_base + i + 4u], kv4[k_base + i + 4u]),
                    dot(queries4[q_base + i + 6u], kv4[k_base + i + 6u]),
                );
            }
        }
        products[lane] = (part.x + part.y) + (part.z + part.w);
        workgroupBarrier();

        if worker == 0u {
            scores[score_base + key_index] = select(
                LOWEST,
                (products[lane] + products[lane + KEYS_128]) * dim.scale,
                key_index < count,
            );
        }
        for (var i = lane; i < count * VECTORS_128; i += LANES_128) {
            kv4[i / VECTORS_128 * KV_STRIDE_128 + i % VECTORS_128] = v4[tile_src + i];
        }
        workgroupBarrier();

        // Four workers reduce the maximum for each query, then one worker
        // per key exponentiates the shifted score.
        if channel < 4u {
            let i = score_base + channel * 4u;
            maxima[max_base + channel] = max(
                max(scores[i], scores[i + 1u]),
                max(scores[i + 2u], scores[i + 3u]),
            );
        }
        workgroupBarrier();
        let tile_max = max(
            max(maxima[max_base], maxima[max_base + 1u]),
            max(maxima[max_base + 2u], maxima[max_base + 3u]),
        );
        let merged_max = max(running_max, tile_max);
        if worker == 0u {
            exp_scores[score_base + key_index] =
                select(0.0, exp(scores[score_base + key_index] - merged_max), key_index < count);
        }
        workgroupBarrier();

        // Keep an unnormalized numerator and a mass in f32, and divide once.
        let retain_old = exp(running_max - merged_max);
        running_max = merged_max;
        result *= retain_old;
        mass *= retain_old;
        for (var i = 0u; i < count; i++) {
            let weight = exp_scores[score_base + i];
            mass += weight;
            result += weight * kv4[i * KV_STRIDE_128 + channel];
        }
        workgroupBarrier();
    }

    if query_index < dim.queries {
        output4[out] = result / mass;
    }
}
