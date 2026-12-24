constexpr int kWarps = 4;
constexpr int kLanesPerToken = 8;
constexpr int kTokensPerWarp = 32 / kLanesPerToken;
constexpr int kValuesPerLane = HEAD_DIM / kLanesPerToken;

__device__ __forceinline__ float to_float(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ unsigned short to_half(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return bits;
}

__device__ __forceinline__ void load_vector(const unsigned short* input, float* output) {
    #pragma unroll
    for (int i = 0; i < kValuesPerLane; i += 8) {
        const uint4 bits = *reinterpret_cast<const uint4*>(input + i);
        output[i + 0] = to_float(bits.x);
        output[i + 1] = to_float(bits.x >> 16);
        output[i + 2] = to_float(bits.y);
        output[i + 3] = to_float(bits.y >> 16);
        output[i + 4] = to_float(bits.z);
        output[i + 5] = to_float(bits.z >> 16);
        output[i + 6] = to_float(bits.w);
        output[i + 7] = to_float(bits.w >> 16);
    }
}

// Each CTA computes one query head. Within a warp, each group of eight threads
// evaluates one token and accumulates its contribution to the output in FP32.
extern "C" __global__ void fused_paged_attention(
    const unsigned short* __restrict__ queries,
    const unsigned short* __restrict__ keys,
    const unsigned short* __restrict__ values,
    const int* __restrict__ pages,
    unsigned short* __restrict__ output,
    int page_stride, int page_size, int kv_heads, float scale,
    const int* __restrict__ query_metadata
) {
    constexpr unsigned kWarpMask = 0xffffffffu;
    const int query_index = blockIdx.y;
    const int row = query_metadata[2 * query_index];
    const int head = blockIdx.x;
    const int kv_head = head / (gridDim.x / kv_heads);
    const int thread = threadIdx.x;
    const int warp = thread / 32;
    const int lane = thread % 32;
    const int token_in_warp = lane / kLanesPerToken;
    const int column = (lane % kLanesPerToken) * kValuesPerLane;
    const int* row_pages = pages + row * page_stride;
    const int length = query_metadata[2 * query_index + 1];
    const int query_offset = (query_index * gridDim.x + head) * HEAD_DIM;
    const float negative_inf = __int_as_float(0xff800000);

    float query[kValuesPerLane];
    float weighted_values[kValuesPerLane] = {};
    load_vector(queries + query_offset + column, query);

    float max_score = negative_inf;
    float weight_sum = 0.f;
    for (int tile = warp * kTokensPerWarp; tile < length; tile += kWarps * kTokensPerWarp) {
        const int token = tile + token_in_warp;
        const bool valid = token < length;
        float key[kValuesPerLane];
        int offset = 0;
        float score = 0.f;
        if (valid) {
            const int slot = row_pages[token / page_size] * page_size + token % page_size;
            offset = (slot * kv_heads + kv_head) * HEAD_DIM + column;
            load_vector(keys + offset, key);
            #pragma unroll
            for (int i = 0; i < kValuesPerLane; ++i) {
                score = fmaf(query[i], key[i], score);
            }
        }
        #pragma unroll
        for (int delta = kLanesPerToken / 2; delta > 0; delta /= 2) {
            score += __shfl_xor_sync(kWarpMask, score, delta);
        }
        score = valid ? score * scale : negative_inf;

        float tile_max = score;
        #pragma unroll
        for (int delta = kLanesPerToken; delta < 32; delta *= 2) {
            tile_max = fmaxf(tile_max, __shfl_xor_sync(kWarpMask, tile_max, delta));
        }
        const float next_max = fmaxf(max_score, tile_max);
        const float rescale = __expf(max_score - next_max);
        const float weight = __expf(score - next_max);
        float tile_sum = weight;
        #pragma unroll
        for (int delta = kLanesPerToken; delta < 32; delta *= 2) {
            tile_sum += __shfl_xor_sync(kWarpMask, tile_sum, delta);
        }
        weight_sum = fmaf(weight_sum, rescale, tile_sum);
        max_score = next_max;

        float value[kValuesPerLane] = {};
        if (valid) {
            load_vector(values + offset, value);
        }
        #pragma unroll
        for (int i = 0; i < kValuesPerLane; ++i) {
            weighted_values[i] = fmaf(value[i], weight, weighted_values[i] * rescale);
        }
    }

    __shared__ float partial_values[kWarps][HEAD_DIM];
    __shared__ float partial_max[kWarps];
    __shared__ float partial_sum[kWarps];
    #pragma unroll
    for (int i = 0; i < kValuesPerLane; ++i) {
        float value = weighted_values[i];
        #pragma unroll
        for (int delta = kLanesPerToken; delta < 32; delta *= 2) {
            value += __shfl_xor_sync(kWarpMask, value, delta);
        }
        if (token_in_warp == 0) {
            partial_values[warp][column + i] = value;
        }
    }
    if (lane == 0) {
        partial_max[warp] = max_score;
        partial_sum[warp] = weight_sum;
    }
    __syncthreads();

    if (thread < HEAD_DIM) {
        float global_max = negative_inf;
        #pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            global_max = fmaxf(global_max, partial_max[i]);
        }
        float sum = 0.f;
        float value = 0.f;
        #pragma unroll
        for (int i = 0; i < kWarps; ++i) {
            const float factor = __expf(partial_max[i] - global_max);
            sum = fmaf(partial_sum[i], factor, sum);
            value = fmaf(partial_values[i][thread], factor, value);
        }
        output[query_offset + thread] = to_half(value / sum);
    }
}
