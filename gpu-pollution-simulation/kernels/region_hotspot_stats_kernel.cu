__global__ void region_hotspot_stats_kernel(int* danger_count, float* region_means, unsigned char* is_hotspot, int height, int width, int R, int C, int P, float alpha)
{
    // region index (1 block = 1 region)
    int region_x = blockIdx.x;
    int region_y = blockIdx.y;

    int local_x = threadIdx.x;
    int local_y = threadIdx.y;

    int global_x = region_x * C + local_x;
    int global_y = region_y * R + local_y;

    int local_idx = local_y * C + local_x;

    bool valid = (global_x < width && global_y < height);

    int global_idx = valid ? (global_y * width + global_x) : -1;

    extern __shared__ unsigned char shared_mem[];

    // shared memory layout
    int* danger_shared = (int*)shared_mem;

    // load data into shared memory
    if (valid) {
        danger_shared[local_idx] = danger_count[global_idx];
    } else {
        danger_shared[local_idx] = 0;
    }
    __syncthreads();

    float* reduce_buf = (float*)(shared_mem + R * C * sizeof(int));

    reduce_buf[local_idx] = (float)danger_shared[local_idx];
    __syncthreads();

    // pad for reduction
    if (local_idx == 0) {
        for (int i = R * C; i < P; i++) {
            reduce_buf[i] = 0.0f;
        }
    }
    __syncthreads();

    // parallel reduction (sum)
    for (int s = 1; s < P; s *= 2) {
        if ((local_idx % (2 * s)) == 0 && local_idx + s < P) {
            reduce_buf[local_idx] += reduce_buf[local_idx + s];
        }
        __syncthreads();
    }

    float* mean_shared = (float*)(shared_mem + R * C * sizeof(int) + P * sizeof(float));
    float* stand_deviation_shared = mean_shared + 1;

    // compute mean
    if (local_idx == 0) {
        *mean_shared = reduce_buf[0] / (float)(R * C);
        int regions_per_row = (width + C - 1) / C;
        int region_id = region_y * regions_per_row + region_x;
        region_means[region_id] = *mean_shared;
    }
    __syncthreads();

    // compute variance
    float diff = (float)danger_shared[local_idx] - (*mean_shared);
    reduce_buf[local_idx] = diff * diff;

    __syncthreads();

    if (local_idx == 0) {
        for (int i = R * C; i < P; i++) {
            reduce_buf[i] = 0.0f;
        }
    }
    __syncthreads();

    for (int s = 1; s < P; s *= 2) {
        if ((local_idx % (2 * s)) == 0 && local_idx + s < P) {
            reduce_buf[local_idx] += reduce_buf[local_idx + s];
        }
        __syncthreads();
    }

    if (local_idx == 0) {
        float variance = reduce_buf[0] / (float)(R * C);
        *stand_deviation_shared = sqrtf(variance);
    }

    __syncthreads();

    // hotspot threshold
    float hotspot_limit = (*mean_shared) + alpha * (*stand_deviation_shared);

    // mark hotspots
    if (valid) {
        if (danger_shared[local_idx] > hotspot_limit)
            is_hotspot[global_idx] = 1;
        else
            is_hotspot[global_idx] = 0;
    }

}