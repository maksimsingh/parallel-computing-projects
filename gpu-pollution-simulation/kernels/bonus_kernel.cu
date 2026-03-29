typedef struct {
    float danger_threshold;
    float alpha;
} RegionProfile;

__constant__ RegionProfile d_region_profiles[3];

// region-aware danger counting
__global__ void count_danger_kernel_bonus(float* conc, int* danger_count, int* region_type, int height, int width, int R, int C
){
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = y * width + x;

    int region_x = x / C;
    int region_y = y / R;

    int regions_per_row = (width + C - 1) / C;
    int region_id = region_y * regions_per_row + region_x;

    int type_id = region_type[region_id];
    float danger_threshold = d_region_profiles[type_id].danger_threshold;

    if (conc[idx] >= danger_threshold) {
        danger_count[idx] += 1;
    }
}

__global__ void region_hotspot_stats_kernel_bonus(int* danger_count,float* region_means,unsigned char* is_hotspot,int* region_type,int height,int width,int R,int C,int P
){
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
    int* danger_shared = (int*)shared_mem;

    if (valid)
        danger_shared[local_idx] = danger_count[global_idx];
    else
        danger_shared[local_idx] = 0;

    __syncthreads();

    float* reduce_buf = (float*)(shared_mem + R * C * sizeof(int));
    reduce_buf[local_idx] = (float)danger_shared[local_idx];
    __syncthreads();

    if (local_idx == 0)
        for (int i = R * C; i < P; i++)
            reduce_buf[i] = 0.0f;

    __syncthreads();

    for (int s = 1; s < P; s *= 2) {
        if ((local_idx % (2 * s)) == 0 && local_idx + s < P)
            reduce_buf[local_idx] += reduce_buf[local_idx + s];
        __syncthreads();
    }

    float* mean_shared = (float*)(shared_mem + R * C * sizeof(int) + P * sizeof(float));
    float* std_shared  = mean_shared + 1;

    int regions_per_row = (width + C - 1) / C;
    int region_id = region_y * regions_per_row + region_x;

    if (local_idx == 0) {
        *mean_shared = reduce_buf[0] / (float)(R * C);
        region_means[region_id] = *mean_shared;
    }
    __syncthreads();

    float diff = (float)danger_shared[local_idx] - (*mean_shared);
    reduce_buf[local_idx] = diff * diff;
    __syncthreads();

    if (local_idx == 0)
        for (int i = R * C; i < P; i++)
            reduce_buf[i] = 0.0f;

    __syncthreads();

    for (int s = 1; s < P; s *= 2) {
        if ((local_idx % (2 * s)) == 0 && local_idx + s < P)
            reduce_buf[local_idx] += reduce_buf[local_idx + s];
        __syncthreads();
    }

    if (local_idx == 0) {
        float variance = reduce_buf[0] / (float)(R * C);
        *std_shared = sqrtf(variance);
    }
    __syncthreads();

    int type_id = region_type[region_id];
    float alpha = d_region_profiles[type_id].alpha;

    float hotspot_limit = (*mean_shared) + alpha * (*std_shared);

    if (valid) {
        if (danger_shared[local_idx] > hotspot_limit)
            is_hotspot[global_idx] = 1;
        else
            is_hotspot[global_idx] = 0;
    }
}