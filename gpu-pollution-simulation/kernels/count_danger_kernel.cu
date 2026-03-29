__global__ void count_danger_kernel(float* conc, int* danger_count, int height, int width, float danger_threshold)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = x + y * width;

    // increment if above threshold
    if (conc[idx] >= danger_threshold) {
        danger_count[idx] += 1;
    }
}