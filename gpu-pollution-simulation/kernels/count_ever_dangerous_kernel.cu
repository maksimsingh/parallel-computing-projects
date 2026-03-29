__global__ void count_ever_dangerous_kernel(int* danger_count, int height, int width, int* danger_counter)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = x + y * width;

    // atomic count of dangerous cells
    if (danger_count[idx] > 0){
        atomicAdd(danger_counter, 1);
    }
}