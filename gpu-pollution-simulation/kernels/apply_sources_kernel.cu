__global__ void apply_sources_kernel(float* conc, unsigned char* cell_type, int height, int width, float source_value, float absorb_value)
{
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;

    if (x >= width || y >= height) return;

    int idx = x + y * width;

    unsigned char type = cell_type[idx];

    // apply source or cleaner
    if (type == 1) {
        conc[idx] = source_value;
    }
    else if (type == 2) {
        float v = conc[idx] - absorb_value;
        conc[idx] = (v < 0.0f) ? 0.0f : v;
    }
}