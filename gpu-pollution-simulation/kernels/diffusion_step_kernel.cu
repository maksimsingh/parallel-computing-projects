__global__ void diffusion_step_kernel(float* conc_old, float* conc_new, int height, int width, float decay){

        int x = blockIdx.x * blockDim.x + threadIdx.x;
        int y = blockIdx.y * blockDim.y + threadIdx.y;

        // bounds check
        if (y >= height || x >= width) return;

        int idx = x + y * width;
        float value = conc_old[idx];

        // neighbor values (with boundary handling)
        float up    = (y == 0)            ? 0.0f : conc_old[(y - 1) * width + x];
        float down  = (y == height - 1)   ? 0.0f : conc_old[(y + 1) * width + x];
        float left  = (x == 0)            ? 0.0f : conc_old[y * width + (x - 1)];
        float right = (x == width - 1)    ? 0.0f : conc_old[y * width + (x + 1)];

        // diffusion step
        float avg = (value + up + down + left + right) / 5.0f;
        avg *= (1.0f - decay);

        conc_new[idx] = avg;
     }