# -*- coding: utf-8 -*-

import numpy as np
import math

import pycuda.driver as cuda
import pycuda.autoinit
from pycuda.compiler import SourceModule

# grid size
height = 10
width = 10

# region size
r = 4
c = 4

# total number of regions
num_regions = math.ceil(width / c) * math.ceil(height / r)

# hotspot sensitivity
alpha = 1.0

# main data arrays
conc = np.zeros((height, width), dtype=np.float32)        # pollution concentration
cell_type = np.zeros((height, width), dtype=np.uint8)     # 0=normal, 1=source, 2=cleaner
danger_count = np.zeros((height, width), dtype=np.int32)  # time spent above threshold
danger_counter = np.zeros(1, dtype=np.int32)              # total dangerous cells
region_means = np.zeros(num_regions, dtype=np.float32)    # mean danger per region
is_hotspot = np.zeros((height, width), dtype=np.uint8)    # hotspot mask

# pollution sources and cleaners
sources = [(2, 2), (2, 7), (7, 2)]
cleaners = [(5, 5), (7, 7)]

for (y, x) in sources:
    cell_type[y, x] = 1

for (y, x) in cleaners:
    cell_type[y, x] = 2

# simulation parameters
t = 100
decay = 0.01
source_value = 1.0
absorb_value = 0.05
danger_threshold = 0.7

# next power of two for reduction
p = 1
while p < r * c:
    p *= 2

# shared memory size (region + reduction buffers)
shared_mem_size = (
    (r * c) * np.int32().nbytes +
    p * np.float32().nbytes +
    2 * np.float32().nbytes
)

# allocate GPU memory
conc_old = cuda.mem_alloc(conc.nbytes)
conc_new = cuda.mem_alloc(conc.nbytes)
cell_type_gpu = cuda.mem_alloc(cell_type.nbytes)
danger_count_gpu = cuda.mem_alloc(danger_count.nbytes)
danger_counter_gpu = cuda.mem_alloc(danger_counter.nbytes)
region_means_gpu = cuda.mem_alloc(region_means.nbytes)
is_hotspot_gpu = cuda.mem_alloc(is_hotspot.nbytes)

# copy initial data to GPU
cuda.memcpy_htod(conc_old, conc)
cuda.memcpy_htod(cell_type_gpu, cell_type)
cuda.memcpy_htod(danger_count_gpu, danger_count)
cuda.memcpy_htod(danger_counter_gpu, danger_counter)

# get CUDA kernels
diffusion = diffusion_mod.get_function("diffusion_step_kernel")
apply = apply_mod.get_function("apply_sources_kernel")
count_danger = danger_mod.get_function("count_danger_kernel")
count_ever_dangerous = ever_danger_mod.get_function("count_ever_dangerous_kernel")
region_hotspot_stats = region_stats_mod.get_function("region_hotspot_stats_kernel")

# measure GPU execution time
start = cuda.Event()
end = cuda.Event()
start.record()

# main simulation loop
for i in range(t):
    diffusion(conc_old, conc_new,
              np.int32(height), np.int32(width), np.float32(decay),
              block=(32, 32, 1),
              grid=(math.ceil(width / 32), math.ceil(height / 32), 1))

    # swap buffers
    conc_old, conc_new = conc_new, conc_old

    # apply sources and cleaners
    apply(conc_old, cell_type_gpu,
          np.int32(height), np.int32(width),
          np.float32(source_value), np.float32(absorb_value),
          block=(32, 32, 1),
          grid=(math.ceil(width / 32), math.ceil(height / 32), 1))

    # update danger count
    count_danger(conc_old, danger_count_gpu,
                 np.int32(height), np.int32(width),
                 np.float32(danger_threshold),
                 block=(32, 32, 1),
                 grid=(math.ceil(width / 32), math.ceil(height / 32), 1))

end.record()
end.synchronize()

elapsed_ms = start.time_till(end)
print(f"Execution time (GPU, {height}x{width}, T={t}): {elapsed_ms:.3f} ms")

# count cells that were ever dangerous
count_ever_dangerous(
    danger_count_gpu,
    np.int32(height),
    np.int32(width),
    danger_counter_gpu,
    block=(32, 32, 1),
    grid=(math.ceil(width / 32), math.ceil(height / 32), 1)
)

# compute region statistics and hotspots
region_hotspot_stats(
    danger_count_gpu,
    region_means_gpu,
    is_hotspot_gpu,
    np.int32(height),
    np.int32(width),
    np.int32(r),
    np.int32(c),
    np.int32(p),
    np.float32(alpha),
    block=(c, r, 1),
    grid=(math.ceil(width / c), math.ceil(height / r), 1),
    shared=shared_mem_size
)

# --- BONUS PART ---

region_types_num = 3

# region-specific parameters (constant memory)
region_profile_dtype = np.dtype([
    ("danger_threshold", np.float32),
    ("alpha", np.float32)
])

region_profiles = np.zeros(region_types_num, dtype=region_profile_dtype)

# normal region
region_profiles[0]["danger_threshold"] = 0.7
region_profiles[0]["alpha"] = 1.0

# industrial region (lower threshold)
region_profiles[1]["danger_threshold"] = 0.4
region_profiles[1]["alpha"] = 0.6

# green region (stricter)
region_profiles[2]["danger_threshold"] = 0.9
region_profiles[2]["alpha"] = 1.5

# copy to constant memory
d_region_profiles_gpu = bonus_mod.get_global("d_region_profiles")[0]
cuda.memcpy_htod(d_region_profiles_gpu, region_profiles)

# assign region types
region_type = np.zeros(num_regions, dtype=np.int32)
for i in range(num_regions):
    region_type[i] = np.random.randint(0, region_types_num)

region_type_gpu = cuda.mem_alloc(region_type.nbytes)
cuda.memcpy_htod(region_type_gpu, region_type)

# bonus kernels
count_danger_bonus = bonus_mod.get_function("count_danger_kernel_bonus")
region_hotspot_bonus = bonus_mod.get_function("region_hotspot_stats_kernel_bonus")

# reset buffers
danger_count[:] = 0
is_hotspot[:] = 0
region_means[:] = 0

cuda.memcpy_htod(danger_count_gpu, danger_count)
cuda.memcpy_htod(is_hotspot_gpu, is_hotspot)

# bonus simulation loop
for i in range(t):
    diffusion(conc_old, conc_new,
              np.int32(height), np.int32(width), np.float32(decay),
              block=(32, 32, 1),
              grid=(math.ceil(width / 32), math.ceil(height / 32), 1))

    conc_old, conc_new = conc_new, conc_old

    apply(conc_old, cell_type_gpu,
          np.int32(height), np.int32(width),
          np.float32(source_value), np.float32(absorb_value),
          block=(32, 32, 1),
          grid=(math.ceil(width / 32), math.ceil(height / 32), 1))

    count_danger_bonus(
        conc_old,
        danger_count_gpu,
        region_type_gpu,
        np.int32(height),
        np.int32(width),
        np.int32(r),
        np.int32(c),
        block=(32, 32, 1),
        grid=(math.ceil(width / 32), math.ceil(height / 32), 1)
    )

# final hotspot computation (bonus)
region_hotspot_bonus(
    danger_count_gpu,
    region_means_gpu,
    is_hotspot_gpu,
    region_type_gpu,
    np.int32(height),
    np.int32(width),
    np.int32(r),
    np.int32(c),
    np.int32(p),
    block=(c, r, 1),
    grid=(math.ceil(width / c), math.ceil(height / r), 1),
    shared=shared_mem_size
)