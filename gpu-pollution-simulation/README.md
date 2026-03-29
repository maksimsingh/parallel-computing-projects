GPU Pollution Simulation



Overview

A GPU-accelerated simulation of pollution diffusion on a 2D grid using PyCUDA.

The system models how pollution spreads, decays, and interacts with sources and cleaning zones over time.



Features



Parallel diffusion simulation on GPU

Custom CUDA kernels

Source and cleaner modeling

Danger zone tracking

Region-based hotspot detection



Project Structure



gpu-pollution-simulation/

├── pollution\_simulation.py

├── pollution\_simulation.ipynb

├── kernels/



How to Run



Make sure PyCUDA is installed, then run:



python pollution\_simulation.py



Concepts



CUDA programming

Parallel computation on GPU

Memory management (global + shared memory)

Reduction algorithms

Spatial data analysis



Example  

Execution time (100x100 grid, T=100): \~4-5 mss



Key Idea



This project demonstrates how GPU acceleration can be used to simulate and analyze large-scale spatial processes efficiently.

