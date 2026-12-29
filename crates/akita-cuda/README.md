# akita-cuda

The prover's kernels for NVIDIA GPUs, and the safe functions that run them.

- `kernels/` holds the kernels, in Rust. `kernels/build.sh` compiles them with
  [cuda-oxide](https://github.com/NVlabs/cuda-oxide) to `src/kernels.ptx`. The
  committed file is generated: change the kernels and run the script.
- `src/driver.rs` opens `libcuda.so.1` at run time and holds every call into it.
- `src/operations.rs` and `src/ring_products.rs` check the shape of each
  operation before they launch its kernels.

A build needs neither the CUDA toolkit nor a GPU. `Cuda::open` returns an error
on a host without NVIDIA's driver. The kernels need a Turing GPU or a newer one.

`akita-cpu-backend` uses the crate behind its `cuda` feature.
