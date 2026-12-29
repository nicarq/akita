//! Opening the GPU kernels and reporting a kernel that did not finish.
//!
//! A build has Metal kernels, CUDA kernels or none. A backend with GPU kernels
//! runs the same operations on the GPU for every proof of one shape. A kernel
//! that does not finish is an [`AkitaError::Device`]; the CPU never repeats its
//! work.

use akita_error::AkitaError;

#[cfg(akita_fold_metal)]
use std::ffi::{c_char, c_void};
#[cfg(akita_fold_metal)]
use std::ptr::NonNull;

/// Shader sources, each with the terminating NUL that the native code reads.
#[cfg(akita_fold_metal)]
pub(crate) mod shader {
    pub(crate) const FOLD: &str = concat!(include_str!("sources/dense/fixed_fold.metal"), "\0");
    pub(crate) const PACKING: &str = concat!(include_str!("sources/dense/packing.metal"), "\0");
    pub(crate) const QUARTIC: &str = concat!(
        include_str!("opaque/sumcheck/p64_ext2.metal"),
        include_str!("opaque/sumcheck/digit_range/direct_range_leaf/metal.metal"),
        "\0"
    );
    pub(crate) const QUAD_LOOKUP: &str = concat!(
        include_str!("opaque/sumcheck/p64_ext2.metal"),
        include_str!("opaque/sumcheck/relation_range_image/packed_lookup.metal"),
        "\0"
    );
}

/// Evidence that this process opened the GPU and compiled every kernel.
#[derive(Clone, Copy, Debug)]
pub struct GpuKernels(());

impl GpuKernels {
    /// Open the GPU and compile the kernels. The process keeps both, so later
    /// calls only check them.
    ///
    /// # Errors
    ///
    /// Returns [`AkitaError::Device`] if this build has no GPU kernels or the
    /// host has no GPU that runs them.
    pub fn open() -> Result<Self, AkitaError> {
        #[cfg(akita_fold_metal)]
        {
            unsafe extern "C" {
                fn pgl_akita_metal_fold_prepare(shader: *const c_char) -> i32;
                fn pgl_akita_metal_pack_prepare(shader: *const c_char) -> i32;
                fn pgl_akita_quartic_prepare(shader: *const c_char) -> i32;
                fn pgl_akita_quad_lookup_prepare(shader: *const c_char) -> i32;
            }
            // SAFETY: Each call reads one NUL-terminated shader and touches no other Rust memory.
            let ready = unsafe {
                [
                    pgl_akita_metal_fold_prepare(shader::FOLD.as_ptr().cast()),
                    pgl_akita_metal_pack_prepare(shader::PACKING.as_ptr().cast()),
                    pgl_akita_quartic_prepare(shader::QUARTIC.as_ptr().cast()),
                    pgl_akita_quad_lookup_prepare(shader::QUAD_LOOKUP.as_ptr().cast()),
                ]
            };
            if ready.contains(&0) {
                return Err(AkitaError::Device(
                    "this host has no GPU that runs the Metal kernels".into(),
                ));
            }
            Ok(Self(()))
        }
        #[cfg(akita_cuda)]
        {
            akita_cuda::Cuda::open().map_err(|error| AkitaError::Device(error.to_string()))?;
            Ok(Self(()))
        }
        #[cfg(not(akita_gpu))]
        Err(AkitaError::Device("this build has no GPU kernels".into()))
    }
}

/// Check the status that a native kernel returned.
#[cfg(akita_fold_metal)]
pub(crate) fn completed(kernel: &'static str, status: i32) -> Result<(), AkitaError> {
    #[cfg(test)]
    let status = if fault::hits(kernel) { 0 } else { status };
    if status == 0 {
        return Err(AkitaError::Device(format!(
            "Metal did not finish the {kernel}"
        )));
    }
    Ok(())
}

/// Run a CUDA operation on the GPU that [`GpuKernels::open`] opened.
#[cfg(akita_cuda)]
pub(crate) fn cuda<T>(
    kernel: &'static str,
    run: impl FnOnce(&'static akita_cuda::Cuda) -> Result<T, akita_cuda::CudaError>,
) -> Result<T, AkitaError> {
    #[cfg(test)]
    if fault::hits(kernel) {
        return Err(AkitaError::Device(format!(
            "CUDA did not finish the {kernel}"
        )));
    }
    akita_cuda::Cuda::open()
        .and_then(run)
        .map_err(|error| AkitaError::Device(format!("CUDA did not finish the {kernel}: {error}")))
}

/// Check the handle that a native constructor returned.
#[cfg(akita_fold_metal)]
pub(crate) fn opened(
    resource: &'static str,
    handle: *mut c_void,
) -> Result<NonNull<c_void>, AkitaError> {
    NonNull::new(handle)
        .ok_or_else(|| AkitaError::Device(format!("Metal could not hold the {resource}")))
}

#[cfg(all(test, akita_gpu))]
pub(crate) mod fault {
    use std::cell::Cell;

    thread_local! {
        static KERNEL: Cell<Option<&'static str>> = const { Cell::new(None) };
    }

    pub(super) fn hits(kernel: &str) -> bool {
        KERNEL.get() == Some(kernel)
    }

    /// Run `work` while `kernel` reports a failure on this thread.
    pub(crate) fn during<T>(kernel: &'static str, work: impl FnOnce() -> T) -> T {
        KERNEL.set(Some(kernel));
        let result = work();
        KERNEL.set(None);
        result
    }
}
