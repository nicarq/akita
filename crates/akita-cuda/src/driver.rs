//! The calls into NVIDIA's driver library, which the process opens at run time.

use std::ffi::{c_char, c_int, c_uchar, c_uint, c_void, CStr};
use std::ptr::null_mut;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

/// Why an operation on the GPU did not finish.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CudaError(pub(crate) String);

impl std::fmt::Display for CudaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CudaError {}

type Handle = *mut c_void;

macro_rules! driver {
    ($($name:ident = $symbol:literal($($argument:ty),*);)*) => {
        struct Driver {
            $($name: unsafe extern "C" fn($($argument),*) -> c_int,)*
            _library: libloading::Library,
        }

        impl Driver {
            fn load() -> Result<Self, CudaError> {
                let missing = |error| CudaError(format!("NVIDIA's driver did not load: {error}"));
                // SAFETY: The driver library's initializers have no preconditions. Each symbol has
                // the signature that `cuda.h` of CUDA 13.0 declares, and the library stays open
                // for as long as the functions are reachable.
                unsafe {
                    let library = libloading::Library::new("libcuda.so.1").map_err(missing)?;
                    Ok(Self {
                        $($name: *library
                            .get(concat!($symbol, "\0").as_bytes())
                            .map_err(missing)?,)*
                        _library: library,
                    })
                }
            }
        }
    };
}

driver! {
    initialize = "cuInit"(c_uint);
    device = "cuDeviceGet"(*mut c_int, c_int);
    memory = "cuDeviceTotalMem_v2"(*mut usize, c_int);
    retain_context = "cuDevicePrimaryCtxRetain"(*mut Handle, c_int);
    set_context = "cuCtxSetCurrent"(Handle);
    synchronize = "cuCtxSynchronize"();
    load_module = "cuModuleLoadDataEx"(
        *mut Handle, *const c_void, c_uint, *mut c_int, *mut *mut c_void
    );
    find_kernel = "cuModuleGetFunction"(*mut Handle, Handle, *const c_char);
    default_pool = "cuDeviceGetDefaultMemPool"(*mut Handle, c_int);
    set_pool = "cuMemPoolSetAttribute"(Handle, c_int, *mut c_void);
    allocate = "cuMemAllocAsync"(*mut u64, usize, Handle);
    free = "cuMemFreeAsync"(u64, Handle);
    upload = "cuMemcpyHtoD_v2"(u64, *const c_void, usize);
    download = "cuMemcpyDtoH_v2"(*mut c_void, u64, usize);
    fill = "cuMemsetD8_v2"(u64, c_uchar, usize);
    launch = "cuLaunchKernel"(
        Handle, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint,
        Handle, *mut *mut c_void, *mut *mut c_void
    );
    error_name = "cuGetErrorName"(c_int, *mut *const c_char);
}

impl Driver {
    fn check(&self, call: &str, status: c_int) -> Result<(), CudaError> {
        if status == 0 {
            return Ok(());
        }
        let mut name = std::ptr::null();
        // SAFETY: The driver writes a pointer to a static string, or leaves it null.
        let name = unsafe {
            (self.error_name)(status, &mut name);
            (!name.is_null()).then(|| CStr::from_ptr(name).to_string_lossy())
        };
        let name = name.unwrap_or("an unknown error".into());
        Err(CudaError(format!("{call} returned {name}")))
    }
}

macro_rules! kernels {
    ($($name:ident),* $(,)?) => {
        pub(crate) struct Kernels {
            $(pub(crate) $name: Kernel,)*
        }

        impl Kernels {
            fn find(driver: &Driver, module: Handle) -> Result<Self, CudaError> {
                Ok(Self {
                    $($name: {
                        let mut kernel = null_mut();
                        let name = concat!(stringify!($name), "\0");
                        // SAFETY: The module is loaded, and the name ends with a NUL.
                        let status = unsafe {
                            (driver.find_kernel)(&mut kernel, module, name.as_ptr().cast())
                        };
                        driver.check(concat!("finding ", stringify!($name)), status)?;
                        Kernel(kernel)
                    },)*
                })
            }
        }
    };
}

kernels! {
    raw_fold,
    code_fold,
    pack,
    code_pack,
    combine,
    weighted_rows,
    packed_commit_products,
    lookup_commit_products,
    commit_sums,
    quartic,
    reduce_quartic,
    gather,
    packed_quad_norm,
    reduce_quad_norm,
    split_rings,
    split_digits,
    evaluate_rings,
    ring_dots,
    add_dots,
    encode_lanes,
    fold_rings,
    count_large,
    assignment_runs,
    read_runs,
    weight_runs,
    join_words,
    join_entries,
    add_cells,
    pattern_reads,
    column_reads,
    slot_reads,
    sum_slots,
    accumulator_entries,
    range_digits,
    range_bound_digits,
    range_table,
    gate_words,
    gate_bound_words,
    gate_table,
    accumulator_round,
    sum_round,
    claim_rings,
    page_fold,
    page_pack,
    ring_key,
    word_products,
    code_products,
    page_products,
    ring_commit_rows,
    narrow_words,
    widen_digits,
}

#[derive(Clone, Copy)]
pub(crate) struct Kernel(Handle);

/// The first NVIDIA GPU that the driver lists, with every kernel compiled for it.
///
/// The process opens it once and keeps it, with the memory that operations have
/// freed. Operations from different threads take turns.
pub struct Cuda {
    driver: Driver,
    context: Handle,
    memory: usize,
    pub(crate) kernels: Kernels,
    turn: Mutex<()>,
}

// SAFETY: The driver's functions may run on any thread. The handles belong to the
// process and never change, and `Turn` makes the context current before each use.
unsafe impl Send for Cuda {}
// SAFETY: As above. `Turn` holds the lock while commands run.
unsafe impl Sync for Cuda {}

impl Cuda {
    /// Open the GPU and compile the kernels.
    ///
    /// # Errors
    ///
    /// Returns an error if the host has no NVIDIA driver or no GPU that runs
    /// the kernels. Later calls return the first call's result.
    pub fn open() -> Result<&'static Self, CudaError> {
        static DEVICE: OnceLock<Result<Cuda, CudaError>> = OnceLock::new();
        DEVICE
            .get_or_init(Self::start)
            .as_ref()
            .map_err(Clone::clone)
    }

    fn start() -> Result<Self, CudaError> {
        const PTX: &str = concat!(include_str!("kernels.ptx"), "\0");
        const ERROR_LOG: c_int = 5;
        const ERROR_LOG_BYTES: c_int = 6;
        const RELEASE_THRESHOLD: c_int = 4;
        let driver = Driver::load()?;
        let (mut device, mut context, mut module) = (0, null_mut(), null_mut());
        let (mut pool, mut kept, mut memory) = (null_mut(), u64::MAX, 0);
        let mut log = [0u8; 2048];
        // SAFETY: Every pointer is to a live local. The image ends with a NUL, and the
        // two options describe the log buffer in the driver's order.
        unsafe {
            driver.check("cuInit", (driver.initialize)(0))?;
            driver.check("cuDeviceGet", (driver.device)(&mut device, 0))?;
            driver.check("cuDeviceTotalMem", (driver.memory)(&mut memory, device))?;
            let status = (driver.retain_context)(&mut context, device);
            driver.check("cuDevicePrimaryCtxRetain", status)?;
            driver.check("cuCtxSetCurrent", (driver.set_context)(context))?;
            let status = (driver.default_pool)(&mut pool, device);
            driver.check("cuDeviceGetDefaultMemPool", status)?;
            let threshold = std::ptr::from_mut(&mut kept).cast();
            let status = (driver.set_pool)(pool, RELEASE_THRESHOLD, threshold);
            driver.check("cuMemPoolSetAttribute", status)?;
            let mut options = [ERROR_LOG, ERROR_LOG_BYTES];
            let mut values: [*mut c_void; 2] = [log.as_mut_ptr().cast(), log.len() as *mut c_void];
            let status = (driver.load_module)(
                &mut module,
                PTX.as_ptr().cast(),
                2,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            );
            driver
                .check("compiling the kernels", status)
                .map_err(|error| {
                    let log = CStr::from_bytes_until_nul(&log).unwrap_or_default();
                    CudaError(format!("{error}: {}", log.to_string_lossy().trim()))
                })?;
        }
        let kernels = Kernels::find(&driver, module)?;
        Ok(Self {
            driver,
            context,
            memory,
            kernels,
            turn: Mutex::new(()),
        })
    }

    /// The bytes of memory on the GPU, whether free or in use.
    pub fn memory(&self) -> usize {
        self.memory
    }

    pub(crate) fn turn(&'static self) -> Result<Turn, CudaError> {
        let guard = self.turn.lock().unwrap_or_else(PoisonError::into_inner);
        // SAFETY: The primary context stays retained for the life of the process.
        let status = unsafe { (self.driver.set_context)(self.context) };
        self.driver.check("cuCtxSetCurrent", status)?;
        Ok(Turn {
            cuda: self,
            _guard: guard,
        })
    }
}

/// GPU memory that returns to the pool on drop, after the queued commands.
pub(crate) struct Memory {
    cuda: &'static Cuda,
    address: u64,
    bytes: usize,
}

impl Memory {
    pub(crate) fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Memory {
    fn drop(&mut self) {
        // SAFETY: This value owns the allocation, which the stream frees after the commands
        // that use it. A failure means that the context, and its memory, is already lost.
        unsafe {
            (self.cuda.driver.set_context)(self.cuda.context);
            (self.cuda.driver.free)(self.address, null_mut());
        }
    }
}

/// GPU memory that is overwritten with zeros before it returns to the pool.
pub(crate) struct Erased(pub(crate) Memory);

impl Drop for Erased {
    fn drop(&mut self) {
        let Memory {
            cuda,
            address,
            bytes,
        } = self.0;
        // SAFETY: The value owns `bytes` bytes at `address`. A failure means that the
        // context, and its memory, is already lost.
        unsafe {
            (cuda.driver.set_context)(cuda.context);
            (cuda.driver.fill)(address, 0, bytes);
        }
    }
}

/// One argument of a kernel. The kernel reads as many of its low bytes as it declares.
pub(crate) trait Argument {
    fn word(&self) -> u64;
}

impl Argument for Memory {
    fn word(&self) -> u64 {
        self.address
    }
}

impl Argument for Erased {
    fn word(&self) -> u64 {
        self.0.address
    }
}

/// The address of a byte inside some memory.
#[derive(Clone, Copy)]
pub(crate) struct Address(u64);

impl Memory {
    pub(crate) fn at(&self, byte: usize) -> Address {
        assert!(byte <= self.bytes, "an address past the end of its memory");
        Address(self.address + byte as u64)
    }
}

impl Address {
    pub(crate) const NULL: Self = Self(0);

    pub(crate) fn get(self) -> u64 {
        self.0
    }
}

impl Argument for Address {
    fn word(&self) -> u64 {
        self.0
    }
}

/// A null pointer when absent.
impl Argument for Option<Memory> {
    fn word(&self) -> u64 {
        self.as_ref().map_or(0, |memory| memory.address)
    }
}

impl Argument for u32 {
    fn word(&self) -> u64 {
        u64::from(*self)
    }
}

impl Argument for u64 {
    fn word(&self) -> u64 {
        *self
    }
}

/// Exclusive use of the GPU for one operation.
pub(crate) struct Turn {
    cuda: &'static Cuda,
    _guard: MutexGuard<'static, ()>,
}

/// A type without padding whose every bit pattern is valid.
///
/// # Safety
///
/// The implementor has no padding bytes and no invalid bit patterns.
pub(crate) unsafe trait Plain: Copy {}
// SAFETY: Primitive integers.
unsafe impl Plain for u8 {}
// SAFETY: Primitive integers.
unsafe impl Plain for i8 {}
// SAFETY: Primitive integers.
unsafe impl Plain for i16 {}
// SAFETY: Primitive integers.
unsafe impl Plain for u16 {}
// SAFETY: Primitive integers.
unsafe impl Plain for i32 {}
// SAFETY: Primitive integers.
unsafe impl Plain for u32 {}
// SAFETY: Primitive integers.
unsafe impl Plain for u64 {}
// SAFETY: An array of plain values has no padding.
unsafe impl<T: Plain, const N: usize> Plain for [T; N] {}

impl Turn {
    /// Memory with unspecified contents.
    pub(crate) fn allocate(&self, bytes: usize) -> Result<Memory, CudaError> {
        let mut address = 0;
        // SAFETY: The driver writes one address. It refuses an empty allocation.
        let status = unsafe { (self.cuda.driver.allocate)(&mut address, bytes, null_mut()) };
        self.cuda
            .driver
            .check(&format!("allocating {bytes} bytes"), status)?;
        Ok(Memory {
            cuda: self.cuda,
            address,
            bytes,
        })
    }

    pub(crate) fn upload<T: Plain>(&self, data: &[T]) -> Result<Memory, CudaError> {
        let memory = self.allocate(size_of_val(data))?;
        self.write(&memory, data)?;
        Ok(memory)
    }

    /// Replace the start of `memory` once the queued kernels have finished with it.
    pub(crate) fn write<T: Plain>(&self, memory: &Memory, data: &[T]) -> Result<(), CudaError> {
        self.write_from(memory, 0, data)
    }

    /// As [`Self::write`], from byte `first` of `memory` on.
    pub(crate) fn write_from<T: Plain>(
        &self,
        memory: &Memory,
        first: usize,
        data: &[T],
    ) -> Result<(), CudaError> {
        let bytes = size_of_val(data);
        assert!(
            first <= memory.bytes && bytes <= memory.bytes - first,
            "an upload past the end of its target"
        );
        let target = memory.address + first as u64;
        // SAFETY: Both sides hold `bytes` bytes, and the call returns after it has read `data`.
        let status = unsafe { (self.cuda.driver.upload)(target, data.as_ptr().cast(), bytes) };
        self.cuda.driver.check("an upload", status)
    }

    /// Overwrite `memory` with zeros once the queued kernels have finished with it.
    pub(crate) fn erase(&self, memory: &Memory) -> Result<(), CudaError> {
        // SAFETY: The memory holds `memory.bytes` bytes.
        let status = unsafe { (self.cuda.driver.fill)(memory.address, 0, memory.bytes) };
        self.cuda.driver.check("an erasure", status)
    }

    /// Fill `output` from the start of `memory`.
    pub(crate) fn download<T: Plain>(
        &self,
        memory: &Memory,
        output: &mut [T],
    ) -> Result<(), CudaError> {
        self.download_from(memory, 0, output)
    }

    /// Fill `output` from byte `first` of `memory` on.
    pub(crate) fn download_from<T: Plain>(
        &self,
        memory: &Memory,
        first: usize,
        output: &mut [T],
    ) -> Result<(), CudaError> {
        let bytes = size_of_val(output);
        assert!(
            first <= memory.bytes && bytes <= memory.bytes - first,
            "a download past the end of its source"
        );
        let source = memory.address + first as u64;
        // SAFETY: Both sides hold `bytes` bytes, every bit pattern is a valid `T`, and the
        // call returns after the copy.
        let status =
            unsafe { (self.cuda.driver.download)(output.as_mut_ptr().cast(), source, bytes) };
        self.cuda.driver.check("a download", status)
    }

    /// Queue `kernel` on a grid of blocks of `threads` threads.
    ///
    /// # Safety
    ///
    /// The arguments match the kernel's parameters in number and type, and the
    /// memory covers every access that the kernel's contract lists.
    pub(crate) unsafe fn launch(
        &self,
        kernel: Kernel,
        grid: [u32; 3],
        threads: u32,
        arguments: &[&dyn Argument],
    ) -> Result<(), CudaError> {
        let mut words: Vec<u64> = arguments.iter().map(|argument| argument.word()).collect();
        let mut pointers: Vec<*mut c_void> = words
            .iter_mut()
            .map(|word| std::ptr::from_mut(word).cast())
            .collect();
        let [x, y, z] = grid;
        // SAFETY: The driver copies the arguments before it returns. The caller vouches for
        // the rest.
        let status = unsafe {
            (self.cuda.driver.launch)(
                kernel.0,
                x,
                y,
                z,
                threads,
                1,
                1,
                0,
                null_mut(),
                pointers.as_mut_ptr(),
                null_mut(),
            )
        };
        self.cuda.driver.check("a launch", status)
    }

    /// Wait for the queued kernels.
    pub(crate) fn finish(&self) -> Result<(), CudaError> {
        // SAFETY: The context is current.
        let status = unsafe { (self.cuda.driver.synchronize)() };
        self.cuda.driver.check("a kernel", status)
    }
}
