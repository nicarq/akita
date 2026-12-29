use crate::sources::packed_digits::PackedSignedDigits;
use akita_error::AkitaError;
use jolt_field::Field;

/// The class of each quad of digits: expanded for the CPU, or read from the
/// packed witness by the GPU.
pub(super) enum QuadClasses {
    Expanded(Vec<u16>),
    #[cfg(akita_gpu)]
    Packed {
        gpu: packed::GpuLookup,
        witness: PackedSignedDigits,
    },
}

impl QuadClasses {
    pub(super) fn new<E: Field + 'static>(
        witness: &PackedSignedDigits,
        count: usize,
        gpu_kernels: bool,
    ) -> Result<Self, AkitaError> {
        let gpu_kernels = gpu_kernels
            && std::any::TypeId::of::<E>()
                == std::any::TypeId::of::<jolt_field::Ext2<jolt_field::Prime64Offset59>>();
        #[cfg(akita_gpu)]
        if gpu_kernels
            && (1 << 20..=1 << 31).contains(&count)
            && witness.encoded_bytes().len() * 2 == count * 3
        {
            return Ok(Self::Packed {
                // SAFETY: This variant retains the immutable witness and drops the handle first.
                gpu: unsafe { packed::GpuLookup::new(witness.encoded_bytes()) }?,
                witness: witness.clone(),
            });
        }
        #[cfg(not(akita_gpu))]
        let _ = (witness, gpu_kernels);
        Ok(Self::Expanded(vec![0; count]))
    }

    pub(super) fn len(&self) -> usize {
        match self {
            Self::Expanded(classes) => classes.len(),
            #[cfg(akita_gpu)]
            Self::Packed { witness, .. } => witness.len() / 4,
        }
    }
}

#[cfg(akita_gpu)]
#[path = "packed_lookup_gpu.rs"]
mod packed;
