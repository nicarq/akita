use super::SignedDigitBounds;

#[target_feature(enable = "neon")]
pub(super) unsafe fn encode<const D: usize>(
    rows: &[[i32; D]],
    levels: usize,
    width: u8,
    output: &mut [u8],
) -> SignedDigitBounds {
    match width {
        3 => encode_width::<D, 3>(rows, levels, output),
        4 => encode_width::<D, 4>(rows, levels, output),
        5 => encode_width::<D, 5>(rows, levels, output),
        6 => encode_width::<D, 6>(rows, levels, output),
        _ => unreachable!("checked centered encoding width"),
    }
}

#[target_feature(enable = "neon")]
fn encode_width<const D: usize, const WIDTH: usize>(
    rows: &[[i32; D]],
    levels: usize,
    output: &mut [u8],
) -> SignedDigitBounds {
    let stride = D / 8 * WIDTH;
    assert!(!rows.is_empty() && D > 0 && D.is_multiple_of(32) && levels > 0);
    assert_eq!(
        stride
            .checked_mul(levels)
            .and_then(|n| n.checked_mul(rows.len())),
        Some(output.len())
    );
    let gather = &const {
        let mut indices = [0u8; 32];
        let mut i = 0;
        while i < 4 * WIDTH {
            indices[i] = (8 * (i / WIDTH) + i % WIDTH) as u8;
            i += 1;
        }
        indices
    };
    let (min, max): (u32, u32);
    // SAFETY: Each row consists of complete groups of 32 i32 inputs. Each
    // level stores 4*WIDTH bytes per group in its own stride. The checked
    // output extent and 32-byte shuffle table cover every access.
    unsafe {
        core::arch::asm!(
            include_str!("centered.s"),width=const WIDTH,
            inout("x0") rows.as_ptr()=>_,inout("x1") output.as_mut_ptr()=>_,
            inout("x2") rows.len()=>_,in("x3") D/32,in("x4") levels,in("x5") stride,
            in("x6") gather.as_ptr(),out("x7") _,out("x8") _,out("x9") _,out("x10") _,
            out("w11") min,out("w12") max,
            out("v0") _,out("v1") _,out("v2") _,out("v3") _,out("v4") _,out("v5") _,out("v6") _,out("v7") _,
            out("v16") _,out("v17") _,out("v18") _,out("v19") _,out("v20") _,out("v21") _,out("v22") _,out("v23") _,
            out("v24") _,out("v25") _,out("v26") _,out("v27") _,out("v28") _,out("v29") _,
            options(nostack)
        );
    }
    SignedDigitBounds {
        negative_abs_max: (min as i8).unsigned_abs(),
        positive_max: max as u8,
    }
}
