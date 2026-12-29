pub(super) fn blocks(digits: &[i8], width: u8, output: &mut [u8]) -> usize {
    let count = digits.len() / 64;
    if count == 0 {
        return 0;
    }
    match width {
        3 => encode::<3>(digits, output, count),
        4 => encode::<4>(digits, output, count),
        5 => encode::<5>(digits, output, count),
        6 => encode::<6>(digits, output, count),
        7 => encode::<7>(digits, output, count),
        _ => return 0,
    }
    count
}

fn encode<const WIDTH: usize>(digits: &[i8], output: &mut [u8], count: usize) {
    const {
        assert!(WIDTH >= 3 && WIDTH <= 7);
    }
    assert!(count > 0 && count <= digits.len() / 64 && count <= output.len() / (8 * WIDTH));
    let indices = &const {
        let mut bytes = [0u8; 64];
        let mut i = 0;
        while i < 8 * WIDTH {
            bytes[i] = (8 * (i / WIDTH) + i % WIDTH) as u8;
            i += 1;
        }
        bytes
    };
    // SAFETY: The 64-byte shuffle table and both disjoint slices cover all
    // loads and stores. Each block reads 64 bytes and writes exactly 8*WIDTH.
    unsafe {
        core::arch::asm!(
            include_str!("encode.s"),
            width=const WIDTH,
            inout("x0") digits.as_ptr()=>_,inout("x1") output.as_mut_ptr()=>_,inout("x2") count=>_,
            in("x3") indices.as_ptr(),
            out("v0") _,out("v1") _,out("v2") _,out("v3") _,out("v4") _,out("v5") _,out("v6") _,out("v7") _,
            out("v16") _,out("v17") _,out("v18") _,out("v19") _,options(nostack)
        )
    }
}
