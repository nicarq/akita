.macro akita_add_wide lo, hi, carry
    adds \lo, \lo, x27
    adcs \hi, \hi, x28
    cinc \carry, \carry, cs
.endm

.macro akita_square a, b, r0, r1, r2, i0, i1, i2
    umulh x28, \a, \a
    mul x27, \a, \a
    akita_add_wide \r0, \r1, \r2
    umulh x28, \a, \b
    mul x27, \a, \b
    akita_add_wide \i0, \i1, \i2
    umulh x28, \b, \b
    mul x27, \b, \b
    akita_add_wide \r0, \r1, \r2
    akita_add_wide \r0, \r1, \r2
.endm

.irp reg,x3,x4,x5,x6,x7,x8,x9,x10,x11,x12,x13,x14,x15,x16,x17,x20,x21,x22
    mov \reg, xzr
.endr
.p2align 4
2:
    ldp x23, x24, [x0]
    ldp x25, x26, [x0, #16]
    add x0, x0, #32
    akita_square x23, x24, x3, x4, x5, x6, x7, x8
    akita_square x25, x26, x9, x10, x11, x12, x13, x14
    subs x25, x25, x23
    sub x27, x25, #59
    csel x25, x27, x25, lo
    subs x26, x26, x24
    sub x27, x26, #59
    csel x26, x27, x26, lo
    akita_square x25, x26, x15, x16, x17, x20, x21, x22
    subs x1, x1, #1
    b.ne 2b

    stp x3, x4, [x2]
    stp x5, x6, [x2, #16]
    stp x7, x8, [x2, #32]
    stp x9, x10, [x2, #48]
    stp x11, x12, [x2, #64]
    stp x13, x14, [x2, #80]
    stp x15, x16, [x2, #96]
    stp x17, x20, [x2, #112]
    stp x21, x22, [x2, #128]
.purgem akita_square
.purgem akita_add_wide
