.macro akita_accumulate a, b, lo, hi, wraps
    umulh x13, \a, \b
    mul x12, \a, \b
    adds \lo, \lo, x12
    adcs \hi, \hi, x13
    cinc \wraps, \wraps, cs
.endm

.macro akita_product left, right, r0, r1, r2, i0, i1, i2
    mov x7, \left\().d[0]
    mov x8, \left\().d[1]
    mov x9, \right\().d[0]
    mov x10, \right\().d[1]
    lsl x11, x10, #1
    add x12, x11, #59
    cmp x12, x10
    csel x11, x12, x11, lo
    akita_accumulate x7, x9, \r0, \r1, \r2
    akita_accumulate x7, x10, \i0, \i1, \i2
    akita_accumulate x8, x11, \r0, \r1, \r2
    akita_accumulate x8, x9, \i0, \i1, \i2
.endm
