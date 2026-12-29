.macro akita_collapse lo, hi, wraps
    umulh x9, \hi, x6
    mul x10, \hi, x6
    adds \lo, \lo, x10
    cinc x9, x9, cs
    madd x11, \wraps, x14, x6
    madd x11, x9, x6, x11
    adds \lo, \lo, x11
    sub x9, \lo, #59
    csel \lo, \lo, x9, cs
.endm
    mov x6, #59
    mov x14, #3481
    mov x15, xzr
    mov x16, xzr
    mov x17, xzr
    mov x20, xzr
    mov x21, xzr
    mov x22, xzr
    sub x4, x3, #1
.p2align 4
2:
    ldr q16, [x0], #16
    ldr q17, [x1], #16
    akita_product v16, v17, x15, x16, x17, x20, x21, x22
    subs x3, x3, #1
    b.ne 2b
    akita_collapse x15, x16, x17
    akita_collapse x20, x21, x22
    stp x15, x20, [x2], #16
3:
    ldp x7, x8, [x1, #-16]!
    mov x0, x15
    mov x5, x20
    mul x15, x7, x26
    umulh x16, x7, x26
    mul x20, x7, x27
    umulh x21, x7, x27
    mov x17, xzr
    mov x22, xzr
    akita_accumulate x8, x28, x15, x16, x17
    akita_accumulate x8, x26, x20, x21, x22
    akita_accumulate x0, x23, x15, x16, x17
    akita_accumulate x0, x24, x20, x21, x22
    akita_accumulate x5, x25, x15, x16, x17
    akita_accumulate x5, x23, x20, x21, x22
    akita_collapse x15, x16, x17
    akita_collapse x20, x21, x22
    stp x15, x20, [x2], #16
    subs x4, x4, #1
    b.ne 3b
.purgem akita_collapse
.purgem akita_accumulate
.purgem akita_product
