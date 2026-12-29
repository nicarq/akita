    mov x3, xzr
    mov x4, xzr
    mov x5, xzr
    mov x6, xzr
    mov x7, xzr
    mov x8, xzr
    mov x9, xzr
    mov x10, xzr
    mov x11, xzr
    mov x14, xzr
    mov x15, xzr
    mov x16, xzr
.p2align 4
2:
    ldp x17, x20, [x1], #16
    ldp x21, x22, [x0], #16
    ldp x23, x24, [x0], #16
    akita_accumulate x21, x17, x3, x4, x5
    akita_accumulate x22, x17, x6, x7, x8
    akita_accumulate x23, x20, x9, x10, x11
    akita_accumulate x24, x20, x14, x15, x16
    subs x2, x2, #1
    b.ne 2b
.purgem akita_accumulate
.purgem akita_product
