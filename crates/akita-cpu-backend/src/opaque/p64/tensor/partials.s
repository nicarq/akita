    mov x6, #59
    mov x15, xzr
    mov x16, xzr
    mov x17, xzr
    mov x20, xzr
    mov x21, xzr
    mov x22, xzr
    mov x23, xzr
    mov x24, xzr
    mov x25, xzr
    mov x26, xzr
    mov x27, xzr
    mov x28, xzr
.p2align 4
2:
    ldrsb x7, [x0]
    ldrsb x8, [x0, #1]
    add x0, x0, #2
    ldp x9, x10, [x1], #16
    and x4, x6, x7, asr #63
    and x5, x6, x8, asr #63
    sub x7, x7, x4
    sub x8, x8, x5
    stp x7, x8, [x2], #16
    akita_accumulate x7, x9, x15, x16, x17
    akita_accumulate x7, x10, x20, x21, x22
    akita_accumulate x8, x9, x23, x24, x25
    akita_accumulate x8, x10, x26, x27, x28
    subs x3, x3, #1
    b.ne 2b
.purgem akita_accumulate
.purgem akita_product
