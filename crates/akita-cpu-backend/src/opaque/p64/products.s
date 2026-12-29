    mov x6, #59
    dup v0.2d, x6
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
    ldp q16, q18, [x0], #32
    ldp q17, q19, [x1], #32
    akita_difference v20, v18, v16
    akita_difference v21, v19, v17
    akita_product v16, v17, x15, x16, x17, x20, x21, x22
    akita_product v20, v21, x23, x24, x25, x26, x27, x28
    subs x2, x2, #1
    b.ne 2b

.purgem akita_difference
.purgem akita_accumulate
.purgem akita_product
