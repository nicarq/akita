    fmov d6, x5
    mov x6, #59
    dup v0.2d, x6
    movi v5.2s, #59
    movi v28.2d, #0
    movi v29.2d, #0
    mov x16, xzr
    mov x17, xzr
    mov x5, xzr
    mov x20, xzr
    mov x21, xzr
    mov x22, xzr
    mov x23, xzr
    mov x24, xzr
    mov x25, xzr
    mov x26, xzr
    mov x27, xzr
    mov x28, xzr
.if {quartic}
    mov x7, #5
    fmov d24, x7
    mov x7, #7
    fmov d25, x7
    mov x7, #21
    fmov d26, x7
    mov x7, #16
    fmov d27, x7
.endif
.p2align 4
2:
    ldp q16, q17, [x0], #32
    ldr q18, [x1], #16
    akita_difference v19, v17, v16
.if {quartic}
    akita_difference v20, v16, v24
    akita_mul v21, v20, v20
    akita_mul v22, v18, v19
    akita_difference v23, v21, v26
    akita_mul v23, v23, v20
    akita_difference v23, v23, v27
    akita_mul v16, v22, v19
    akita_mul v28, v23, v22, 1
    akita_difference v21, v21, v25
    akita_mul v17, v16, v19
    akita_mul v29, v21, v16, 1
    akita_product v20, v17, x16, x17, x5, x20, x21, x22
    akita_product v19, v17, x23, x24, x25, x26, x27, x28
.else
    akita_mul v16, v16, v16, 1
    akita_mul v19, v19, v19
    akita_product v16, v18, x16, x17, x5, x20, x21, x22
    akita_product v19, v18, x23, x24, x25, x26, x27, x28
.endif
    subs x15, x15, #1
    b.ne 2b
    mov x6, x5
    fmov x5, d6
    stp q28, q29, [x5]
.purgem akita_product
.purgem akita_accumulate
.purgem akita_difference
.purgem akita_coordinate
.purgem akita_normalize
.purgem akita_mul
