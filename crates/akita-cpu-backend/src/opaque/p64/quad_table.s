    mov x3, #59
    dup v0.2d, x3
    mov x3, #64
.p2align 4
2:
    ldr q1, [x1], #16
    mov x4, x0
    mov x5, #16
3:
    ldp q16, q17, [x4], #32
    ldp q18, q19, [x4], #32
    akita_sum v16, v16, v1
    akita_sum v17, v17, v1
    akita_sum v18, v18, v1
    akita_sum v19, v19, v1
    stp q16, q17, [x2], #32
    stp q18, q19, [x2], #32
    subs x5, x5, #1
    b.ne 3b
    subs x3, x3, #1
    b.ne 2b
.purgem akita_sum
