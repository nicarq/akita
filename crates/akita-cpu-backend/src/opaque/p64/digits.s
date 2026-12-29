    mov x5, xzr
    mov x6, xzr
    mov x7, xzr
    mov x8, xzr
.p2align 4
2:
    ldp x9, x10, [x0], #16
    and x11, x1, x3
    eor x11, x11, x4
    lsr x1, x1, x2
    mul x12, x9, x11
    umulh x13, x9, x11
    mul x14, x10, x11
    umulh x15, x10, x11
    adds x5, x5, x12
    adc x6, x6, x13
    adds x7, x7, x14
    adc x8, x8, x15
    subs x16, x16, #1
    b.ne 2b
