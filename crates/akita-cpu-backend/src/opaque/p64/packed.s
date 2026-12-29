.p2align 4
2:
    ldr w4, [x1]
.if {width} == 5
    ldrb w5, [x1, #4]
.else
    ldrh w5, [x1, #4]
.endif
    orr x4, x4, x5, lsl #32
    ubfx x5, x4, #0, #(2 * {width})
    ubfx x6, x4, #(2 * {width}), #(2 * {width})
    ubfx x7, x4, #(4 * {width}), #(2 * {width})
    ubfx x8, x4, #(6 * {width}), #(2 * {width})
    ldr q0, [x0, x5, lsl #4]
    ldr q1, [x0, x6, lsl #4]
    ldr q2, [x0, x7, lsl #4]
    ldr q3, [x0, x8, lsl #4]
    stp q0, q1, [x2], #32
    stp q2, q3, [x2], #32
    add x1, x1, #{width}
    subs x3, x3, #1
    b.ne 2b
