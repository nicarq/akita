    ldp q26, q27, [x6]
    movi v28.16b, #0
    movi v29.16b, #0
    sub x10, x4, #1
    mul x10, x10, x5
.p2align 4
2:
    mov x7, x3
3:
    ldp q0, q1, [x0], #32
    ldp q2, q3, [x0], #32
    ldp q4, q5, [x0], #32
    ldp q6, q7, [x0], #32
    mov x8, x4
    mov x9, x1
4:
    uzp1 v16.8h, v0.8h, v1.8h
    uzp1 v17.8h, v2.8h, v3.8h
    uzp1 v18.8h, v4.8h, v5.8h
    uzp1 v19.8h, v6.8h, v7.8h
    srshr v0.4s, v0.4s, #{width}
    srshr v1.4s, v1.4s, #{width}
    srshr v2.4s, v2.4s, #{width}
    srshr v3.4s, v3.4s, #{width}
    uzp1 v20.16b, v16.16b, v17.16b
    uzp1 v21.16b, v18.16b, v19.16b
    srshr v4.4s, v4.4s, #{width}
    srshr v5.4s, v5.4s, #{width}
    srshr v6.4s, v6.4s, #{width}
    srshr v7.4s, v7.4s, #{width}
    shl v22.16b, v20.16b, #(8-{width})
    shl v23.16b, v21.16b, #(8-{width})
    ushr v16.8h, v20.8h, #8
    ushr v17.8h, v21.8h, #8
    sshr v22.16b, v22.16b, #(8-{width})
    sshr v23.16b, v23.16b, #(8-{width})
    sli v20.8h, v16.8h, #{width}
    sli v21.8h, v17.8h, #{width}
    smin v28.16b, v28.16b, v22.16b
    smax v29.16b, v29.16b, v22.16b
    ushr v16.4s, v20.4s, #16
    ushr v17.4s, v21.4s, #16
    smin v28.16b, v28.16b, v23.16b
    smax v29.16b, v29.16b, v23.16b
    sli v20.4s, v16.4s, #(2*{width})
    sli v21.4s, v17.4s, #(2*{width})
    ushr v16.2d, v20.2d, #32
    ushr v17.2d, v21.2d, #32
    sli v20.2d, v16.2d, #(4*{width})
    sli v21.2d, v17.2d, #(4*{width})
    tbl v24.16b, {{v20.16b, v21.16b}}, v26.16b
.if {width} == 3
    str d24, [x9]
    ext v25.16b, v24.16b, v24.16b, #8
    str s25, [x9, #8]
.else
    str q24, [x9]
.if {width} > 4
    tbl v25.16b, {{v20.16b, v21.16b}}, v27.16b
.if {width} == 5
    str s25, [x9, #16]
.else
    str d25, [x9, #16]
.endif
.endif
.endif
    add x9, x9, x5
    subs x8, x8, #1
    b.ne 4b
    add x1, x1, #(4*{width})
    subs x7, x7, #1
    b.ne 3b
    add x1, x1, x10
    subs x2, x2, #1
    b.ne 2b
    sminv b28, v28.16b
    smaxv b29, v29.16b
    umov w11, v28.b[0]
    umov w12, v29.b[0]
