    mov x8, #59
    dup v24.2d, x4
    dup v25.2d, x8
.p2align 4
2:
    ldp q0, q1, [x0], #32
    ldp q2, q3, [x0], #32
    ldp q4, q5, [x0], #32
    ldp q6, q7, [x0], #32
    cmhi v16.2d, v0.2d, v24.2d
    cmhi v17.2d, v1.2d, v24.2d
    cmhi v18.2d, v2.2d, v24.2d
    cmhi v19.2d, v3.2d, v24.2d
    cmhi v20.2d, v4.2d, v24.2d
    cmhi v21.2d, v5.2d, v24.2d
    cmhi v22.2d, v6.2d, v24.2d
    cmhi v23.2d, v7.2d, v24.2d
    and v16.16b, v16.16b, v25.16b
    and v17.16b, v17.16b, v25.16b
    and v18.16b, v18.16b, v25.16b
    and v19.16b, v19.16b, v25.16b
    and v20.16b, v20.16b, v25.16b
    and v21.16b, v21.16b, v25.16b
    and v22.16b, v22.16b, v25.16b
    and v23.16b, v23.16b, v25.16b
    add v0.2d, v0.2d, v16.2d
    add v1.2d, v1.2d, v17.2d
    add v2.2d, v2.2d, v18.2d
    add v3.2d, v3.2d, v19.2d
    add v4.2d, v4.2d, v20.2d
    add v5.2d, v5.2d, v21.2d
    add v6.2d, v6.2d, v22.2d
    add v7.2d, v7.2d, v23.2d
    mov x6, x1
    mov x7, x3
3:
    uzp1 v16.4s, v0.4s, v1.4s
    uzp1 v17.4s, v2.4s, v3.4s
    uzp1 v18.4s, v4.4s, v5.4s
    uzp1 v19.4s, v6.4s, v7.4s
    srshr v0.2d, v0.2d, #{width}
    srshr v1.2d, v1.2d, #{width}
    srshr v2.2d, v2.2d, #{width}
    srshr v3.2d, v3.2d, #{width}
    uzp1 v20.8h, v16.8h, v17.8h
    uzp1 v21.8h, v18.8h, v19.8h
    srshr v4.2d, v4.2d, #{width}
    srshr v5.2d, v5.2d, #{width}
    srshr v6.2d, v6.2d, #{width}
    srshr v7.2d, v7.2d, #{width}
    uzp1 v22.16b, v20.16b, v21.16b
.if {width} < 8
    shl v22.16b, v22.16b, #(8-{width})
    sshr v22.16b, v22.16b, #(8-{width})
.endif
    str q22, [x6]
    add x6, x6, x2
    subs x7, x7, #1
    b.ne 3b
    add x1, x1, #16
    subs x5, x5, #1
    b.ne 2b
