.macro montgomery_four input, low, high, factor
    mul \factor\().4s, \input\().4s, v6.4s
    smull \low\().2d, \input\().2s, v5.2s
    smull2 \high\().2d, \input\().4s, v5.4s
    smlsl \low\().2d, \factor\().2s, v4.2s
    smlsl2 \high\().2d, \factor\().4s, v4.4s
    uzp2 \input\().4s, \low\().4s, \high\().4s
.endm
    dup v4.4s, w4
    dup v5.4s, w5
    dup v6.4s, w6
.p2align 4
2:
    ldp q0, q1, [x0], #32
    ldp q2, q3, [x0], #32
    montgomery_four v0, v16, v17, v18
    montgomery_four v1, v19, v20, v21
    montgomery_four v2, v22, v23, v24
    montgomery_four v3, v25, v26, v27
    stp q0, q1, [x1], #32
    stp q2, q3, [x1], #32
    stp q0, q1, [x2], #32
    stp q2, q3, [x2], #32
    subs x3, x3, #1
    b.ne 2b
.purgem montgomery_four
