.macro dot_pair lhs, rhs, low, high
    ldp q0, q1, [\lhs], #32
    ldp q2, q3, [\rhs], #32
    \low v16.2d, v0.2s, v2.2s
    \high v17.2d, v0.4s, v2.4s
    \low v18.2d, v1.2s, v3.2s
    \high v19.2d, v1.4s, v3.4s
.endm
.macro reduce_dot lo, hi, dst, acc
    uzp1 v4.4s, \lo\().4s, \hi\().4s
    mul v4.4s, v4.4s, v21.4s
    smlsl \lo\().2d, v4.2s, v20.2s
    smlsl2 \hi\().2d, v4.4s, v20.4s
    uzp2 \dst\().4s, \lo\().4s, \hi\().4s
    sqrdmulh v4.4s, \dst\().4s, v22.4s
    mls \dst\().4s, v4.4s, v20.4s
    add \dst\().4s, \dst\().4s, \acc\().4s
    add v4.4s, \dst\().4s, v23.4s
    umin \dst\().4s, \dst\().4s, v4.4s
    sub v4.4s, \dst\().4s, v20.4s
    umin \dst\().4s, \dst\().4s, v4.4s
.endm
    ldp x4, x5, [x1]
    ldp x6, x7, [x2]
    ldp x8, x9, [x1, #16]
    ldp x10, x11, [x2, #16]
.if {terms} == 6
    ldp x12, x13, [x1, #32]
    ldp x14, x15, [x2, #32]
.else
    ldr x12, [x1, #32]
    ldr x14, [x2, #32]
.endif
.p2align 4
2:
    ldp q24, q25, [x0]
    dot_pair x4, x6, smull, smull2
    dot_pair x5, x7, smlal, smlal2
    dot_pair x8, x10, smlal, smlal2
    dot_pair x9, x11, smlal, smlal2
    dot_pair x12, x14, smlal, smlal2
.if {terms} == 6
    dot_pair x13, x15, smlal, smlal2
.endif
    reduce_dot v16, v17, v5, v24
    reduce_dot v18, v19, v6, v25
    stp q5, q6, [x0], #32
    subs x3, x3, #1
    b.ne 2b
.purgem reduce_dot
.purgem dot_pair
