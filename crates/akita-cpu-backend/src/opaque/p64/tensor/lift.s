.p2align 4
2:
    ld2 {{ v0.16b, v1.16b }}, [x0], #32
    ld2 {{ v2.16b, v3.16b }}, [x0], #32
    add v4.16b, v1.16b, v3.16b
    sub v5.16b, v3.16b, v1.16b
    stp q0, q4, [x1], #32
    stp q2, q5, [x1], #32
    subs x2, x2, #1
    b.ne 2b
