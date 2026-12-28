    add x0, x0, x4
.p2align 4
2:
    ldp q16, q17, [x1]
    ldp q18, q19, [x1, #32]
    ldp q20, q21, [x1, #64]
    ldp q22, q23, [x1, #96]
    mov x5, x2
    mov x6, x3
3:
    ldrh w7, [x5], #2
.if {full}
    and x8, x7, #0xff00
    sub x8, x0, x8, lsr #4
.else
    sub x8, x0, x7, lsr #8
.endif
    dup v4.16b, w7
    ldp q0, q1, [x8]
    ldp q2, q3, [x8, #32]
    smlal v16.8h, v0.8b, v4.8b
    smlal2 v17.8h, v0.16b, v4.16b
    smlal v18.8h, v1.8b, v4.8b
    smlal2 v19.8h, v1.16b, v4.16b
    smlal v20.8h, v2.8b, v4.8b
    smlal2 v21.8h, v2.16b, v4.16b
    smlal v22.8h, v3.8b, v4.8b
    smlal2 v23.8h, v3.16b, v4.16b
    subs x6, x6, #1
    b.ne 3b
.if {full}
    ldr d5, [x9], #8
    dup v6.8h, v5.h[0]
    add v16.8h, v16.8h, v6.8h
    add v17.8h, v17.8h, v6.8h
    dup v6.8h, v5.h[1]
    add v18.8h, v18.8h, v6.8h
    add v19.8h, v19.8h, v6.8h
    dup v6.8h, v5.h[2]
    add v20.8h, v20.8h, v6.8h
    add v21.8h, v21.8h, v6.8h
    dup v6.8h, v5.h[3]
    add v22.8h, v22.8h, v6.8h
    add v23.8h, v23.8h, v6.8h
.endif
    stp q16, q17, [x1], #32
    stp q18, q19, [x1], #32
    stp q20, q21, [x1], #32
    stp q22, q23, [x1], #32
    add x0, x0, #64
    subs x4, x4, #64
    b.ne 2b
