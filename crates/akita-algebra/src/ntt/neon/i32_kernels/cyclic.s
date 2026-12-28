.macro weighted_digit x, factor, approx, result
    sqrdmulh v31.4s, \x\().4s, \approx\().4s
    mov \result\().16b, v28.16b
    mla \result\().4s, \x\().4s, \factor\().4s
    mls \result\().4s, v31.4s, v28.4s
.endm
    add x6, x2, #128
    add x7, x3, #128
    mov x8, x2
    mov x9, x3
    mov x10, #4
.p2align 4
2:
    ldr d0, [x1]
    ldr d1, [x1, #32]
    ldr d2, [x1, #64]
    ldr d3, [x1, #96]
    add x1, x1, #8
    saddl v4.8h, v0.8b, v2.8b
    saddl v5.8h, v1.8b, v3.8b
    ssubl v6.8h, v0.8b, v2.8b
    ssubl v7.8h, v1.8b, v3.8b
    saddl v0.4s, v4.4h, v5.4h
    saddl2 v1.4s, v4.8h, v5.8h
    ssubl v2.4s, v4.4h, v5.4h
    ssubl2 v3.4s, v4.8h, v5.8h
    ld2 {{v16.4s,v17.4s}}, [x8], #32
    ld2 {{v18.4s,v19.4s}}, [x9], #32
    weighted_digit v0, v26, v27, v20
    weighted_digit v1, v26, v27, v21
    weighted_digit v2, v16, v18, v22
    ld2 {{v16.4s,v17.4s}}, [x8], #32
    ld2 {{v18.4s,v19.4s}}, [x9], #32
    weighted_digit v3, v16, v18, v23
    stp q20, q21, [x0]
    stp q22, q23, [x0, #128]
    sshll v0.4s, v6.4h, #0
    sshll2 v1.4s, v6.8h, #0
    sshll v2.4s, v7.4h, #0
    sshll2 v3.4s, v7.8h, #0
    ldp q16, q17, [x2], #32
    ldp q18, q19, [x3], #32
    mul v4.4s, v0.4s, v16.4s
    mul v5.4s, v1.4s, v17.4s
    sqrdmulh v0.4s, v0.4s, v18.4s
    sqrdmulh v1.4s, v1.4s, v19.4s
    ldp q16, q17, [x6], #32
    ldp q18, q19, [x7], #32
    mul v6.4s, v2.4s, v16.4s
    mul v7.4s, v3.4s, v17.4s
    sqrdmulh v2.4s, v2.4s, v18.4s
    sqrdmulh v3.4s, v3.4s, v19.4s
    mls v4.4s, v0.4s, v28.4s
    mls v5.4s, v1.4s, v28.4s
    mls v6.4s, v2.4s, v28.4s
    mls v7.4s, v3.4s, v28.4s
    ldp q16, q17, [x4], #32
    ldp q18, q19, [x5], #32
    add v0.4s, v4.4s, v6.4s
    add v1.4s, v5.4s, v7.4s
    sub v2.4s, v4.4s, v6.4s
    sub v3.4s, v5.4s, v7.4s
    add v4.4s, v0.4s, v29.4s
    add v5.4s, v1.4s, v29.4s
    umin v0.4s, v0.4s, v4.4s
    umin v1.4s, v1.4s, v5.4s
    weighted_digit v2, v16, v18, v22
    weighted_digit v3, v17, v19, v23
    stp q0, q1, [x0, #256]
    stp q22, q23, [x0, #384]
    add x0, x0, #32
    subs x10, x10, #1
    b.ne 2b
.purgem weighted_digit
