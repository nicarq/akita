    mov w4, #0x924
    dup v16.8h, w4
.p2align 4
2:
    ld3 {{v0.8b, v1.8b, v2.8b}}, [x0], #24
    zip1 v3.16b, v0.16b, v1.16b
    zip1 v4.16b, v1.16b, v2.16b
    bic v3.8h, #0xf0, lsl #8
    ushr v4.8h, v4.8h, #4
    zip1 v5.8h, v3.8h, v4.8h
    zip2 v6.8h, v3.8h, v4.8h
    eor v17.16b, v5.16b, v16.16b
    eor v18.16b, v6.16b, v16.16b
    xtn v0.8b, v5.8h
    shrn v1.8b, v5.8h, #3
    shrn v2.8b, v5.8h, #6
    shrn v3.8b, v5.8h, #8
    xtn2 v0.16b, v6.8h
    shrn2 v1.16b, v6.8h, #3
    shrn2 v2.16b, v6.8h, #6
    shrn2 v3.16b, v6.8h, #8
    shl v0.16b, v0.16b, #5
    shl v1.16b, v1.16b, #5
    shl v2.16b, v2.16b, #5
    shl v3.16b, v3.16b, #4
    stp q17, q18, [x2], #32
    sshr v0.16b, v0.16b, #5
    sshr v1.16b, v1.16b, #5
    sshr v2.16b, v2.16b, #5
    sshr v3.16b, v3.16b, #5
    st4 {{v0.16b, v1.16b, v2.16b, v3.16b}}, [x1], #64
    subs x3, x3, #1
    b.ne 2b
