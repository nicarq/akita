.macro akita_zip_bits lane, half, bits
    ushr v4.\lane, v0.\lane, #\half
    ushr v5.\lane, v1.\lane, #\half
    ushr v6.\lane, v2.\lane, #\half
    ushr v7.\lane, v3.\lane, #\half
    sli v0.\lane, v4.\lane, #\bits
    sli v1.\lane, v5.\lane, #\bits
    sli v2.\lane, v6.\lane, #\bits
    sli v3.\lane, v7.\lane, #\bits
.endm
    ldp q16, q17, [x3]
    ldp q18, q19, [x3, #32]
.p2align 4
2:
    ldp q0, q1, [x0], #32
    ldp q2, q3, [x0], #32
    akita_zip_bits 8h, 8, {width}
    akita_zip_bits 4s, 16, (2*{width})
    akita_zip_bits 2d, 32, (4*{width})
    tbl v4.16b, {{v0.16b, v1.16b, v2.16b, v3.16b}}, v16.16b
    tbl v5.16b, {{v0.16b, v1.16b, v2.16b, v3.16b}}, v17.16b
.if {width} >= 5
    tbl v6.16b, {{v0.16b, v1.16b, v2.16b, v3.16b}}, v18.16b
.endif
.if {width} == 7
    tbl v7.16b, {{v0.16b, v1.16b, v2.16b, v3.16b}}, v19.16b
.endif
.if {width} == 3
    str q4, [x1], #16
    str d5, [x1], #8
.else
    stp q4, q5, [x1], #32
.if {width} == 5
    str d6, [x1], #8
.elseif {width} >= 6
    str q6, [x1], #16
.if {width} == 7
    str d7, [x1], #8
.endif
.endif
.endif
    subs x2, x2, #1
    b.ne 2b
.purgem akita_zip_bits
