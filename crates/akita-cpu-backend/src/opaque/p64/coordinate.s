.macro akita_coordinate low, a, b, affine=1
    umulh x12, x9, \a
    mul x11, x9, \a
    umulh x14, x10, \b
    mul x13, x10, \b
.if \affine
    adds x11, x11, \low
    cinc x12, x12, cs
.endif
    adds x11, x11, x13
    adcs x12, x12, x14
    csel x13, x6, xzr, cs
    add x12, x12, x13
    umulh x14, x12, x6
    mul x13, x12, x6
    adds \low, x11, x13
    cinc x14, x14, cs
.endm

.macro akita_normalize dst
    fmov d1, x7
    mov v1.d[1], x8
    mov v2.s[1], w14
    mov v3.16b, v1.16b
    umlal v1.2d, v2.2s, v5.2s
    add v4.2d, v1.2d, v0.2d
    cmhi \dst\().2d, v3.2d, v4.2d
    bsl \dst\().16b, v4.16b, v1.16b
.endm
