    mov x6, #59
    dup v0.2d, x6
    movi v5.2s, #59
    ldp x2, x3, [x3]
    ldp x4, x15, [x4]
.p2align 4
2:
    ldp x9, x10, [x0], #16
    akita_coordinate x7, x2, x4, 0
    fmov s2, w14
    akita_coordinate x8, x3, x15, 0
    akita_normalize v16
    str q16, [x1], #16
    subs x16, x16, #1
    b.ne 2b
.purgem akita_coordinate
.purgem akita_normalize
