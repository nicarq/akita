.macro akita_pair dst, left, right
.if {scale}
    ldp x7, x8, [x5, #\left]
    ldp x9, x10, [x0, #\right]
.else
    ldp x7, x8, [x0, #\left]
    ldp x9, x10, [x0, #\right]
    subs x9, x9, x7
    sub x11, x9, #59
    csel x9, x11, x9, lo
    subs x10, x10, x8
    sub x11, x10, #59
    csel x10, x11, x10, lo
.endif
    akita_coordinate x7, x2, x4
    fmov s2, w14
    akita_coordinate x8, x3, x2
    akita_normalize \dst
.endm

    mov x6, #59
    dup v0.2d, x6
    movi v5.2s, #59
.p2align 4
2:
.if {scale}
    akita_pair v16, 0, 0
    akita_pair v17, 16, 16
.elseif {lanes} == 1
    akita_pair v16, 0, 16
    akita_pair v17, 32, 48
.elseif {lanes} == 2
    akita_pair v16, 0, 32
    akita_pair v17, 16, 48
.elseif {lanes} == 8
    akita_pair v16, 0, 128
    akita_pair v17, 16, 144
    akita_pair v18, 32, 160
    akita_pair v19, 48, 176
    stp q16, q17, [x5], #32
    stp q18, q19, [x5], #32
    akita_pair v16, 64, 192
    akita_pair v17, 80, 208
    akita_pair v18, 96, 224
    akita_pair v19, 112, 240
.else
    akita_pair v16, 0, 64
    akita_pair v17, 16, 80
    akita_pair v18, 32, 96
    akita_pair v19, 48, 112
.endif
    add x0, x0, #{stride}
    stp q16, q17, [x5], #32
.if {lanes} >= 4
    stp q18, q19, [x5], #32
.endif
    subs x1, x1, #1
    b.ne 2b
.purgem akita_coordinate
.purgem akita_pair
.purgem akita_normalize
