.macro akita_mul dst, a, b, addend=0
    mov x9, \a\().d[0]
    mov x10, \a\().d[1]
    mov x2, \b\().d[0]
    mov x3, \b\().d[1]
    lsl x4, x3, #1
    add x12, x4, #59
    cmp x12, x3
    csel x4, x12, x4, lo
.if \addend
    mov x7, \dst\().d[0]
    mov x8, \dst\().d[1]
.endif
    akita_coordinate x7, x2, x4, \addend
    fmov s2, w14
    akita_coordinate x8, x3, x2, \addend
    akita_normalize \dst
.endm
