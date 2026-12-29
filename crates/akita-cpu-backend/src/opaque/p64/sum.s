.macro akita_sum dst, a, b
    add v6.2d, \a\().2d, \b\().2d
    add v7.2d, v6.2d, v0.2d
    cmhi \dst\().2d, \a\().2d, v7.2d
    bsl \dst\().16b, v7.16b, v6.16b
.endm
