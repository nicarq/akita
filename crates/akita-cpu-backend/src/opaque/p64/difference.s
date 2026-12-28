.macro akita_difference dst, high, low
    cmhi v1.2d, \low\().2d, \high\().2d
    sub \dst\().2d, \high\().2d, \low\().2d
    and v1.16b, v1.16b, v0.16b
    sub \dst\().2d, \dst\().2d, v1.2d
.endm
