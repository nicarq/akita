.macro p64_add dst, left, right, sum, raised
    add \sum\().2d, \left\().2d, \right\().2d
    add \raised\().2d, \sum\().2d, v7.2d
    cmhi \dst\().2d, \left\().2d, \raised\().2d
    bsl \dst\().16b, \raised\().16b, \sum\().16b
.endm
.macro p64_accumulate a, b
.if {twice}
    p64_add \b, \b, \b, v4, v5
.endif
.if {subtract}
    cmhi v4.2d, \b\().2d, \a\().2d
    sub \a\().2d, \a\().2d, \b\().2d
    and v4.16b, v4.16b, v7.16b
    sub \a\().2d, \a\().2d, v4.2d
.else
    p64_add \a, \a, \b, v4, v5
.endif
.endm
    dup v7.2d, x3
.p2align 4
2:
    ldp q0, q1, [x0]
    ldp q2, q3, [x1], #32
    p64_accumulate v0, v2
    p64_accumulate v1, v3
    stp q0, q1, [x0], #32
    subs x2, x2, #1
    b.ne 2b
.purgem p64_accumulate
.purgem p64_add
