.macro akita_lookup dst, index, lane
    ldrh w\index, [x1, #(2 * \lane)]
    add x\index, x\index, #(4096 * \lane)
    ldr \dst, [x0, x\index, lsl #4]
.endm
    mov x4, #59
    dup v0.2d, x4
.p2align 4
2:
    akita_lookup q16, 4, 0
    akita_lookup q17, 5, 1
.if {group} >= 4
    akita_lookup q18, 6, 2
    akita_lookup q19, 7, 3
.endif
.if {group} == 8
    akita_lookup q20, 8, 4
    akita_lookup q21, 9, 5
    akita_lookup q22, 10, 6
    akita_lookup q23, 11, 7
    akita_sum v20, v20, v21
    akita_sum v22, v22, v23
    akita_sum v20, v20, v22
.endif
    akita_sum v16, v16, v17
.if {group} >= 4
    akita_sum v18, v18, v19
    akita_sum v16, v16, v18
.endif
.if {group} == 8
    akita_sum v16, v16, v20
.endif
    str q16, [x2], #16
    add x1, x1, #(2 * {group})
    subs x3, x3, #1
    b.ne 2b
.purgem akita_lookup
.purgem akita_sum
