.macro akita_half offset, one, leading, minus, two
    ldp q16, q17, [x0, #\offset]
    ldp q18, q19, [x1, #\offset]
    akita_difference v28, v18, v16
    akita_difference v29, v19, v17
    akita_mul v30, v16, v17
    akita_mul \one, v18, v19
    akita_mul \leading, v28, v29
    akita_sum \minus, v30, \leading
    akita_sum \two, \one, \leading
    akita_sum \minus, \minus, \minus
    akita_sum \two, \two, \two
    akita_difference \minus, \minus, \one
    akita_difference \two, \two, v30
.endm

    mov x6, #59
    dup v0.2d, x6
    movi v5.2s, #59
    akita_half 0, v20, v21, v22, v23
    akita_half 32, v24, v25, v26, v27
    akita_mul v16, v20, v24
    akita_mul v17, v21, v25
    akita_mul v18, v22, v26
    akita_mul v19, v23, v27
    stp q16, q17, [x5]
    stp q18, q19, [x5, #32]
.purgem akita_mul
.purgem akita_sum
.purgem akita_half
.purgem akita_difference
.purgem akita_coordinate
.purgem akita_normalize
