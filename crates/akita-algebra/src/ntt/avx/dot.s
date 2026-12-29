.macro akita_product even, odd, off, first
    vmovdqu ymm4, [{left} + {index}*4 + \off]
    vmovdqu ymm5, [{right} + {index}*4 + \off]
    vmovshdup ymm6, ymm4
    vmovshdup ymm7, ymm5
    .if \first
        vpmuldq \even, ymm4, ymm5
        vpmuldq \odd, ymm6, ymm7
    .else
        vpmuldq ymm4, ymm4, ymm5
        vpmuldq ymm6, ymm6, ymm7
        vpaddq \even, \even, ymm4
        vpaddq \odd, \odd, ymm6
    .endif
.endm
.macro akita_dot_pair row
    mov {left}, [{lhs} + 8*\row]
    mov {right}, [{rhs} + 8*\row]
    akita_product ymm0, ymm1, 0, (\row == 0)
    akita_product ymm2, ymm3, 32, (\row == 0)
.endm
.macro akita_mont_high x, tmp
    vpmuludq \tmp, \x, ymm15
    vpmuldq \tmp, \tmp, ymm14
    vpsubd \x, \x, \tmp
.endm
.macro akita_center x
    vpsrad ymm4, \x, 31
    vpsubd ymm5, \x, ymm14
    vpand ymm4, ymm4, ymm13
    vpminud \x, \x, ymm5
    vpaddd \x, \x, ymm4
.endm
.macro akita_accumulate even, odd, off
    vmovshdup \even, \even
    vpblendd \even, \even, \odd, 0xaa
    akita_center \even
    vpaddd \even, \even, [{acc} + {index}*4 + \off]
    akita_center \even
    vmovdqu [{acc} + {index}*4 + \off], \even
.endm
.p2align 4
2:
.irp row, 0,1,2,3,4,5
.if \row < {count}
    akita_dot_pair \row
.endif
.endr
akita_mont_high ymm0, ymm4
akita_mont_high ymm1, ymm5
akita_mont_high ymm2, ymm6
akita_mont_high ymm3, ymm7
akita_accumulate ymm0, ymm1, 0
akita_accumulate ymm2, ymm3, 32
add {index}, 16
cmp {index}, {d}
jb 2b
.purgem akita_product
.purgem akita_dot_pair
.purgem akita_mont_high
.purgem akita_center
.purgem akita_accumulate
