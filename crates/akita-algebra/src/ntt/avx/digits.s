.macro akita_roots table, quotient, offset
    vmovdqu ymm8, [\table + {index}*4 + \offset]
    vmovdqu ymm9, [\quotient + {index}*4 + \offset]
    vmovshdup ymm11, ymm8
    vmovshdup ymm12, ymm9
.endm
.macro akita_multiply x
    vmovshdup ymm10, \x
    vpmuludq ymm7, ymm9, \x
    vpmuludq ymm13, ymm12, ymm10
    vpmuldq \x, \x, ymm8
    vpmuldq ymm10, ymm10, ymm11
    vpmuldq ymm7, ymm7, ymm15
    vpmuldq ymm13, ymm13, ymm15
    vpsubd \x, \x, ymm7
    vpsubd ymm10, ymm10, ymm13
    vmovshdup \x, \x
    vpblendd \x, \x, ymm10, 0xaa
.endm
.macro akita_digit x, quarter
    vpmovsxbd \x, qword ptr [{digits} + {index} + {quarter}*\quarter]
    akita_roots {psi}, {psi_q}, {size}*\quarter
    akita_multiply \x
.endm
.macro akita_fold x, a, b
    vpaddd \x, \a, \b
    vpaddd ymm7, \x, ymm14
    vpminud \x, \x, ymm7
.endm
vpbroadcastd ymm15, dword ptr [{p}]
vpaddd ymm14, ymm15, ymm15
.p2align 4
2:
    akita_digit ymm0, 0
    akita_digit ymm2, 2
    akita_digit ymm1, 1
    akita_digit ymm3, 3
    akita_fold ymm4, ymm0, ymm2
    akita_fold ymm5, ymm1, ymm3
    vpsubd ymm0, ymm0, ymm2
    vpsubd ymm1, ymm1, ymm3
    akita_roots {w}, {w_q}, 2*{size}-4
    akita_multiply ymm0
    akita_roots {w}, {w_q}, 3*{size}-4
    akita_multiply ymm1
    vpaddd ymm2, ymm4, ymm5
    vpsubd ymm3, ymm2, ymm14
    vpminud ymm2, ymm2, ymm3
    vmovdqu [{a} + {index}*4], ymm2
    vpsubd ymm4, ymm4, ymm5
    akita_roots {w}, {w_q}, {size}-4
    akita_multiply ymm4
    akita_fold ymm6, ymm0, ymm1
    vpsubd ymm0, ymm0, ymm1
    akita_multiply ymm0
    vmovdqu [{a} + {index}*4 + {size}], ymm4
    vmovdqu [{a} + {index}*4 + 2*{size}], ymm6
    vmovdqu [{a} + {index}*4 + 3*{size}], ymm0
    add {index}, 8
    cmp {index}, {quarter}
    jb 2b
.purgem akita_roots
.purgem akita_multiply
.purgem akita_digit
.purgem akita_fold
