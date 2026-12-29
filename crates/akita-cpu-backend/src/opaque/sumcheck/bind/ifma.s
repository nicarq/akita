.macro akita_bind_four displacement
.if {scale}
    vmovdqu64 zmm0, [{output}]
    vmovdqu64 zmm1, [{input}]
.else
.if {lanes} == 1 || {lanes} == 2
    vmovdqu64 zmm2, [{input}]
    vmovdqu64 zmm3, [{input} + 64]
.if {lanes} == 1
    vshufi64x2 zmm0, zmm2, zmm3, 0x88
    vshufi64x2 zmm1, zmm2, zmm3, 0xdd
.else
    vshufi64x2 zmm0, zmm2, zmm3, 0x44
    vshufi64x2 zmm1, zmm2, zmm3, 0xee
.endif
.else
    vmovdqu64 zmm0, [{input} + \displacement]
    vmovdqu64 zmm1, [{input} + \displacement + 16 * {lanes}]
.endif
    vpcmpltuq k1, zmm1, zmm0
    vpsubq zmm1, zmm1, zmm0
    vpsubq zmm1 {{k1}}, zmm1, zmm16
.endif
    vpandq zmm4, zmm0, zmm18
    vpsrlq zmm5, zmm0, 52
    vpaddq zmm4, zmm4, zmm16
    vpandq zmm6, zmm1, zmm17
    vpsrlq zmm7, zmm1, 32
    vpshufd zmm2, zmm6, 0x4e
    vpshufd zmm3, zmm7, 0x4e
    vpxord zmm19, zmm19, zmm19
    vpmadd52huq zmm5, zmm6, zmm8
    vpmadd52luq zmm4, zmm6, zmm8
    vpmadd52luq zmm19, zmm6, zmm12
    vpmadd52huq zmm5, zmm2, zmm9
    vpmadd52luq zmm4, zmm2, zmm9
    vpmadd52luq zmm19, zmm2, zmm13
    vpmadd52huq zmm5, zmm7, zmm10
    vpmadd52luq zmm4, zmm7, zmm10
    vpmadd52luq zmm19, zmm7, zmm14
    vpmadd52huq zmm5, zmm3, zmm11
    vpmadd52luq zmm4, zmm3, zmm11
    vpmadd52luq zmm19, zmm3, zmm15
    vpaddq zmm5, zmm5, zmm19
    vpsrlq zmm6, zmm5, 12
    vpsllq zmm5, zmm5, 52
    vpmadd52luq zmm4, zmm6, zmm16
    vpaddq zmm0, zmm4, zmm5
    vpcmpnltuq k1, zmm0, zmm4
    vpsubq zmm0 {{k1}}, zmm0, zmm16
    vmovdqu64 [{output} + \displacement], zmm0
.endm

    vbroadcasti32x4 zmm8, [{factors}]
    vbroadcasti32x4 zmm9, [{factors} + 16]
    vbroadcasti32x4 zmm10, [{factors} + 32]
    vbroadcasti32x4 zmm11, [{factors} + 48]
    vpsrlq zmm12, zmm8, 52
    vpsrlq zmm13, zmm9, 52
    vpsrlq zmm14, zmm10, 52
    vpsrlq zmm15, zmm11, 52
    vpbroadcastq zmm16, {offset}
    vpternlogd zmm17, zmm17, zmm17, 0xff
    vpsrlq zmm18, zmm17, 12
    vpsrlq zmm17, zmm17, 32
.p2align 5
2:
    akita_bind_four 0
.if {scale}
    add {input}, 64
    add {output}, 64
.elseif {lanes} == 8
    akita_bind_four 64
    add {input}, 256
    add {output}, 128
.else
    add {input}, 128
    add {output}, 64
.endif
    dec {count}
    jnz 2b
.purgem akita_bind_four
