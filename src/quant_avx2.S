# quant_avx2.S — AVX2 Q4_0 x Q8_0 kernels for EPYC Zen2
#
# The only non-Fortran source file in the project. Provides vpmaddubsw
# which no compiler auto-generates (see docs/15-simd-fortran.md).
#
# All functions use System V AMD64 ABI.
# Requires: AVX2, FMA, F16C (all present on Zen2 / EPYC 7402).

    .text

# ---------------------------------------------------------------
# q4_0_dot_q8_0_avx2
#
# Dot product of one Q4_0 row (raw blocks) with Q8_0 quantized vector.
# Reads Q4_0 blocks directly (18 bytes: 2 FP16 scale + 16 nibble bytes).
# Uses vcvtph2ps for FP16, vpsignb+vpmaddubsw for signed int8 dot.
#
#   float q4_0_dot_q8_0_avx2(
#       rdi = const void*   q4_row,  nb * 18 bytes (raw Q4_0 blocks)
#       rsi = const int8_t* q8_qs,   nb * 32 bytes (Q8_0 quantized values)
#       rdx = const float*  q8_d,    nb floats     (Q8_0 per-block scales)
#       ecx = int nb)                number of 32-element blocks
#   Returns: xmm0 = float dot product
# ---------------------------------------------------------------
    .globl  q4_0_dot_q8_0_avx2
    .type   q4_0_dot_q8_0_avx2, @function
    .p2align 4

q4_0_dot_q8_0_avx2:
    vxorps          %ymm0, %ymm0, %ymm0
    testl           %ecx, %ecx
    jle             .Ldot_hsum

    # Load constants into registers — avoid memory loads inside the loop
    vpbroadcastb    .Lnibble_mask(%rip), %ymm6
    vpbroadcastb    .Leight_byte(%rip), %ymm7

    xorl            %eax, %eax

    .p2align 4
.Ldot_loop:
    # Prefetch next Q4_0 block (18 bytes ahead) into L1
    prefetcht0      18(%rdi)

    # --- Q4_0 scale: FP16 → FP32 via vcvtph2ps (F16C) ---
    movzwl          (%rdi), %r8d
    vmovd           %r8d, %xmm1
    vcvtph2ps       %xmm1, %xmm1
    vmulss          (%rdx), %xmm1, %xmm1
    vbroadcastss    %xmm1, %ymm1

    # --- Unpack 16 nibble bytes → 32 signed int8 [-8,+7] ---
    vmovdqu         2(%rdi), %xmm2
    vpsrlw          $4, %xmm2, %xmm3
    vinserti128     $1, %xmm3, %ymm2, %ymm2
    vpand           %ymm6, %ymm2, %ymm2
    vpsubb          %ymm7, %ymm2, %ymm2

    # --- Load Q8_0 and apply sign trick for vpmaddubsw ---
    vmovdqu         (%rsi), %ymm3
    vpabsb          %ymm2, %ymm4
    vpsignb         %ymm2, %ymm3, %ymm3

    # --- 32 x (uint8 * int8) → 16 x int16 → 8 x int32 → 8 x float ---
    vpmaddubsw      %ymm3, %ymm4, %ymm2
    vpmaddwd        .Lones_i16(%rip), %ymm2, %ymm2
    vcvtdq2ps       %ymm2, %ymm2

    # acc += scale * products
    vfmadd231ps     %ymm1, %ymm2, %ymm0

    # Advance
    addq            $18, %rdi
    addq            $32, %rsi
    addq            $4, %rdx
    incl            %eax
    cmpl            %ecx, %eax
    jl              .Ldot_loop

.Ldot_hsum:
    vextractf128    $1, %ymm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vmovhlps        %xmm0, %xmm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vmovshdup       %xmm0, %xmm1
    vaddss          %xmm1, %xmm0, %xmm0
    vzeroupper
    ret

# ---------------------------------------------------------------
# fp16_to_f32_row
#
# Batch-decode FP16 scales from Q4_0 blocks (stride 18) into F32 array.
# Unblocks the Fortran int-accum path by eliminating the software FP16
# decode bottleneck.
#
#   void fp16_to_f32_row(
#       rdi = const void* q4_row,   nb * 18 bytes (raw Q4_0 blocks)
#       rsi = float*      out,      nb floats output
#       edx = int nb)               number of blocks
# ---------------------------------------------------------------
    .globl  fp16_to_f32_row
    .type   fp16_to_f32_row, @function
    .p2align 4

fp16_to_f32_row:
    testl           %edx, %edx
    jle             .Lfp16_done
    xorl            %eax, %eax

    # Try 4-at-a-time if nb >= 4
    cmpl            $4, %edx
    jl              .Lfp16_scalar

    movl            %edx, %ecx
    andl            $-4, %ecx                    # nb rounded down to multiple of 4

    .p2align 4
.Lfp16_vec4:
    # Load 4 FP16 scales at stride 18
    movzwl          (%rdi), %r8d
    movzwl          18(%rdi), %r9d
    movzwl          36(%rdi), %r10d
    movzwl          54(%rdi), %r11d
    vmovd           %r8d, %xmm0
    vpinsrw         $1, %r9d, %xmm0, %xmm0
    vpinsrw         $2, %r10d, %xmm0, %xmm0
    vpinsrw         $3, %r11d, %xmm0, %xmm0
    vcvtph2ps       %xmm0, %xmm0                # 4 FP16 → 4 FP32
    vmovups         %xmm0, (%rsi)

    addq            $72, %rdi                    # 4 * 18
    addq            $16, %rsi                    # 4 * 4
    addl            $4, %eax
    cmpl            %ecx, %eax
    jl              .Lfp16_vec4

    cmpl            %edx, %eax
    jge             .Lfp16_done

.Lfp16_scalar:
    movzwl          (%rdi), %r8d
    vmovd           %r8d, %xmm0
    vcvtph2ps       %xmm0, %xmm0
    vmovss          %xmm0, (%rsi)
    addq            $18, %rdi
    addq            $4, %rsi
    incl            %eax
    cmpl            %edx, %eax
    jl              .Lfp16_scalar

.Lfp16_done:
    ret

# ---------------------------------------------------------------
# q8_0_dot_q8_0_avx2
#
# Dot product of one Q8_0 weight row (raw blocks) with Q8_0 quantized
# activation. Each Q8_0 block: 2 bytes FP16 scale + 32 bytes int8 = 34 bytes.
# Uses vpabsb + vpsignb + vpmaddubsw for signed int8 × signed int8.
#
#   float q8_0_dot_q8_0_avx2(
#       rdi = const void*   q8_row,  nb * 34 bytes (raw Q8_0 weight blocks)
#       rsi = const int8_t* q8_qs,   nb * 32 bytes (activation int8 values)
#       rdx = const float*  q8_d,    nb floats     (activation per-block scales)
#       ecx = int nb)                number of 32-element blocks
#   Returns: xmm0 = float dot product
# ---------------------------------------------------------------
    .globl  q8_0_dot_q8_0_avx2
    .type   q8_0_dot_q8_0_avx2, @function
    .p2align 4

q8_0_dot_q8_0_avx2:
    vxorps          %ymm0, %ymm0, %ymm0
    testl           %ecx, %ecx
    jle             .Lq8_hsum

    xorl            %eax, %eax

    .p2align 4
.Lq8_loop:
    prefetcht0      34(%rdi)

    # Weight scale: FP16 → FP32, multiply with activation scale
    movzwl          (%rdi), %r8d
    vmovd           %r8d, %xmm1
    vcvtph2ps       %xmm1, %xmm1
    vmulss          (%rdx), %xmm1, %xmm1
    vbroadcastss    %xmm1, %ymm1

    # Load 32 int8 from weight (offset +2 in Q8_0 block)
    vmovdqu         2(%rdi), %ymm2

    # Load 32 int8 from activation
    vmovdqu         (%rsi), %ymm3

    # Sign trick for signed × signed → vpmaddubsw
    vpabsb          %ymm2, %ymm4
    vpsignb         %ymm2, %ymm3, %ymm3

    vpmaddubsw      %ymm3, %ymm4, %ymm2
    vpmaddwd        .Lones_i16(%rip), %ymm2, %ymm2
    vcvtdq2ps       %ymm2, %ymm2

    vfmadd231ps     %ymm1, %ymm2, %ymm0

    addq            $34, %rdi
    addq            $32, %rsi
    addq            $4, %rdx
    incl            %eax
    cmpl            %ecx, %eax
    jl              .Lq8_loop

.Lq8_hsum:
    vextractf128    $1, %ymm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vmovhlps        %xmm0, %xmm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vmovshdup       %xmm0, %xmm1
    vaddss          %xmm1, %xmm0, %xmm0
    vzeroupper
    ret

# ---------------------------------------------------------------
# q4_0r_dot_q8_0_avx2
#
# Dot product of one REPACKED Q4_0 row with Q8_0 quantized vector.
# Repacked layout: [nb x 2B FP16 scales] [nb x 16B nibbles]
# Contiguous nibbles → 16B stride = perfect cache-line fill.
# Same algorithm as q4_0_dot_q8_0_avx2, ~7% better BW utilization.
#
#   float q4_0r_dot_q8_0_avx2(
#       rdi = const void*   q4_repacked, nb*2 scales then nb*16 nibbles
#       rsi = const int8_t* q8_qs,       nb * 32 bytes
#       rdx = const float*  q8_d,        nb floats
#       ecx = int nb)
#   Returns: xmm0 = float dot product
# ---------------------------------------------------------------
    .globl  q4_0r_dot_q8_0_avx2
    .type   q4_0r_dot_q8_0_avx2, @function
    .p2align 4

q4_0r_dot_q8_0_avx2:
    vxorps          %ymm0, %ymm0, %ymm0
    testl           %ecx, %ecx
    jle             .Lr_hsum

    # r9 = nibbles start = rdi + 2*nb
    movslq          %ecx, %r9
    leaq            (%rdi, %r9, 2), %r9

    vpbroadcastb    .Lnibble_mask(%rip), %ymm6
    vpbroadcastb    .Leight_byte(%rip), %ymm7

    xorl            %eax, %eax

    .p2align 4
.Lr_loop:
    prefetcht0      64(%r9)

    # Q4_0 scale: FP16 → FP32, multiply with Q8_0 scale
    movzwl          (%rdi, %rax, 2), %r8d
    vmovd           %r8d, %xmm1
    vcvtph2ps       %xmm1, %xmm1
    vmulss          (%rdx), %xmm1, %xmm1
    vbroadcastss    %xmm1, %ymm1

    # 16 nibble bytes → 32 signed int8 [-8,+7]
    vmovdqu         (%r9), %xmm2
    vpsrlw          $4, %xmm2, %xmm3
    vinserti128     $1, %xmm3, %ymm2, %ymm2
    vpand           %ymm6, %ymm2, %ymm2
    vpsubb          %ymm7, %ymm2, %ymm2

    # Load Q8_0 + sign trick for vpmaddubsw
    vmovdqu         (%rsi), %ymm3
    vpabsb          %ymm2, %ymm4
    vpsignb         %ymm2, %ymm3, %ymm3

    # 32 x (uint8 * int8) → 16 x int16 → 8 x int32 → 8 x float
    vpmaddubsw      %ymm3, %ymm4, %ymm2
    vpmaddwd        .Lones_i16(%rip), %ymm2, %ymm2
    vcvtdq2ps       %ymm2, %ymm2

    vfmadd231ps     %ymm1, %ymm2, %ymm0

    addq            $16, %r9
    addq            $32, %rsi
    addq            $4, %rdx
    incl            %eax
    cmpl            %ecx, %eax
    jl              .Lr_loop

.Lr_hsum:
    vextractf128    $1, %ymm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vmovhlps        %xmm0, %xmm0, %xmm1
    vaddps          %xmm1, %xmm0, %xmm0
    vmovshdup       %xmm0, %xmm1
    vaddss          %xmm1, %xmm0, %xmm0
    vzeroupper
    ret

# ---------------------------------------------------------------
# Read-only data
# ---------------------------------------------------------------
    .section .rodata,"a",@progbits
    .p2align 5
.Lones_i16:
    .short 1,1,1,1,1,1,1,1, 1,1,1,1,1,1,1,1
    .p2align 2
.Leight_byte:
    .byte 8
    .p2align 2
.Lnibble_mask:
    .byte 0x0F
