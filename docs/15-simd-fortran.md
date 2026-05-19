# 15. SIMD et Fortran : enseignements Q4_0

Résultat d'investigation, 2026-05-15. Couvre les kernels quantifiés
CPU (workers EPYC) et les limites de l'auto-vectorisation Fortran.

## Contexte

Le dot product Q4_0 × activation est le kernel critique des workers
CPU. La première implémentation Fortran scalaire mesure 3.83 ms/expert
(2.15 GB/s, 7.66 GFLOP/s) sur EPYC 7402 single-core avec nvfortran
-tp=zen2. Le plancher mémoire DRAM est ~0.52 ms. Gap : 7.4x.

## Trouvaille 1 : le changement algorithmique est le gros gain

Le code initial fait Q4_0 × F32 avec accumulation F32 par élément :

```fortran
! 32 int→float conversions, 64 FP32 mul, 32 FP32 add par bloc
dot = dot + real(lo, real32) * d * x(pos)
```

ggml fait Q4_0 × Q8_0 avec accumulation entière par bloc :

```c
// 32 int mul, 32 int add par bloc, 1 seul FP32 mul à la fin
sumi += v0 * q8[j];
// ...
sumf += sumi * d_q4 * d_q8;
```

La recette :
1. Pré-quantiser l'activation F32 → Q8_0 (int8 + scale/bloc).
2. Accumuler en `integer(int32)` dans la boucle interne.
3. Multiplier par le scale une seule fois par bloc de 32 éléments.
4. Inliner le dot dans le matvec (pas de function call avec array slice).

Gain attendu du changement algorithmique seul : **~3-4x**.

## Trouvaille 2 : nvfortran auto-vectorise le pattern entier

Avec `!$omp simd reduction(+:sumi)` et `-O2 -tp=zen2 -mp`,
nvfortran génère du SIMD entier AVX2 :

```
vpmovsxbw   ← sign-extend 16 int8 → 16 int16
vpand       ← masque nibbles
vpsrld      ← shift high nibbles
vpmaddwd    ← 16 int16 multiply-add → 8 int32
vpaddd      ← accumulation
vfmadd231ss ← scale FMA, 1x par bloc
```

gfortran -O2 -march=znver2 ne vectorise PAS du tout (0 loops
vectorized). Seul nvfortran réussit.

## Trouvaille 3 : aucun compilateur ne génère vpmaddubsw

`vpmaddubsw` (`_mm256_maddubs_epi16`) traite 32 int8 en une
instruction. C'est ce que ggml utilise via intrinsics C manuelles.

Testé sur trois compilateurs, deux langages :

| Compilateur    | Langage | Types               | Génère vpmaddubsw ? |
|---------------|---------|---------------------|---------------------|
| nvfortran 26.3 | Fortran | integer(int8)       | NON → vpmovsxbw + vpmaddwd |
| GCC 14        | C       | uint8_t × int8_t    | NON → vpmovsxbw + vpmaddwd |
| clang 19      | C       | uint8_t × int8_t    | NON → vpmovzxbw + vpmaddwd (128-bit!) |
| ggml          | C intrinsics | explicit        | OUI |

**Ce n'est pas une limitation de Fortran.** C'est une limitation de tous
les auto-vectoriseurs. `vpmaddubsw` exige un opérande unsigned et un
signed avec une sémantique de saturation — aucun compilateur ne
découvre ce pattern automatiquement.

Note : nvfortran (16 éléments/pass, 256-bit) fait mieux que clang
(8 éléments/pass, 128-bit) sur ce pattern.

## Trouvaille 4 : un fichier .S résout le problème sans C

Un fichier assembleur `src/quant_avx2.S` (~50 lignes) contient le
kernel optimal avec `vpmaddubsw` + `vpmaddwd` + `vfmadd231ps`.
Assemblé par `gcc -c`, il linke avec gfortran ET nvfortran sans aucune
dépendance C. Le binding Fortran est un simple `bind(C, name="...")`.

```
src/
  quant.f90        ← module : bind(C) interface + Q8_0 quantize + matvec
  quant_avx2.S     ← ~50 lignes asm : les 3 instructions inaccessibles
```

Makefile :
```makefile
$(BUILDDIR)/quant_avx2.o: src/quant_avx2.S
	gcc -c $< -o $@
```

## Trouvaille 5 : le gap SIMD disparaît en multi-thread

Le calcul expert est memory-bound, pas compute-bound :

| Scénario                    | Temps/expert | Bottleneck |
|----------------------------|-------------|------------|
| 1 core, Fortran auto-vec   | ~1.0 ms     | compute    |
| 1 core, asm vpmaddubsw    | ~0.5-0.8 ms | mémoire    |
| 24 cores/socket, les deux  | ~0.05 ms    | mémoire    |

Sur 24 cores, la bande passante DRAM sature (~150 GB/s) et le gap
SIMD per-core disparaît. Les deux chemins donnent la même perf.

## Trouvaille 6 : un seul fichier asm couvre tout le projet

| Kernel              | Où           | Besoin asm ? |
|--------------------|-------------|-------------|
| Q4_0 × Q8_0 dot    | CPU workers  | OUI — vpmaddubsw |
| Q8_0 quantize      | CPU workers  | NON — nvfortran auto-vec OK |
| RMSNorm, RoPE, SwiGLU | GPU1      | NON — CUDA Fortran complet |
| Flash attention     | GPU1         | NON — CUDA Fortran WMMA OK |
| TQ3_0              | GPU1         | À revalider avant planification ; pas de dépendance runtime C/C++ |
| SGEMM dense        | CPU          | NON — BLIS natif Fortran |
| Transport SHMEM    | réseau       | NON — pas de SIMD |

## Décision

- Le module `quant.f90` implémente Q8_0 quantize et le matvec
  (boucle sur les rows) en Fortran pur.
- Le fichier `quant_avx2.S` fournit le dot product per-row via
  `vpmaddubsw` + `vpmaddwd` + `vfmadd231ps`.
- Si l'asm n'est pas disponible (portage, debug), le fallback est le
  dot Fortran avec accumulation entière — ~1.5-2x plus lent per-core,
  identique en multi-thread memory-bound.
- Pas de fichier C/C++ dans le runtime ; les bindings `bind(C)` servent
  uniquement l'ABI Fortran vers assembleur, CUDA Driver/OpenSHMEM ou POSIX.
