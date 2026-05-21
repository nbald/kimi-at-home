# kimi-engine Makefile
#
# Compilers:
#   make              — gfortran (fast dev iteration)
#   make FC=nvfortran — nvfortran (CUDA Fortran, -tp=zen2)

ifeq ($(origin FC),default)
  FC := gfortran
endif
CC       ?= gcc

KIMI_DEFAULTS_FILE ?= kimi-common.env
include $(KIMI_DEFAULTS_FILE)
export KIMI_DEFAULT_GGUF_SHARD KIMI_DEFAULT_GGUF_Q4_SHARD

OSHFORT  ?= oshfort
OSHRUN   ?= $(KIMI_DEFAULT_OSHRUN)
GPU_HOST ?= $(KIMI_DEFAULT_GPU_HOST)

SRCDIR   := src
TESTDIR  := tests
BUILDDIR ?= $(KIMI_DEFAULT_BUILDDIR)
MODDIR   := $(BUILDDIR)/mod

FFLAGS_COMMON := -O2 -Wall -fPIC

ifeq ($(FC),nvfortran)
  FFLAGS := $(FFLAGS_COMMON) -tp=zen2 -Mfree -module $(MODDIR) -I$(MODDIR)
else ifeq ($(FC),gfortran)
  FFLAGS := $(FFLAGS_COMMON) -march=znver2 -std=f2018 -ffree-form -J$(MODDIR) -I$(MODDIR)
else
  FFLAGS := $(FFLAGS_COMMON) -J$(MODDIR) -I$(MODDIR)
endif

CFLAGS   := -O2 -Wall -fPIC

ifeq ($(FC),nvfortran)
  OMPFLAG := -mp
else
  OMPFLAG := -fopenmp
endif

OSHFLAGS := $(shell $(OSHFORT) --showme:compile 2>/dev/null)
OSHLIBS  := $(shell $(OSHFORT) --showme:link 2>/dev/null)

# CUDA (nvfortran + nvcc for PTX assembly)
CUDAFLAGS := -cuda -gpu=cc70
NVHPC_HOME ?= $(KIMI_DEFAULT_NVHPC_HOME)
CUDA_HOME  ?= $(NVHPC_HOME)/cuda/12.9
NVCC     ?= $(if $(wildcard $(CUDA_HOME)/bin/nvcc),$(CUDA_HOME)/bin/nvcc,nvcc)
NVCCFLAGS := -arch=sm_70 -rdc=true -Wno-deprecated-gpu-targets
PTXAS    ?= $(if $(findstring /,$(NVCC)),$(dir $(NVCC))ptxas,ptxas)
KIMI_K26_GGUF_DIR ?= $(KIMI_DEFAULT_K26_GGUF_DIR)
GGUF     ?= $(KIMI_K26_GGUF_DIR)/$(KIMI_DEFAULT_GGUF_SHARD)
GGUF_Q4  ?= $(KIMI_K26_GGUF_DIR)/$(KIMI_DEFAULT_GGUF_Q4_SHARD)
CLUSTER_HOSTS ?= $(KIMI_DEFAULT_CLUSTER_HOSTS)
OSHRUN_NP ?= $(shell printf '%s\n' '$(CLUSTER_HOSTS)' | awk -v RS=, -F: 'NF { s += ($$2 == "" ? 1 : $$2) } END { print s }')
SMOKE_DEBUG_DUMPS ?= 0
IEEE_RUN ?= scripts/run_with_ieee_policy.sh

ifeq ($(SMOKE_DEBUG_DUMPS),1)
SMOKE_TEST_ENV := env KIMI_DEBUG_DUMPS=1
else
SMOKE_TEST_ENV := env -u KIMI_DEBUG_DUMPS
endif

# --- Targets ---

.PHONY: all clean test test-dispatch test-decode-cli test-ieee-policy \
        bench bench-q4_0 bench-moe dirs \
        smoke-core smoke-core-local smoke-core-build smoke-core-run

all: dirs $(BUILDDIR)/bench_shmem $(BUILDDIR)/bench_q4_0 $(BUILDDIR)/bench_dot \
     $(BUILDDIR)/test_fmmap $(BUILDDIR)/test_gguf $(BUILDDIR)/test_gguf_invalid \
     $(BUILDDIR)/test_quant $(BUILDDIR)/test_worker \
     $(BUILDDIR)/test_swiglu $(BUILDDIR)/test_model $(BUILDDIR)/test_router \
     $(BUILDDIR)/test_engine_cache $(BUILDDIR)/test_cache_bytes \
     $(BUILDDIR)/test_dispatch_init $(BUILDDIR)/test_dispatch_timeout \
     $(BUILDDIR)/test_dispatch_zero_worker $(BUILDDIR)/test_dispatch_skip_inactive \
     $(BUILDDIR)/bench_moe $(BUILDDIR)/bench_moe_real

dirs:
	@mkdir -p $(BUILDDIR) $(MODDIR)

# === src/ modules ===

$(BUILDDIR)/utils.o: $(SRCDIR)/utils.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/fmmap.o: $(SRCDIR)/fmmap.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/shmem.o: $(SRCDIR)/shmem.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) -c $< -o $@

$(BUILDDIR)/gguf.o: $(SRCDIR)/gguf.f90 $(BUILDDIR)/fmmap.o | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/quant.o: $(SRCDIR)/quant.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/model.o: $(SRCDIR)/model.f90 $(BUILDDIR)/gguf.o | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/engine_cache.o: $(SRCDIR)/engine_cache.f90 $(BUILDDIR)/model.o $(BUILDDIR)/quant.o | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/cache_bytes.o: $(SRCDIR)/cache_bytes.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/moe.o: $(SRCDIR)/moe.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/dispatch.o: $(SRCDIR)/dispatch.f90 $(BUILDDIR)/shmem.o $(BUILDDIR)/moe.o | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) -c $< -o $@

$(BUILDDIR)/merge_cpu.o: $(SRCDIR)/merge_cpu.f90 | dirs
	$(FC) $(FFLAGS) $(OMPFLAG) -c $< -o $@

$(BUILDDIR)/worker.o: $(SRCDIR)/worker.f90 $(BUILDDIR)/fmmap.o \
                      $(BUILDDIR)/quant.o $(BUILDDIR)/dispatch.o | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $(OMPFLAG) -c $< -o $@

$(BUILDDIR)/quant_avx2.o: $(SRCDIR)/quant_avx2.S | dirs
	gcc -c $< -o $@

# === tests/ ===

$(BUILDDIR)/test_fmmap: $(BUILDDIR)/fmmap.o $(TESTDIR)/test_fmmap.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/bench_shmem: $(BUILDDIR)/shmem.o $(TESTDIR)/bench_shmem.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/bench_q4_0: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                        $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                        $(TESTDIR)/bench_q4_0.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/bench_dot: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                       $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                       $(TESTDIR)/bench_dot.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_gguf: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                       $(TESTDIR)/test_gguf.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_gguf_invalid: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                               $(TESTDIR)/test_gguf_invalid.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_quant: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                        $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                        $(TESTDIR)/test_quant.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_worker: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                         $(BUILDDIR)/shmem.o $(BUILDDIR)/moe.o \
                         $(BUILDDIR)/dispatch.o \
                         $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                         $(BUILDDIR)/worker.o \
                         $(TESTDIR)/test_worker.f90 | dirs
	$(FC) $(FFLAGS) $(OMPFLAG) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/test_worker_cache_diag: $(BUILDDIR)/fmmap.o \
                                    $(BUILDDIR)/shmem.o $(BUILDDIR)/moe.o \
                                    $(BUILDDIR)/dispatch.o \
                                    $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                                    $(BUILDDIR)/worker.o \
                                    $(TESTDIR)/test_worker_cache_diag.f90 | dirs
	$(FC) $(FFLAGS) $(OMPFLAG) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/test_swiglu: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                         $(BUILDDIR)/shmem.o $(BUILDDIR)/moe.o \
                         $(BUILDDIR)/dispatch.o \
                         $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                         $(BUILDDIR)/worker.o \
                         $(TESTDIR)/test_swiglu.f90 | dirs
	$(FC) $(FFLAGS) $(OMPFLAG) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/test_model: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                        $(BUILDDIR)/model.o \
                        $(TESTDIR)/test_model.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_router: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                         $(BUILDDIR)/model.o $(BUILDDIR)/moe.o \
                         $(TESTDIR)/test_router.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_engine_cache: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                               $(BUILDDIR)/model.o $(BUILDDIR)/quant.o \
                               $(BUILDDIR)/quant_avx2.o \
                               $(BUILDDIR)/engine_cache.o \
                               $(TESTDIR)/test_engine_cache.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_cache_bytes: $(BUILDDIR)/cache_bytes.o \
                              $(TESTDIR)/test_cache_bytes.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_dispatch_init: $(BUILDDIR)/shmem.o $(BUILDDIR)/moe.o \
                                $(BUILDDIR)/dispatch.o \
                                $(TESTDIR)/test_dispatch_init.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/test_dispatch_timeout: $(BUILDDIR)/shmem.o $(BUILDDIR)/moe.o \
                                   $(BUILDDIR)/dispatch.o \
                                   $(TESTDIR)/test_dispatch_timeout.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/test_dispatch_zero_worker: $(BUILDDIR)/fmmap.o \
                                       $(BUILDDIR)/shmem.o $(BUILDDIR)/moe.o \
                                       $(BUILDDIR)/dispatch.o \
                                       $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                                       $(BUILDDIR)/worker.o \
                                       $(TESTDIR)/test_dispatch_zero_worker.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $(OMPFLAG) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/test_dispatch_skip_inactive: $(BUILDDIR)/shmem.o $(BUILDDIR)/moe.o \
                                         $(BUILDDIR)/dispatch.o \
                                         $(TESTDIR)/test_dispatch_skip_inactive.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/bench_moe: $(BUILDDIR)/shmem.o $(BUILDDIR)/quant.o \
                       $(BUILDDIR)/quant_avx2.o \
                       $(TESTDIR)/bench_moe.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/bench_moe_real: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                            $(BUILDDIR)/model.o \
                            $(BUILDDIR)/shmem.o $(BUILDDIR)/quant.o \
                            $(BUILDDIR)/quant_avx2.o $(BUILDDIR)/worker.o \
                            $(BUILDDIR)/moe.o $(BUILDDIR)/dispatch.o \
                            $(TESTDIR)/bench_moe_real.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $(OMPFLAG) $^ -o $@ $(OSHLIBS)

# === GPU targets (nvfortran only) ===

$(BUILDDIR)/cuda_checks.o: $(SRCDIR)/cuda_checks.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@

$(BUILDDIR)/gpu_asm_sm70.o: $(SRCDIR)/gpu_asm_sm70.ptx | dirs
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

$(BUILDDIR)/gpu_gemv_q8.o: $(SRCDIR)/gpu_gemv_q8.cuf $(BUILDDIR)/cuda_checks.o $(BUILDDIR)/gpu_asm_sm70.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@

$(BUILDDIR)/logits.o: $(SRCDIR)/logits.cuf $(BUILDDIR)/cuda_checks.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@

$(BUILDDIR)/sampling.o: $(SRCDIR)/sampling.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/unicode_data.o: $(SRCDIR)/unicode_data.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/tokenizer.o: $(SRCDIR)/tokenizer.f90 $(BUILDDIR)/gguf.o $(BUILDDIR)/unicode_data.o | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/test_tokenizer: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o $(BUILDDIR)/unicode_data.o \
                             $(BUILDDIR)/tokenizer.o $(TESTDIR)/test_tokenizer.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_tokenizer_batch: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o $(BUILDDIR)/unicode_data.o \
                                   $(BUILDDIR)/tokenizer.o $(TESTDIR)/test_tokenizer_batch.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

# === json-fortran (submodule) ===

JSON_SRCDIR := deps/json-fortran/src
JSON_SRCS := $(JSON_SRCDIR)/json_kinds.F90 \
             $(JSON_SRCDIR)/json_parameters.F90 \
             $(JSON_SRCDIR)/json_string_utilities.F90 \
             $(JSON_SRCDIR)/json_value_module.F90 \
             $(JSON_SRCDIR)/json_file_module.F90 \
             $(JSON_SRCDIR)/json_module.F90

ifeq ($(FC),nvfortran)
  JSON_FFLAGS := $(FFLAGS) -Mpreprocess
else
  JSON_FFLAGS := $(FFLAGS) -cpp
endif

$(BUILDDIR)/json_kinds.o: $(JSON_SRCDIR)/json_kinds.F90 | dirs
	$(FC) $(JSON_FFLAGS) -c $< -o $@
$(BUILDDIR)/json_parameters.o: $(JSON_SRCDIR)/json_parameters.F90 $(BUILDDIR)/json_kinds.o | dirs
	$(FC) $(JSON_FFLAGS) -c $< -o $@
$(BUILDDIR)/json_string_utilities.o: $(JSON_SRCDIR)/json_string_utilities.F90 $(BUILDDIR)/json_kinds.o $(BUILDDIR)/json_parameters.o | dirs
	$(FC) $(JSON_FFLAGS) -c $< -o $@
$(BUILDDIR)/json_value_module.o: $(JSON_SRCDIR)/json_value_module.F90 $(BUILDDIR)/json_string_utilities.o | dirs
	$(FC) $(JSON_FFLAGS) -c $< -o $@
$(BUILDDIR)/json_file_module.o: $(JSON_SRCDIR)/json_file_module.F90 $(BUILDDIR)/json_value_module.o | dirs
	$(FC) $(JSON_FFLAGS) -c $< -o $@
$(BUILDDIR)/json_module.o: $(JSON_SRCDIR)/json_module.F90 $(BUILDDIR)/json_file_module.o | dirs
	$(FC) $(JSON_FFLAGS) -c $< -o $@

JSON_OBJS := $(BUILDDIR)/json_kinds.o $(BUILDDIR)/json_parameters.o \
             $(BUILDDIR)/json_string_utilities.o $(BUILDDIR)/json_value_module.o \
             $(BUILDDIR)/json_file_module.o $(BUILDDIR)/json_module.o

# === HTTP server modules ===

$(BUILDDIR)/posix_socket.o: $(SRCDIR)/posix_socket.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/http_parse.o: $(SRCDIR)/http_parse.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/http_server.o: $(SRCDIR)/http_server.f90 $(BUILDDIR)/posix_socket.o $(BUILDDIR)/http_parse.o $(BUILDDIR)/json_module.o | dirs
	$(FC) $(FFLAGS) -c $< -o $@

# === GPU targets (nvfortran only) ===

$(BUILDDIR)/gpu_kernels.o: $(SRCDIR)/gpu_kernels.cuf $(BUILDDIR)/gpu_gemv_q8.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@

$(BUILDDIR)/q8_gemv.cubin: $(SRCDIR)/gpu_gemv_sm70.ptx | dirs
	$(PTXAS) --gpu-name sm_70 -o $@ $<

$(BUILDDIR)/mla_attn.cubin: $(SRCDIR)/gpu_attn_sm70.ptx | dirs
	$(PTXAS) --gpu-name sm_70 -o $@ $<

$(BUILDDIR)/gpu_launch.o: $(SRCDIR)/gpu_launch.cuf $(BUILDDIR)/cuda_checks.o $(BUILDDIR)/gpu_gemv_q8.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@

$(BUILDDIR)/debug.o: $(SRCDIR)/debug.cuf $(BUILDDIR)/cuda_checks.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@

$(BUILDDIR)/test_debug: $(BUILDDIR)/cuda_checks.o $(BUILDDIR)/debug.o \
                        $(TESTDIR)/test_debug.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $^ -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/attention.o: $(SRCDIR)/attention.cuf $(BUILDDIR)/cuda_checks.o $(BUILDDIR)/gpu_gemv_q8.o $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/model.o $(BUILDDIR)/debug.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@

$(BUILDDIR)/buddy.o: $(SRCDIR)/buddy.f90 $(BUILDDIR)/moe.o | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/test_buddy: $(BUILDDIR)/moe.o $(BUILDDIR)/buddy.o \
                         $(TESTDIR)/test_buddy.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/gen_buddy_table: tools/gen_buddy_table.f90 | dirs
	$(FC) $(FFLAGS) $< -o $@

$(BUILDDIR)/infer.o: $(SRCDIR)/infer.cuf $(BUILDDIR)/cuda_checks.o $(BUILDDIR)/attention.o $(BUILDDIR)/gpu_gemv_q8.o $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/model.o $(BUILDDIR)/dispatch.o $(BUILDDIR)/moe.o $(BUILDDIR)/buddy.o $(BUILDDIR)/fmmap.o $(BUILDDIR)/quant.o $(BUILDDIR)/engine_cache.o $(BUILDDIR)/debug.o $(BUILDDIR)/utils.o $(BUILDDIR)/logits.o $(BUILDDIR)/sampling.o $(BUILDDIR)/attn_batch.o $(BUILDDIR)/hgemm_proj.o $(BUILDDIR)/merge_cpu.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(OSHFLAGS) -c $< -o $@ -cudalib=cublas

$(BUILDDIR)/test_logits: $(BUILDDIR)/cuda_checks.o $(BUILDDIR)/logits.o \
                         $(TESTDIR)/test_logits.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $^ -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/test_cuda_device: $(BUILDDIR)/cuda_checks.o \
                              $(TESTDIR)/test_cuda_device.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $^ -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/test_batch_kernels: $(BUILDDIR)/cuda_checks.o \
                                $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                                $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/fmmap.o \
                                $(BUILDDIR)/gguf.o $(BUILDDIR)/model.o \
                                $(BUILDDIR)/debug.o $(BUILDDIR)/attention.o \
                                $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                                $(TESTDIR)/test_batch_kernels.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/attn_prefill.o: $(SRCDIR)/attn_prefill.cuf $(BUILDDIR)/cuda_checks.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@ -cudalib=cublas

$(BUILDDIR)/attn_batch.o: $(SRCDIR)/attn_batch.cuf \
                           $(BUILDDIR)/cuda_checks.o $(BUILDDIR)/attention.o \
                           $(BUILDDIR)/gpu_gemv_q8.o $(BUILDDIR)/hgemm_proj.o \
                           $(BUILDDIR)/attn_prefill.o $(BUILDDIR)/gpu_launch.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@ -cudalib=cublas

$(BUILDDIR)/test_attn_prefill: $(BUILDDIR)/utils.o $(BUILDDIR)/cuda_checks.o \
                                $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                                $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/attn_prefill.o \
                                $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                                $(TESTDIR)/test_attn_prefill.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -cudalib=cublas $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/test_attn_batch: $(BUILDDIR)/utils.o $(BUILDDIR)/cuda_checks.o \
                              $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                              $(BUILDDIR)/gpu_launch.o \
                              $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                              $(TESTDIR)/test_attn_batch.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/test_gemm: $(BUILDDIR)/utils.o \
                       $(BUILDDIR)/cuda_checks.o \
                       $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                       $(BUILDDIR)/gpu_launch.o \
                       $(BUILDDIR)/q8_gemv.cubin \
                       $(TESTDIR)/test_gemm.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/hgemm_proj.o: $(SRCDIR)/hgemm_proj.cuf $(BUILDDIR)/cuda_checks.o | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -c $< -o $@ -cudalib=cublas

$(BUILDDIR)/test_hgemm: $(BUILDDIR)/cuda_checks.o \
                        $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                        $(BUILDDIR)/hgemm_proj.o \
                        $(TESTDIR)/test_hgemm.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda -cudalib=cublas

$(BUILDDIR)/test_batch_stride: $(BUILDDIR)/utils.o \
                               $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                               $(BUILDDIR)/model.o \
                               $(BUILDDIR)/cuda_checks.o \
                               $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                               $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o \
                               $(BUILDDIR)/attention.o \
                               $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                               $(TESTDIR)/test_batch_stride.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/test_batch_vs_serial: $(BUILDDIR)/utils.o \
                                   $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                                   $(BUILDDIR)/model.o \
                                   $(BUILDDIR)/cuda_checks.o \
                                   $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                                   $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o \
                                   $(BUILDDIR)/attention.o \
                                   $(BUILDDIR)/hgemm_proj.o $(BUILDDIR)/attn_prefill.o \
                                   $(BUILDDIR)/attn_batch.o \
                                   $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                                   $(TESTDIR)/test_batch_vs_serial.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) -cudalib=cublas $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/test_gpu_gemv: $(BUILDDIR)/utils.o \
                           $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                           $(BUILDDIR)/model.o $(BUILDDIR)/quant.o \
                           $(BUILDDIR)/quant_avx2.o \
                           $(BUILDDIR)/cuda_checks.o \
                           $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                           $(BUILDDIR)/gpu_kernels.o $(BUILDDIR)/gpu_launch.o \
                           $(BUILDDIR)/q8_gemv.cubin \
                           $(TESTDIR)/test_gpu_gemv.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda

$(BUILDDIR)/test_attn: $(BUILDDIR)/utils.o \
                       $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                       $(BUILDDIR)/model.o \
                       $(BUILDDIR)/cuda_checks.o \
                       $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                       $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o \
                       $(BUILDDIR)/attention.o \
                       $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                       $(TESTDIR)/test_attn.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ -lcudadevrt -lcuda
$(BUILDDIR)/bench_attn: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                        $(BUILDDIR)/model.o \
                        $(BUILDDIR)/utils.o $(BUILDDIR)/shmem.o \
                        $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                        $(BUILDDIR)/dispatch.o $(BUILDDIR)/moe.o \
                        $(BUILDDIR)/engine_cache.o $(BUILDDIR)/sampling.o \
                        $(BUILDDIR)/cuda_checks.o \
                        $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                        $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o \
                        $(BUILDDIR)/attention.o \
                        $(BUILDDIR)/logits.o $(BUILDDIR)/infer.o \
                        $(BUILDDIR)/q8_gemv.cubin \
                        $(TESTDIR)/bench_attn.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ $(OSHLIBS) -lcudadevrt -lcuda

$(BUILDDIR)/test_infer: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                        $(BUILDDIR)/model.o \
                        $(BUILDDIR)/utils.o $(BUILDDIR)/shmem.o \
                        $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                        $(BUILDDIR)/dispatch.o $(BUILDDIR)/moe.o \
                        $(BUILDDIR)/engine_cache.o $(BUILDDIR)/sampling.o \
                        $(BUILDDIR)/cuda_checks.o \
                        $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                        $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o \
                        $(BUILDDIR)/attention.o \
                        $(BUILDDIR)/logits.o $(BUILDDIR)/infer.o \
                        $(BUILDDIR)/q8_gemv.cubin \
                        $(TESTDIR)/test_infer.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ $(OSHLIBS) -lcudadevrt -lcuda

$(BUILDDIR)/test_decode: $(BUILDDIR)/utils.o $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                         $(BUILDDIR)/model.o $(BUILDDIR)/shmem.o \
                         $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                         $(BUILDDIR)/dispatch.o $(BUILDDIR)/worker.o $(BUILDDIR)/moe.o \
                         $(BUILDDIR)/engine_cache.o $(BUILDDIR)/sampling.o \
                         $(BUILDDIR)/unicode_data.o $(BUILDDIR)/tokenizer.o \
                         $(BUILDDIR)/cuda_checks.o \
                         $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                         $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o $(BUILDDIR)/attention.o \
                         $(BUILDDIR)/hgemm_proj.o $(BUILDDIR)/attn_prefill.o \
                         $(BUILDDIR)/attn_batch.o \
                         $(BUILDDIR)/logits.o $(BUILDDIR)/infer.o \
                         $(BUILDDIR)/buddy.o $(BUILDDIR)/merge_cpu.o \
                         $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                         $(TESTDIR)/test_decode.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(OSHFLAGS) $(OMPFLAG) \
	  $(filter-out %.cubin,$^) -o $@ $(OSHLIBS) -lcudadevrt -lcuda -cudalib=cublas

$(BUILDDIR)/server_main: $(BUILDDIR)/utils.o $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                         $(BUILDDIR)/model.o $(BUILDDIR)/shmem.o \
                         $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                         $(BUILDDIR)/dispatch.o $(BUILDDIR)/worker.o $(BUILDDIR)/moe.o \
                         $(BUILDDIR)/engine_cache.o $(BUILDDIR)/sampling.o \
                         $(BUILDDIR)/unicode_data.o $(BUILDDIR)/tokenizer.o \
                         $(BUILDDIR)/cuda_checks.o \
                         $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                         $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o $(BUILDDIR)/attention.o \
                         $(BUILDDIR)/hgemm_proj.o $(BUILDDIR)/attn_prefill.o \
                         $(BUILDDIR)/attn_batch.o \
                         $(BUILDDIR)/logits.o $(BUILDDIR)/infer.o \
                         $(BUILDDIR)/buddy.o $(BUILDDIR)/merge_cpu.o \
                         $(JSON_OBJS) \
                         $(BUILDDIR)/posix_socket.o $(BUILDDIR)/http_parse.o \
                         $(BUILDDIR)/http_server.o $(BUILDDIR)/chat_template.o \
                         $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                         $(SRCDIR)/server_main.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(OSHFLAGS) $(OMPFLAG) \
	  $(filter-out %.cubin,$^) -o $@ $(OSHLIBS) -lcudadevrt -lcuda -cudalib=cublas

$(BUILDDIR)/chat_template.o: $(SRCDIR)/chat_template.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

# === test / bench ===

$(BUILDDIR)/prepare_cache: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o $(BUILDDIR)/model.o \
                           $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                           $(BUILDDIR)/moe.o \
                           tools/prepare_cache.f90 | dirs
	$(FC) $(FFLAGS) $(filter-out %.cubin,$^) -o $@

$(BUILDDIR)/prepare_engine: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o $(BUILDDIR)/model.o \
                            $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                            $(BUILDDIR)/engine_cache.o $(BUILDDIR)/cache_bytes.o \
                            tools/prepare_engine.f90 | dirs
	$(FC) $(FFLAGS) $(filter-out %.cubin,$^) -o $@

$(BUILDDIR)/test_sampling: $(BUILDDIR)/sampling.o $(TESTDIR)/test_sampling.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

$(BUILDDIR)/test_sampling_dist: $(BUILDDIR)/sampling.o $(TESTDIR)/test_sampling_dist.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

test: $(BUILDDIR)/test_fmmap $(BUILDDIR)/test_gguf $(BUILDDIR)/test_gguf_invalid \
      $(BUILDDIR)/test_quant $(BUILDDIR)/test_worker \
      $(BUILDDIR)/test_engine_cache $(BUILDDIR)/test_cache_bytes \
      $(BUILDDIR)/test_sampling
	$(MAKE) test-ieee-policy
	$(IEEE_RUN) $(BUILDDIR)/test_fmmap
	$(IEEE_RUN) $(BUILDDIR)/test_engine_cache
	$(IEEE_RUN) $(BUILDDIR)/test_cache_bytes
	$(IEEE_RUN) $(BUILDDIR)/test_sampling
	$(IEEE_RUN) $(BUILDDIR)/test_gguf_invalid
	$(IEEE_RUN) $(BUILDDIR)/test_gguf $(or $(GGUF),$(error set GGUF=/path/to/Kimi-K2.6 shard.gguf))
	$(IEEE_RUN) $(BUILDDIR)/test_quant $(or $(GGUF_Q4),$(error set GGUF_Q4=/path/to/Kimi-K2.6 shard with Q4_0 tensors))
	$(IEEE_RUN) $(BUILDDIR)/test_worker $(or $(GGUF_Q4),$(error set GGUF_Q4=/path/to/Kimi-K2.6 shard with Q4_0 tensors))

test-ieee-policy:
	IEEE_RUN="$(IEEE_RUN)" python3 $(TESTDIR)/test_ieee_policy.py

test-dispatch: $(BUILDDIR)/test_dispatch_init $(BUILDDIR)/test_dispatch_timeout \
               $(BUILDDIR)/test_dispatch_zero_worker $(BUILDDIR)/test_dispatch_skip_inactive
	$(IEEE_RUN) $(OSHRUN) -np 2 $(BUILDDIR)/test_dispatch_init
	$(IEEE_RUN) $(OSHRUN) -np 2 $(BUILDDIR)/test_dispatch_timeout
	$(IEEE_RUN) $(OSHRUN) -np 3 $(BUILDDIR)/test_dispatch_zero_worker
	$(IEEE_RUN) $(OSHRUN) -np 3 $(BUILDDIR)/test_dispatch_skip_inactive
	@set +e; \
	  $(OSHRUN) -np 1 $(BUILDDIR)/test_dispatch_init too_many_workers > $(BUILDDIR)/test_dispatch_init.invalid.log 2>&1; \
	  rc=$$?; \
	  if [ $$rc -eq 0 ]; then \
	    cat $(BUILDDIR)/test_dispatch_init.invalid.log; \
	    echo "FAIL: dispatch_init accepted n_workers > MAX_WORKERS"; \
	    exit 1; \
	  fi; \
	  echo "PASS dispatch_init rejects n_workers > MAX_WORKERS"

test-decode-cli: $(BUILDDIR)/test_decode
	TEST_DECODE="$(BUILDDIR)/test_decode" OSHRUN="$(OSHRUN)" \
	  python3 $(TESTDIR)/test_decode_cli.py

bench: $(BUILDDIR)/bench_shmem
	@echo "=== SHMEM local (2 PEs) ==="
	$(OSHRUN) -np 2 $(BUILDDIR)/bench_shmem
	@echo ""
	@echo "=== SHMEM cross-node (h262-4 -> h262-3) ==="
	$(OSHRUN) -np 2 --host 10.10.10.74:1,10.10.10.73:1 \
	    --map-by :OVERSUBSCRIBE $(BUILDDIR)/bench_shmem

bench-q4_0: $(BUILDDIR)/bench_q4_0
	$(BUILDDIR)/bench_q4_0 $(or $(GGUF_Q4),$(error set GGUF_Q4=/path/to/Kimi-K2.6 shard with Q4_0 tensors)) \
	    $(or $(TENSOR),blk.1.ffn_down_exps.weight) $(or $(ITERS),20)

bench-dot: $(BUILDDIR)/bench_dot
	$(BUILDDIR)/bench_dot $(or $(GGUF_Q4),$(error set GGUF_Q4=/path/to/Kimi-K2.6 shard with Q4_0 tensors)) \
	    $(or $(TENSOR),blk.1.ffn_down_exps.weight) $(or $(ITERS),20)

decode: $(BUILDDIR)/test_decode
	$(OSHRUN) -np $(OSHRUN_NP) \
	  --host $(CLUSTER_HOSTS) \
	  --bind-to socket --map-by :OVERSUBSCRIBE \
	  $(BUILDDIR)/test_decode \
	  $(GGUF)

bench-moe: $(BUILDDIR)/bench_moe
	$(OSHRUN) -np $(OSHRUN_NP) \
	  --host $(CLUSTER_HOSTS) \
	  --bind-to socket --map-by :OVERSUBSCRIBE \
	  $(BUILDDIR)/bench_moe

# === Oracle ggml (CPU reference, upstream vierge) ===

LLAMA_DIR    ?= $(HOME)/llama.cpp
GGML_BUILD_DIR ?= $(LLAMA_DIR)/build-cpu
GGML_LIBDIR  ?= $(GGML_BUILD_DIR)/ggml/src
GGML_LIBS    := $(GGML_LIBDIR)/libggml-cpu.a $(GGML_LIBDIR)/libggml-base.a \
                $(GGML_LIBDIR)/libggml.a
ORACLE_LINK  := $(GGML_LIBS) -lstdc++ -lm -lpthread -ldl -lgomp

$(BUILDDIR)/ggml_oracle.o: $(TESTDIR)/oracle/ggml_oracle.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/test_oracle_sanity: $(BUILDDIR)/ggml_oracle.o \
                                $(TESTDIR)/test_oracle_sanity.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@ $(ORACLE_LINK)

$(BUILDDIR)/test_rmsnorm: $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                          $(BUILDDIR)/cuda_checks.o \
                          $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/fmmap.o \
                          $(BUILDDIR)/gguf.o $(BUILDDIR)/model.o $(BUILDDIR)/debug.o \
                          $(BUILDDIR)/attention.o $(BUILDDIR)/ggml_oracle.o \
                          $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                          $(TESTDIR)/test_rmsnorm.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ $(ORACLE_LINK) -lcudadevrt -lcuda

$(BUILDDIR)/test_rope: $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                       $(BUILDDIR)/cuda_checks.o \
                       $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/fmmap.o \
                       $(BUILDDIR)/gguf.o $(BUILDDIR)/model.o $(BUILDDIR)/debug.o \
                       $(BUILDDIR)/attention.o $(BUILDDIR)/ggml_oracle.o \
                       $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                       $(TESTDIR)/test_rope.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ $(ORACLE_LINK) -lcudadevrt -lcuda

test-oracle: $(BUILDDIR)/test_oracle_sanity
	$(BUILDDIR)/test_oracle_sanity

$(BUILDDIR)/test_q8_quant: $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                           $(BUILDDIR)/cuda_checks.o $(BUILDDIR)/ggml_oracle.o \
                           $(TESTDIR)/test_q8_quant.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ $(ORACLE_LINK) -lcudadevrt -lcuda

$(BUILDDIR)/test_gemv: $(BUILDDIR)/utils.o \
                       $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                       $(BUILDDIR)/cuda_checks.o \
                       $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/fmmap.o \
                       $(BUILDDIR)/gguf.o $(BUILDDIR)/model.o \
                       $(BUILDDIR)/ggml_oracle.o \
                       $(BUILDDIR)/q8_gemv.cubin \
                       $(TESTDIR)/test_gemv.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ $(ORACLE_LINK) -lcudadevrt -lcuda

$(BUILDDIR)/test_dense_ffn: $(BUILDDIR)/utils.o \
                            $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                            $(BUILDDIR)/model.o $(BUILDDIR)/shmem.o \
                            $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                            $(BUILDDIR)/dispatch.o $(BUILDDIR)/moe.o \
                            $(BUILDDIR)/engine_cache.o \
                            $(BUILDDIR)/cuda_checks.o \
                            $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                            $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o \
                            $(BUILDDIR)/attention.o $(BUILDDIR)/logits.o $(BUILDDIR)/infer.o \
                            $(BUILDDIR)/sampling.o $(BUILDDIR)/ggml_oracle.o \
                            $(BUILDDIR)/q8_gemv.cubin \
                            $(TESTDIR)/test_dense_ffn.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(OSHFLAGS) \
	  $(filter-out %.cubin,$^) -o $@ $(OSHLIBS) $(ORACLE_LINK) -lcudadevrt -lcuda

$(BUILDDIR)/test_layer_attn: $(BUILDDIR)/utils.o \
                             $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                             $(BUILDDIR)/cuda_checks.o \
                             $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/fmmap.o \
                             $(BUILDDIR)/gguf.o $(BUILDDIR)/model.o \
                             $(BUILDDIR)/debug.o $(BUILDDIR)/attention.o \
                             $(BUILDDIR)/ggml_oracle.o \
                             $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                             $(TESTDIR)/test_layer_attn.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ $(ORACLE_LINK) -lcudadevrt -lcuda

test-unit-gpu: $(BUILDDIR)/test_logits \
               $(BUILDDIR)/test_rmsnorm $(BUILDDIR)/test_rope \
               $(BUILDDIR)/test_q8_quant $(BUILDDIR)/test_gemv \
               $(BUILDDIR)/test_dense_ffn

$(BUILDDIR)/test_attn_kv: $(BUILDDIR)/utils.o \
                          $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                          $(BUILDDIR)/cuda_checks.o \
                          $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/fmmap.o \
                          $(BUILDDIR)/gguf.o $(BUILDDIR)/model.o \
                          $(BUILDDIR)/debug.o $(BUILDDIR)/attention.o \
                          $(BUILDDIR)/ggml_oracle.o \
                          $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                          $(TESTDIR)/test_attn_kv.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(filter-out %.cubin,$^) -o $@ $(ORACLE_LINK) -lcudadevrt -lcuda

$(BUILDDIR)/test_moe_layer: $(BUILDDIR)/utils.o $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                            $(BUILDDIR)/model.o $(BUILDDIR)/shmem.o \
                            $(BUILDDIR)/quant.o $(BUILDDIR)/quant_avx2.o \
                            $(BUILDDIR)/dispatch.o $(BUILDDIR)/worker.o $(BUILDDIR)/moe.o \
                            $(BUILDDIR)/engine_cache.o \
                            $(BUILDDIR)/cuda_checks.o \
                            $(BUILDDIR)/gpu_asm_sm70.o $(BUILDDIR)/gpu_gemv_q8.o \
                            $(BUILDDIR)/gpu_launch.o $(BUILDDIR)/debug.o $(BUILDDIR)/attention.o \
                            $(BUILDDIR)/logits.o $(BUILDDIR)/infer.o $(BUILDDIR)/sampling.o \
                            $(BUILDDIR)/ggml_oracle.o \
                            $(BUILDDIR)/q8_gemv.cubin $(BUILDDIR)/mla_attn.cubin \
                            $(TESTDIR)/test_moe_layer.cuf | dirs
	$(FC) $(FFLAGS) $(CUDAFLAGS) $(OSHFLAGS) $(OMPFLAG) \
	  $(filter-out %.cubin,$^) -o $@ $(OSHLIBS) $(ORACLE_LINK) -lcudadevrt -lcuda

test-layer: $(BUILDDIR)/test_layer_attn $(BUILDDIR)/test_attn_kv
test-moe: $(BUILDDIR)/test_moe_layer

# Living smoke gate for the core GPU correctness tests.  It builds the
# binaries with nvfortran, then runs the small oracle/RoPE/attention/GEMV
# suite.  From worker nodes the target re-enters on gpu-5, where the V100s live.
CORE_SMOKE_BINS := $(BUILDDIR)/test_oracle_sanity \
                   $(BUILDDIR)/test_logits \
                   $(BUILDDIR)/test_rope \
                   $(BUILDDIR)/test_attn \
                   $(BUILDDIR)/test_attn_kv \
                   $(BUILDDIR)/test_gemv \
                   $(BUILDDIR)/test_dense_ffn

smoke-core:
	@if [ "$$(hostname -s)" = "gpu-5" ] || [ "$$(hostname)" = "$(GPU_HOST)" ]; then \
	  $(MAKE) FC=nvfortran smoke-core-local GGUF="$(GGUF)" BUILDDIR="$(BUILDDIR)" \
	    LLAMA_DIR="$(LLAMA_DIR)" NVHPC_HOME="$(NVHPC_HOME)" CUDA_HOME="$(CUDA_HOME)" \
	    SMOKE_DEBUG_DUMPS="$(SMOKE_DEBUG_DUMPS)"; \
	else \
	  ssh $(GPU_HOST) 'KIMI_ENGINE_ROOT="$(CURDIR)" NVHPC_HOME="$(NVHPC_HOME)" CUDA_HOME="$(CUDA_HOME)" "$(CURDIR)/scripts/gpu-run.sh" make FC=nvfortran smoke-core-local GGUF="$(GGUF)" BUILDDIR="$(BUILDDIR)" LLAMA_DIR="$(LLAMA_DIR)" SMOKE_DEBUG_DUMPS="$(SMOKE_DEBUG_DUMPS)"'; \
	fi

smoke-core-local: smoke-core-build smoke-core-run

smoke-core-build:
	$(MAKE) clean
	$(MAKE) FC=nvfortran $(CORE_SMOKE_BINS)

smoke-core-run:
	@test -f "$(GGUF)" || { echo "GGUF not found: $(GGUF)"; exit 1; }
	$(IEEE_RUN) $(SMOKE_TEST_ENV) $(BUILDDIR)/test_oracle_sanity
	$(IEEE_RUN) $(SMOKE_TEST_ENV) $(BUILDDIR)/test_logits
	$(IEEE_RUN) $(SMOKE_TEST_ENV) $(BUILDDIR)/test_rope
	$(IEEE_RUN) $(SMOKE_TEST_ENV) $(BUILDDIR)/test_attn "$(GGUF)"
	$(IEEE_RUN) $(SMOKE_TEST_ENV) $(BUILDDIR)/test_attn_kv "$(GGUF)"
	$(IEEE_RUN) $(SMOKE_TEST_ENV) $(BUILDDIR)/test_gemv "$(GGUF)"
	$(IEEE_RUN) $(SMOKE_TEST_ENV) $(BUILDDIR)/test_dense_ffn "$(GGUF)"

clean:
	rm -rf $(BUILDDIR)
