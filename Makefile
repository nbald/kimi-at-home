# kimi-engine Makefile
#
# Compilers:
#   make              — gfortran (fast dev iteration)
#   make FC=nvfortran — nvfortran (CUDA Fortran, -tp=zen2)
#
# Targets:
#   make              — build all
#   make test         — run tests
#   make bench        — run benchmarks
#   make clean        — remove build artifacts

# --- Compiler selection ---

FC       := gfortran
CC       ?= gcc
OSHFORT  ?= oshfort
OSHRUN   ?= oshrun

# --- Directories ---

SRCDIR   := src
TESTDIR  := tests
BUILDDIR := build

# --- Flags ---

# Common Fortran flags
FFLAGS_COMMON := -O2 -Wall -fPIC

ifeq ($(FC),nvfortran)
  # NVIDIA HPC SDK
  FFLAGS   := $(FFLAGS_COMMON) -tp=zen2 -Mfree
  FFLAGS_DEBUG := -O0 -g -Mbounds -Mchkptr -traceback
  FFLAGS_CUDA  := -O2 -gpu=cc70 -Mfree
  FCUF     := nvfortran
else ifeq ($(FC),gfortran)
  # GNU Fortran
  FFLAGS   := $(FFLAGS_COMMON) -march=znver2 -std=f2018 -ffree-form
  FFLAGS_DEBUG := -O0 -g -fcheck=all -fbacktrace -Wall -Wextra
  FFLAGS_CUDA  :=
  FCUF     :=
else
  FFLAGS   := $(FFLAGS_COMMON)
  FFLAGS_DEBUG :=
  FFLAGS_CUDA  :=
  FCUF     :=
endif

# OpenSHMEM: use oshfort wrapper which adds -loshmem -lmpi
OSHFLAGS := $(shell $(OSHFORT) --showme:compile 2>/dev/null)
OSHLIBS  := $(shell $(OSHFORT) --showme:link 2>/dev/null)

# BLIS
BLIS_LIBS := -lblis

# C compiler (only for linking if needed)
CFLAGS   := -O2 -Wall -fPIC

# --- Module output ---

MODDIR   := $(BUILDDIR)/mod

ifeq ($(FC),gfortran)
  FFLAGS += -J$(MODDIR) -I$(MODDIR)
else ifeq ($(FC),nvfortran)
  FFLAGS += -module $(MODDIR) -I$(MODDIR)
endif

# --- Sources ---

# Fortran modules (order matters for dependencies)
MOD_SRCS := $(SRCDIR)/shmem_f.f90

# Test/bench sources
TEST_SHMEM_SRC  := $(TESTDIR)/bench_shmem.f90

# --- Targets ---

.PHONY: all clean test bench dirs

all: dirs $(BUILDDIR)/bench_shmem

dirs:
	@mkdir -p $(BUILDDIR) $(MODDIR)

# --- Build rules ---

# shmem_f module
$(BUILDDIR)/shmem_f.o: $(SRCDIR)/shmem_f.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) -c $< -o $@

# shmem benchmark
$(BUILDDIR)/bench_shmem: $(BUILDDIR)/shmem_f.o $(TESTDIR)/bench_shmem.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) -I$(MODDIR) $^ -o $@ $(OSHLIBS)

# --- Test / Bench ---

test: $(BUILDDIR)/bench_shmem
	$(OSHRUN) -np 2 $(BUILDDIR)/bench_shmem

bench: $(BUILDDIR)/bench_shmem
	@echo "=== local (2 PEs same node) ==="
	$(OSHRUN) -np 2 $(BUILDDIR)/bench_shmem
	@echo ""
	@echo "=== cross-node (h262-4 -> h262-3) ==="
	$(OSHRUN) -np 2 --host 10.10.10.74:1,10.10.10.73:1 \
	    --map-by :OVERSUBSCRIBE $(BUILDDIR)/bench_shmem

# --- Clean ---

clean:
	rm -rf $(BUILDDIR)
