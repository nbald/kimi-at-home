# kimi-engine Makefile
#
# Compilers:
#   make              — gfortran (fast dev iteration)
#   make FC=nvfortran — nvfortran (CUDA Fortran, -tp=zen2)

FC       := gfortran
CC       ?= gcc
OSHFORT  ?= oshfort
OSHRUN   ?= oshrun

SRCDIR   := src
TESTDIR  := tests
BUILDDIR := build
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

OSHFLAGS := $(shell $(OSHFORT) --showme:compile 2>/dev/null)
OSHLIBS  := $(shell $(OSHFORT) --showme:link 2>/dev/null)

# --- Targets ---

.PHONY: all clean test bench dirs

all: dirs $(BUILDDIR)/bench_shmem $(BUILDDIR)/test_gguf

dirs:
	@mkdir -p $(BUILDDIR) $(MODDIR)

# === src/ modules ===

$(BUILDDIR)/fmmap.o: $(SRCDIR)/fmmap.f90 | dirs
	$(FC) $(FFLAGS) -c $< -o $@

$(BUILDDIR)/shmem.o: $(SRCDIR)/shmem.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) -c $< -o $@

$(BUILDDIR)/gguf.o: $(SRCDIR)/gguf.f90 $(BUILDDIR)/fmmap.o | dirs
	$(FC) $(FFLAGS) -c $< -o $@

# === tests/ ===

$(BUILDDIR)/bench_shmem: $(BUILDDIR)/shmem.o $(TESTDIR)/bench_shmem.f90 | dirs
	$(FC) $(FFLAGS) $(OSHFLAGS) $^ -o $@ $(OSHLIBS)

$(BUILDDIR)/test_gguf: $(BUILDDIR)/fmmap.o $(BUILDDIR)/gguf.o \
                       $(TESTDIR)/test_gguf.f90 | dirs
	$(FC) $(FFLAGS) $^ -o $@

# === test / bench ===

test: $(BUILDDIR)/test_gguf
	$(BUILDDIR)/test_gguf $(or $(GGUF),$(error set GGUF=/path/to/shard.gguf))

bench: $(BUILDDIR)/bench_shmem
	@echo "=== SHMEM local (2 PEs) ==="
	$(OSHRUN) -np 2 $(BUILDDIR)/bench_shmem
	@echo ""
	@echo "=== SHMEM cross-node (h262-4 -> h262-3) ==="
	$(OSHRUN) -np 2 --host 10.10.10.74:1,10.10.10.73:1 \
	    --map-by :OVERSUBSCRIBE $(BUILDDIR)/bench_shmem

clean:
	rm -rf $(BUILDDIR)
