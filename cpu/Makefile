# Build all CPU study programs into bin/ and run the ones this CPU supports.
#   make          build everything (AVX2/AMX code is compiled even if the CPU lacks it;
#                 stencil/blur_ispc is built only if `ispc` is installed)
#   make run      run each program, print PASS/FAIL/SKIP and wall time
#   make clean
# Programs exit 0 on pass, 77 on "skipped (unsupported hardware)", anything else on failure.

CC      ?= gcc
CFLAGS  ?= -std=gnu11 -O2 -Wall -Wextra
LDLIBS  := -lm
BIN     := bin

OMP     := -fopenmp
AVX2    := -mavx2 -mfma
AMX     := -mamx-tile -mamx-int8

# name:source pairs, grouped by the extra flags they need
PLAIN   := stencil/blur_im2col simd/vec_sum attention/softmax quant/int4 \
           misc/bit_hacks misc/bit_hacks2 misc/bit_hacks3
OPENMP  := stencil/blur stencil/heat_eq_1d stencil/gauss_seidel misc/sinsum attention/attention
SIMD    := simd/reduction_add simd/reduction_max simd/cum_sum simd/fma_test
AMXSRC  := amx/amx_tile

ALL     := $(PLAIN) $(OPENMP) $(SIMD) $(AMXSRC)
BINS    := $(addprefix $(BIN)/,$(notdir $(ALL)))

# Runtime CPU feature checks (from /proc/cpuinfo) used by `make run`.
HAS_AVX2 := $(shell grep -qw avx2 /proc/cpuinfo && grep -qw fma /proc/cpuinfo && echo 1)

.PHONY: all run clean
all: $(BINS) $(ISPC_BIN)

# Optional: the ISPC blur is built only when the ispc compiler is on PATH.
ISPC     ?= ispc
ifneq ($(shell command -v $(ISPC) 2>/dev/null),)
ISPC_BIN := $(BIN)/blur_ispc
EXTRA_RUN := blur_ispc
$(BIN)/tiled_blur_ispc.o: stencil/tiled_blur.ispc | $(BIN)
	$(ISPC) -O2 --pic $< -o $@
$(BIN)/blur_ispc: stencil/blur_ispc.c $(BIN)/tiled_blur_ispc.o common.h | $(BIN)
	$(CC) $(CFLAGS) $< $(BIN)/tiled_blur_ispc.o -o $@ $(LDLIBS)
endif

$(BIN):
	mkdir -p $@

define rule
$(BIN)/$(notdir $(1)): $(1).c common.h | $(BIN)
	$$(CC) $$(CFLAGS) $(2) $$< -o $$@ $$(LDLIBS)
endef
$(foreach s,$(PLAIN),$(eval $(call rule,$(s),)))
$(foreach s,$(OPENMP),$(eval $(call rule,$(s),$(OMP))))
$(foreach s,$(SIMD),$(eval $(call rule,$(s),$(AVX2))))
$(foreach s,$(AMXSRC),$(eval $(call rule,$(s),$(AMX))))

# AVX2 programs are skipped by the Makefile when the CPU lacks AVX2/FMA;
# amx_tile checks CPUID itself and exits 77 when AMX is unavailable.
SKIP_LIST := $(if $(HAS_AVX2),,$(notdir $(SIMD)))

run: all
	@fail=0; \
	for p in $(notdir $(ALL)) $(EXTRA_RUN); do \
	  case " $(SKIP_LIST) " in *" $$p "*) printf '%-14s SKIP (no AVX2/FMA)\n' $$p; continue;; esac; \
	  t0=$$(date +%s%N); \
	  out=$$(./$(BIN)/$$p 2>&1); rc=$$?; \
	  t1=$$(date +%s%N); ms=$$(( (t1 - t0) / 1000000 )); \
	  if [ $$rc -eq 0 ]; then st=PASS; elif [ $$rc -eq 77 ]; then st=SKIP; else st=FAIL; fail=1; fi; \
	  printf '%-14s %s %6d ms   %s\n' $$p $$st $$ms "$$(echo "$$out" | grep -v -E '^(PASS|FAIL) ' | tail -n 1)"; \
	done; \
	exit $$fail

clean:
	rm -rf $(BIN)
