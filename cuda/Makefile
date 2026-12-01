# Build all CUDA programs into bin/.
#   make ARCH=sm_86     build everything (default sm_86 = RTX 3090)
#   make run            run every binary in order, stop at the first failure
#   make clean
# Needs a GPU only for `make run`; building works without one.
NVCC  ?= nvcc
ARCH  ?= sm_86
NVFLAGS := -O3 -std=c++17 -arch=$(ARCH) -lineinfo -Xcompiler -Wall

# directory/program, in run order
PROGS := 00_device_query/device_query \
         01_vector_add/vector_add \
         02_elementwise/elementwise \
         03_reduction/reduction \
         04_scan/scan \
         05_matmul/matmul \
         06_conv1d/conv1d \
         07_softmax/softmax \
         08_flash_attention/flash_attn \
         09_image/upsample \
         10_dropout/dropout \
         11_thrust/thrust_basics

BINS := $(addprefix bin/,$(notdir $(PROGS)))

all: $(BINS)

define RULE
bin/$(notdir $(1)): $(1).cu common.cuh
	@mkdir -p bin
	$(NVCC) $(NVFLAGS) $$< -o $$@
endef
$(foreach p,$(PROGS),$(eval $(call RULE,$(p))))

run: all
	@for b in $(BINS); do \
	    echo "=== $$b"; \
	    ./$$b || { echo "FAILED: $$b"; exit 1; }; \
	done

clean:
	rm -rf bin

.PHONY: all run clean
