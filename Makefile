CXX ?= g++
# ARCH=-march=native tunes the binary for this machine; `make ARCH=` builds a portable binary.
ARCH ?= -march=native
# OPENMP=0 drops -fopenmp (no libomp on the machine); the loops still run, serially.
OPENMP ?= 1
# EXTRA_CXXFLAGS / EXTRA_LDFLAGS carry toolchain-specific flags (libomp paths,
# static linking) without replacing the defaults.
OMPFLAGS := $(if $(filter 0,$(OPENMP)),,-fopenmp)
OMP_LIBS :=
# Apple clang has no -fopenmp; Homebrew's libomp is the drop-in and wants the
# flag passed to the preprocessor plus an include path of its own.
ifeq ($(shell uname -s),Darwin)
LIBOMP := $(shell brew --prefix libomp 2>/dev/null)
ifeq ($(OPENMP),0)
else ifneq (,$(LIBOMP))
OMPFLAGS := -Xpreprocessor -fopenmp -I$(LIBOMP)/include
OMP_LIBS := -L$(LIBOMP)/lib -lomp
else
$(warning libomp not found: brew install libomp, or make OPENMP=0 - building without OpenMP)
OMPFLAGS :=
endif
endif
CXXFLAGS ?= -std=c++17 -O3 $(ARCH) -Wall -Wextra -Isrc
LDFLAGS ?= $(OMPFLAGS) $(OMP_LIBS) -ldl
VIC_ARCH ?= $(ARCH)
CXXFLAGS += $(OMPFLAGS) -MMD -MP -DVIC_ARCH="\"$(VIC_ARCH)\""
CXXFLAGS += $(EXTRA_CXXFLAGS)
LDFLAGS += $(EXTRA_LDFLAGS)

# AX_GPU=1 builds the OpenCL backend (needs an OpenCL driver at runtime).
# macOS always builds the Metal backend: system frameworks only, no vendored code.
AX_GPU ?= 0
ifeq ($(AX_GPU),1)
CXXFLAGS += -DVIC_AX_OPENCL
LDFLAGS += -ldl
endif

# Windows (MinGW-w64 cross build): static runtime, Winsock for the HTTP layer,
# no -ldl. `make CXX=x86_64-w64-mingw32-g++ ARCH=`
ifneq (,$(findstring mingw,$(CXX)))
CXXFLAGS += -DVIC_WINDOWS
LDFLAGS := -fopenmp -static -static-libgcc -static-libstdc++ -lws2_32
endif

METAL_OBJ :=
ifeq ($(shell uname -s),Darwin)
CXXFLAGS += -DVIC_AX_METAL
METAL_OBJ := $(BUILD)/ax/ax_metal.o
LDFLAGS += -framework Metal -framework Foundation
endif

BUILD ?= build
LIB_SRC := src/json.cpp src/sha256.cpp src/plat.cpp src/vic.cpp src/tokenizer.cpp src/model.cpp src/convert.cpp src/gguf.cpp src/torch.cpp src/compress.cpp \
           src/ax/ax.cpp src/ax/kernels.cpp src/ax/ax_gpu.cpp src/ax/ax_jit.cpp src/ax/ax_npu.cpp src/ax/devices.cpp \
           src/agents.cpp src/apikeys.cpp src/gallery.cpp src/mcp.cpp src/http.cpp src/studio.cpp src/studio_agents.cpp src/studio_gallery.cpp src/studio_mcp.cpp src/ui_assets.cpp src/box/box.cpp
LIB_OBJ := $(LIB_SRC:src/%.cpp=$(BUILD)/%.o)

# The CUDA/ROCm kernels are compiled at run time by the vendor compiler, so the
# C++ side needs them as text: this rule wraps src/ax/gpu_kernels.inc in a raw
# string. The same file is compiled by the host compiler in tests.
GPU_KERNELS_HDR := $(BUILD)/gpu_kernels_src.h
CXXFLAGS += -I$(BUILD)
$(GPU_KERNELS_HDR): src/ax/gpu_kernels.inc
	@mkdir -p $(BUILD)
	{ printf 'static const char* kKernelSource = R"KSRC(\n'; cat $<; printf ')KSRC";\n'; } > $@
$(BUILD)/ax/ax_jit.o: $(GPU_KERNELS_HDR)

all: $(BUILD)/vic

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/%.o: src/%.cpp | $(BUILD)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

# Objective-C++ source (Metal): no ARC, so its id members can live in plain
# C++ structs. Only reached on macOS, where METAL_OBJ is set above.
$(BUILD)/%.o: src/%.mm | $(BUILD)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -fno-objc-arc -c $< -o $@

$(BUILD)/tests.o: tests/tests.cpp | $(BUILD)
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(BUILD)/vic: $(LIB_OBJ) $(BUILD)/main.o $(METAL_OBJ)
	$(CXX) $^ -o $@ $(LDFLAGS)

$(BUILD)/tests: $(LIB_OBJ) $(BUILD)/tests.o $(METAL_OBJ)
	$(CXX) $^ -o $@ $(LDFLAGS)

-include $(LIB_OBJ:.o=.d) $(METAL_OBJ:.o=.d) $(BUILD)/main.d $(BUILD)/tests.d

# The container tests run a static probe inside the sandbox; a toolchain without
# a static libc skips them instead of failing the build.
$(BUILD)/box_probe: tests/box_probe.c | $(BUILD)
	-$(CC) -O2 -static -w $< -o $@ 2>/dev/null

# A tiny cblas provider used by the device tests (see tests/blas_probe.c).
$(BUILD)/blas_probe.so: tests/blas_probe.c | $(BUILD)
	$(CC) -O2 -shared -fPIC -w $< -o $@

test: $(BUILD)/tests $(BUILD)/box_probe $(BUILD)/blas_probe.so
	./$(BUILD)/tests

# Re-embeds web/* into src/ui_assets.cpp (committed; make test catches staleness).
assets:
	python3 tools/embed_assets.py

clean:
	rm -rf $(BUILD) *.vic

.PHONY: all test clean assets
