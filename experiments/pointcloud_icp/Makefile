# Point-cloud ICP experiment: kNN as GEMM + argmin, levels L0-L6.
#
#   make data          download + convert the scans (python3 prepare_data.py; BIG=1 adds the 3.6 M dragon)
#   make bench         CPU levels L0-L3 on the default scene
#   make cuda          build ./knn_engine_cuda (L0-L6)       CUDA_ARCH=-arch=sm_120 for an RTX 50-series
#   make test-cuda     GPU levels against float64 on awkward shapes
#   make run-cuda      L0-L6 benchmark, size sweep and ICP with the GPU build
#
# Variables: SCENE (default dragon), REPEATS (3), THREADS (OpenMP threads), CXX, NVCC, CUDA_ARCH.

CXX       ?= g++
NVCC      ?= nvcc
PYTHON    ?= python3
CUDA_ARCH ?= -arch=native
SCENE     ?= dragon
REPEATS   ?= 3
OUT_DIR   ?= results

UNAME_M := $(shell uname -m)
ifeq ($(UNAME_M),arm64)
ARCH_FLAGS ?= -mcpu=native
else ifeq ($(UNAME_M),aarch64)
ARCH_FLAGS ?= -mcpu=native
else
ARCH_FLAGS ?= -march=native
endif

CXXFLAGS  ?= -O3 -std=c++17 $(ARCH_FLAGS) -fopenmp -Wall -Wextra
NVCCFLAGS ?= -O3 -std=c++17 $(CUDA_ARCH) -I. -Xcompiler -Wall,-Wno-unknown-pragmas -lineinfo
RUN_ENV   := $(if $(THREADS),OMP_NUM_THREADS=$(THREADS),)
BIG_ARG   := $(if $(BIG),--big,)
DATA      := data/dragon.f32
BUILD     := build-cuda

.PHONY: all data bench scale icp cuda test-cuda run-cuda notebook clean

all: knn_engine

data: $(DATA)
$(DATA):
	$(PYTHON) prepare_data.py $(BIG_ARG)

knn_engine: knn_engine.cpp knn_kernels.hpp
	$(CXX) $(CXXFLAGS) knn_engine.cpp -o $@

bench: knn_engine $(DATA)
	mkdir -p $(OUT_DIR)
	$(RUN_ENV) ./knn_engine --scene $(SCENE) --out $(OUT_DIR) --repeats $(REPEATS)

scale: knn_engine $(DATA)
	mkdir -p $(OUT_DIR)
	$(RUN_ENV) ./knn_engine --scale --out $(OUT_DIR) --repeats $(REPEATS)

icp: knn_engine $(DATA)
	mkdir -p $(OUT_DIR)
	$(RUN_ENV) ./knn_engine --icp --scene $(SCENE) --icp-levels 3 --out $(OUT_DIR)

# --- CUDA levels L4-L6 --------------------------------------------------------
$(BUILD)/knn_engine.o: knn_engine.cpp knn_kernels.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DKNN_WITH_CUDA -c knn_engine.cpp -o $@

$(BUILD)/knn_cuda.o: knn_cuda.cu knn_kernels.hpp
	@mkdir -p $(BUILD)
	$(NVCC) $(NVCCFLAGS) -c knn_cuda.cu -o $@

$(BUILD)/test_knn_cuda.o: tests/test_knn_cuda.cpp knn_kernels.hpp
	@mkdir -p $(BUILD)
	$(CXX) $(CXXFLAGS) -DKNN_WITH_CUDA -I. -c tests/test_knn_cuda.cpp -o $@

knn_engine_cuda: $(BUILD)/knn_engine.o $(BUILD)/knn_cuda.o
	$(NVCC) $(CUDA_ARCH) $^ -o $@ -Xcompiler -fopenmp

test_knn_cuda: $(BUILD)/test_knn_cuda.o $(BUILD)/knn_cuda.o
	$(NVCC) $(CUDA_ARCH) $^ -o $@ -Xcompiler -fopenmp

cuda: knn_engine_cuda

test-cuda: test_knn_cuda
	./test_knn_cuda

run-cuda: knn_engine_cuda $(DATA)
	mkdir -p $(OUT_DIR)
	$(RUN_ENV) ./knn_engine_cuda --scene $(SCENE) --out $(OUT_DIR) --repeats $(REPEATS)
	$(RUN_ENV) ./knn_engine_cuda --scale --out $(OUT_DIR) --repeats $(REPEATS)
	$(RUN_ENV) ./knn_engine_cuda --icp --scene $(SCENE) --out $(OUT_DIR)

notebook:
	jupyter lab icp_dashboard.ipynb

clean:
	rm -rf knn_engine knn_engine_cuda test_knn_cuda $(BUILD)
