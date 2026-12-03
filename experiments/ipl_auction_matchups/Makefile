# IPL 2027 auction look-alike engine - GEMM optimisation levels on real data
#
#   make data       pre-aggregate Cricsheet zips in data/raw/cricsheet/ (or fetch IPL-only data)
#   make            build ./auction_engine
#   make run        benchmark L0-L3 on one lens   -> results/benchmark_auction.csv, lookalikes.csv
#   make sweep      full refresh for every preset lens with L3 -> results/lens_sweep.csv
#   make bench      data + run + sweep
#   make profile    Linux perf stat, L0 (i-j-k) vs L1 (i-k-j)
#   make notebook   execute auction_dashboard.ipynb in place (needs jupyter)
#   make config     print the detected toolchain and flags
#
# CUDA (Linux + NVIDIA GPU, e.g. a Kaggle T4):
#   make cuda       build ./auction_engine_cuda (L0-L3 plus the CUDA level L4)
#   make test-cuda  L4 vs a float64 CPU reference on awkward rectangular shapes
#   make run-cuda   benchmark L0-L4 on one lens  -> results/benchmark_auction.csv
#   make sweep-cuda full refresh for every preset lens with L4 -> results/lens_sweep.csv
#
# Overridable: CXX, ARCH_FLAGS, LIBOMP_PREFIX, THREADS, REPEATS, LENS, POOL, PYTHON,
#              NVCC, CUDA_ARCH (default -arch=native; e.g. CUDA_ARCH=-arch=sm_75 for a T4)

UNAME_S := $(shell uname -s)
UNAME_M := $(shell uname -m)

TARGET   := auction_engine
SRC      := auction_engine.cpp
HDRS     := gemm_kernels.hpp
CUDA_TARGET := auction_engine_cuda
CUDA_TEST   := test_gemm_cuda
CUDA_SRC    := gemm_cuda.cu
NVCC        ?= nvcc
CUDA_ARCH   ?= -arch=native
NVCCFLAGS   ?= -O3 -std=c++17 $(CUDA_ARCH) -I. -Xcompiler -Wall,-Wno-unknown-pragmas -lineinfo
CUDA_BUILD  := build-cuda
DATA     := data/matchups.csv
PYTHON   ?= python3

OUT_DIR  ?= results
REPEATS  ?= 3
LENS     ?=
POOL     ?=
THREADS  ?=

BASE_FLAGS := -std=c++17 -O3 -Wall -Wextra -I.

# --- SIMD target ------------------------------------------------------------
# x86-64: AVX2 + FMA (8-wide float). Apple Silicon / AArch64: NEON is always
# on; -mcpu=native also enables the core's FMA and scheduling model.
ifeq ($(UNAME_M),x86_64)
  ARCH_FLAGS ?= -mavx2 -mfma
else ifeq ($(UNAME_M),amd64)
  ARCH_FLAGS ?= -mavx2 -mfma
else
  ARCH_FLAGS ?= -mcpu=native
endif

# --- OpenMP -----------------------------------------------------------------
ifeq ($(UNAME_S),Darwin)
  # Apple Clang has no bundled OpenMP runtime: brew install libomp
  CXX           := clang++
  LIBOMP_PREFIX ?= $(shell brew --prefix libomp 2>/dev/null || echo /opt/homebrew/opt/libomp)
  OMP_CFLAGS    := -Xpreprocessor -fopenmp -I$(LIBOMP_PREFIX)/include
  OMP_LDFLAGS   := -L$(LIBOMP_PREFIX)/lib -lomp -Wl,-rpath,$(LIBOMP_PREFIX)/lib
else
  CXX           ?= g++
  OMP_CFLAGS    := -fopenmp
  OMP_LDFLAGS   := -fopenmp
endif

CXXFLAGS ?= $(BASE_FLAGS) $(ARCH_FLAGS) $(OMP_CFLAGS)
LDFLAGS  ?= $(OMP_LDFLAGS)

RUN_ENV := $(if $(THREADS),OMP_NUM_THREADS=$(THREADS),)

POOL_ARG := $(if $(POOL),--pool $(POOL),)

.PHONY: all data run sweep bench war-room study nsys profile notebook config clean distclean cuda test-cuda run-cuda sweep-cuda

all: $(TARGET)

data: $(DATA)

# The prepared CSVs are committed. Rebuild them only when new Cricsheet zips are
# dropped into data/raw/cricsheet/ (not when prepare_data.py merely has a newer
# timestamp after a git checkout, which would otherwise fall back to IPL-only data).
$(DATA): $(wildcard data/raw/cricsheet/*_json.zip)
	$(PYTHON) prepare_data.py

$(TARGET): $(SRC) $(HDRS)
	$(CXX) $(CXXFLAGS) $(SRC) -o $@ $(LDFLAGS)

run: $(TARGET) $(DATA)
	$(RUN_ENV) ./$(TARGET) $(if $(LENS),--lens $(LENS),) --out $(OUT_DIR) --repeats $(REPEATS) $(POOL_ARG)

sweep: $(TARGET) $(DATA)
	$(RUN_ENV) ./$(TARGET) --sweep --out $(OUT_DIR) --repeats $(REPEATS) $(POOL_ARG)

bench: run sweep

# Auction war-room page: top-20 look-alikes for every lens (separate folder, so the
# benchmark timings in $(OUT_DIR)/lens_sweep.csv are kept), then one self-contained HTML.
war-room: $(TARGET) $(DATA)
	mkdir -p $(OUT_DIR)/war_room
	$(RUN_ENV) ./$(TARGET) --sweep --topk 20 --repeats 1 --out $(OUT_DIR)/war_room $(POOL_ARG)
	$(PYTHON) scripts/build_war_room.py --looks $(OUT_DIR)/war_room/lookalikes_by_lens.csv

# Report study: machine peaks, L3 thread scaling, L2/L3 tile sweep, roofline points.
study: $(TARGET) $(DATA)
	mkdir -p $(OUT_DIR)/study
	$(RUN_ENV) ./$(TARGET) --study $(if $(LENS),--lens $(LENS),) --out $(OUT_DIR)/study --repeats $(REPEATS)

# --- CUDA level L4 ------------------------------------------------------------
# The host code is compiled by the normal C++ compiler (OpenMP + SIMD flags kept),
# the kernel by nvcc, and nvcc links the two with the CUDA runtime.
cuda: $(CUDA_TARGET)

$(CUDA_BUILD)/gemm_cuda.o: $(CUDA_SRC) $(HDRS)
	@mkdir -p $(CUDA_BUILD)
	$(NVCC) $(NVCCFLAGS) -c $(CUDA_SRC) -o $@

$(CUDA_BUILD)/auction_engine.o: $(SRC) $(HDRS)
	@mkdir -p $(CUDA_BUILD)
	$(CXX) $(CXXFLAGS) -DGEMM_WITH_CUDA -c $(SRC) -o $@

$(CUDA_BUILD)/test_gemm_cuda.o: tests/test_gemm_cuda.cpp $(HDRS)
	@mkdir -p $(CUDA_BUILD)
	$(CXX) $(CXXFLAGS) -DGEMM_WITH_CUDA -c tests/test_gemm_cuda.cpp -o $@

$(CUDA_TARGET): $(CUDA_BUILD)/auction_engine.o $(CUDA_BUILD)/gemm_cuda.o
	$(NVCC) $(CUDA_ARCH) $^ -o $@ -Xcompiler -fopenmp

$(CUDA_TEST): $(CUDA_BUILD)/test_gemm_cuda.o $(CUDA_BUILD)/gemm_cuda.o
	$(NVCC) $(CUDA_ARCH) $^ -o $@ -Xcompiler -fopenmp

test-cuda: $(CUDA_TEST)
	./$(CUDA_TEST)

# Nsight Systems timelines of L4 and L5 (copies vs kernel on one time axis).
nsys: $(CUDA_TARGET) $(DATA)
	mkdir -p $(OUT_DIR)/nsys
	nsys profile --force-overwrite true -o $(OUT_DIR)/nsys/L4 --stats=true ./$(CUDA_TARGET) --only 4 --no-verify --repeats 3 --out $(OUT_DIR)/nsys/run_L4
	nsys profile --force-overwrite true -o $(OUT_DIR)/nsys/L5 --stats=true ./$(CUDA_TARGET) --only 5 --no-verify --repeats 3 --out $(OUT_DIR)/nsys/run_L5

run-cuda: $(CUDA_TARGET) $(DATA)
	$(RUN_ENV) ./$(CUDA_TARGET) $(if $(LENS),--lens $(LENS),) --out $(OUT_DIR) --repeats $(REPEATS) $(POOL_ARG)

sweep-cuda: $(CUDA_TARGET) $(DATA)
	$(RUN_ENV) ./$(CUDA_TARGET) --sweep --sweep-level 5 --out $(OUT_DIR) --repeats $(REPEATS) $(POOL_ARG)

profile: $(TARGET) $(DATA)
	./scripts/profile_perf.sh

notebook:
	jupyter nbconvert --to notebook --execute --inplace auction_dashboard.ipynb

config:
	@echo "OS / arch : $(UNAME_S) / $(UNAME_M)"
	@echo "CXX       : $(CXX)"
	@echo "CXXFLAGS  : $(CXXFLAGS)"
	@echo "LDFLAGS   : $(LDFLAGS)"
	@echo
	@echo "Equivalent one-liners:"
	@echo "  Linux (GCC): g++ -std=c++17 -O3 -fopenmp -mavx2 -mfma -I. $(SRC) -o $(TARGET)"
	@echo "  Linux ARM  : g++ -std=c++17 -O3 -fopenmp -mcpu=native -I. $(SRC) -o $(TARGET)"
	@echo "  macOS      : clang++ -std=c++17 -O3 -mcpu=native -Xpreprocessor -fopenmp \\"
	@echo "               -I\$$(brew --prefix libomp)/include -I. $(SRC) -o $(TARGET) \\"
	@echo "               -L\$$(brew --prefix libomp)/lib -lomp"

clean:
	rm -f $(TARGET) $(CUDA_TARGET) $(CUDA_TEST)
	rm -rf $(CUDA_BUILD)

distclean: clean
	rm -rf $(OUT_DIR) perf data
