NVCC      ?= nvcc
ARCH      ?= native
NVCCFLAGS ?= -O3 -lineinfo -std=c++17 -arch=$(ARCH) -Iinclude

SRC  := src/main.cu src/kmeans_cpu.cpp src/verify.cpp src/kmeans_baseline.cu src/kmeans_opt.cu
HDRS := include/kmeans.h include/cuda_utils.h include/verify.h

.PHONY: all clean

all: kmeans

kmeans: $(SRC) $(HDRS)
	$(NVCC) $(NVCCFLAGS) $(SRC) -o $@

clean:
	rm -f kmeans kmeans.exe
