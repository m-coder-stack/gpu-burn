ifneq ("$(wildcard /usr/bin/nvcc)", "")
CUDAPATH ?= /usr
else ifneq ("$(wildcard /usr/local/cuda/bin/nvcc)", "")
CUDAPATH ?= /usr/local/cuda
endif

IS_JETSON   ?= $(shell if grep -Fwq "Jetson" /proc/device-tree/model 2>/dev/null; then echo true; else echo false; fi)
NVCC        :=  ${CUDAPATH}/bin/nvcc
CCPATH      ?=

override CFLAGS   ?=
override CFLAGS   += -O3
override CFLAGS   += -Wno-unused-result
override CFLAGS   += -I${CUDAPATH}/include
override CFLAGS   += -std=c++11
override CFLAGS   += -DIS_JETSON=${IS_JETSON}

override LDFLAGS  ?=
override LDFLAGS  += -lcuda
override LDFLAGS  += -L${CUDAPATH}/lib64
override LDFLAGS  += -L${CUDAPATH}/lib64/stubs
override LDFLAGS  += -L${CUDAPATH}/lib
override LDFLAGS  += -L${CUDAPATH}/lib/stubs
override LDFLAGS  += -Wl,-rpath=${CUDAPATH}/lib64
override LDFLAGS  += -Wl,-rpath=${CUDAPATH}/lib
override LDFLAGS  += -lcublas
override LDFLAGS  += -lcudart

COMPUTE      ?= 75
CUDA_VERSION ?= 11.8.0
IMAGE_DISTRO ?= ubi8

override NVCCFLAGS ?=
override NVCCFLAGS += -I${CUDAPATH}/include
ifneq ($(strip $(COMPUTE)),)
override NVCCFLAGS += -arch=compute_$(subst .,,${COMPUTE})
endif

IMAGE_NAME ?= gpu-burn

.PHONY: clean

gpu_burn: gpu_burn-drv.o compare.fatbin
	g++ -o $@ $< -O3 ${LDFLAGS}

%.o: %.cpp
	g++ ${CFLAGS} -c $<

%.fatbin: %.cu
	PATH="${PATH}:${CCPATH}:." ${NVCC} ${NVCCFLAGS} -fatbin $< -o $@

clean:
	$(RM) *.fatbin *.o gpu_burn gpu_burn_supa

SUPA_SDK ?= /usr/local/birensupa/sdk/latest
SUPA_ARCH ?= arch_20
BRCC ?= $(SUPA_SDK)/brcc/bin/brcc
SUPA_LIB := $(SUPA_SDK)/targets/x86_64-linux/lib

.PHONY: supa
supa: gpu_burn_supa

gpu_burn_supa: supa/burn.cu supa/options.hpp
	SUPA_PATH="$(SUPA_SDK)/supa" PATH="$(SUPA_SDK)/brcc/bin:$$PATH" \
	  "$(BRCC)" -x supa --supa-gpu-arch=$(SUPA_ARCH) -std=c++17 -O3 \
	  -I"$(SUPA_SDK)/sublas/include" $< -L"$(SUPA_LIB)" -lsublas \
	  -Wl,-rpath,$(SUPA_LIB) -o $@

image:
	docker build --build-arg COMPUTE=${COMPUTE} --build-arg CUDA_VERSION=${CUDA_VERSION} --build-arg IMAGE_DISTRO=${IMAGE_DISTRO} -t ${IMAGE_NAME} .
