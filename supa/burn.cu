#include <supa_runtime.h>
#include <device/supa_fp16.h>
#include <sublas.h>

#include "options.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <type_traits>

using Clock = std::chrono::steady_clock;
constexpr size_t MiB = 1024 * 1024;
constexpr int threads = 256;
constexpr int steps = 128;
volatile std::sig_atomic_t stopping = 0;
void request_stop(int) { stopping = 1; }

static void check(supaError_t status, const char* where) {
    if (status != supaSuccess) throw std::runtime_error(std::string(where) + ": " + supaGetErrorString(status));
}
static void check(sublasStatus_t status, const char* where) {
    if (status != SUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string(where) + ": suBLAS status " + std::to_string(int(status)));
}
#define CHECK(expr) check((expr), #expr)

struct DeviceBuffer {
    void* data = nullptr;
    explicit DeviceBuffer(size_t bytes) { CHECK(supaMalloc(&data, bytes)); }
    ~DeviceBuffer() { supaFree(data); }
    DeviceBuffer(const DeviceBuffer&) = delete;
};

struct Blas {
    sublasHandle_t handle{};
    explicit Blas(bool enable) { if (enable) CHECK(sublasCreate(&handle)); }
    ~Blas() { if (handle) sublasDestroy(handle); }
    Blas(const Blas&) = delete;
};

// Column-major FP32 inputs are small integers, so CPU dot products are exact.
__host__ __device__ float input_value(unsigned i, unsigned salt) {
    unsigned x = (i ^ salt) * 747796405u + 2891336453u;
    x = ((x >> ((x >> 28) + 4)) ^ x) * 277803737u;
    return float(int(x >> 29) - 3);
}

__global__ void fill_inputs(float* a, float* b, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) { a[i] = input_value(i, 13); b[i] = input_value(i, 91); }
}

// One four-lane group per thread; the recurrence stays finite in every precision.
__host__ __device__ float initial(int i) { return float(i % 251) / 256.0f; }
template<class T> __device__ T fused(T x, T c);
template<> __device__ float fused(float x, float c) { return fmaf(x,x,c); }
template<> __device__ double fused(double x, double c) { return fma(x,x,c); }
template<> __device__ __half fused(__half x, __half c) { return __hfma(x,x,c); }

template<class T> __global__ void run_fma(T* dst, int count, T bias) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = (count+3)/4;
    if (tid >= stride) return;
    T x[4];
    #pragma unroll
    for (int j=0; j<4; ++j) x[j] = T(initial(tid+j*stride));
    #pragma unroll 4
    for (int i=0; i<steps; ++i) {
        #pragma unroll
        for (int j=0; j<4; ++j) x[j] = fused(x[j], bias);
    }
    #pragma unroll
    for (int j=0; j<4; ++j) if (tid+j*stride < count) dst[tid+j*stride] = x[j];
}

template<class T> __global__ void compare(const T* ref, const T* out, int n, int* errors) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        double a = double(ref[i]), b = double(out[i]);
        if (!isfinite(a) || !isfinite(b) || a != b) atomicAdd(errors,1);
    }
}

template<class T> void verify_samples(const T* ref, const Options& o) {
    int n = o.size;
    for (int pos : {0, n*n/3, n*n/2, n*n-1}) {
        double expected;
        if (o.mode == "gemm") {
            expected = 0;
            for (int k=0; k<n; ++k)
                expected += input_value(pos%n+k*n,13) * input_value(k+(pos/n)*n,91);
        } else {
            T x = T(initial(pos));
            for (int i=0; i<steps; ++i) {
                if constexpr (std::is_same_v<T,double>) x = std::fma(x,x,-1.75);
                else x = T(std::fma(float(x),float(x),-1.75f));
            }
            expected = double(x);
        }
        T got;
        CHECK(supaMemcpy(&got,ref+pos,sizeof(T),supaMemcpyDeviceToHost));
        if (double(got) != expected)
            throw std::runtime_error("CPU reference mismatch at element " + std::to_string(pos));
    }
}

template<class T> int burn(const Options& o) {
    bool gemm = o.mode == "gemm";
    Blas blas(gemm);
    DeviceBuffer counter(sizeof(int));
    size_t free_bytes, total_bytes;
    CHECK(supaMemGetInfo(&free_bytes,&total_bytes));
    size_t budget = o.percent ? free_bytes*o.memory/100 : size_t(o.memory)*MiB;
    int n = o.size, count = n*n;
    size_t slot_bytes = size_t(count)*sizeof(T);
    size_t slots = budget/slot_bytes;
    size_t inputs = gemm ? 2 : 0;
    if (slots < inputs+2 || slots*slot_bytes > free_bytes)
        throw std::runtime_error("memory budget must fit available memory and at least " +
            std::to_string(inputs+2) + " buffers of " + std::to_string(slot_bytes) + " bytes");
    DeviceBuffer storage(slots*slot_bytes);
    auto base = static_cast<T*>(storage.data);
    auto ref = base+inputs*count;
    auto errors = static_cast<int*>(counter.data);
    size_t targets = slots-inputs-1;
    int grid = (count+threads-1)/threads;
    if (gemm) {
        auto a = reinterpret_cast<float*>(base);
        fill_inputs<<<grid,threads>>>(a,a+count,count);
        CHECK(supaGetLastError());
    }
    auto compute = [&](T* dst) {
        if (gemm) {
            auto a = reinterpret_cast<float*>(base);
            float alpha=1, beta=0;
            CHECK(sublasSgemm(blas.handle,SUBLAS_OP_N,SUBLAS_OP_N,n,n,n,&alpha,a,n,
                              a+count,n,&beta,reinterpret_cast<float*>(dst),n));
        } else {
            run_fma<<<((count+3)/4+threads-1)/threads,threads>>>(dst,count,T(-1.75f));
            CHECK(supaGetLastError());
        }
    };
    auto differences = [&](T* dst) {
        CHECK(supaMemset(errors,0,sizeof(int)));
        compare<<<grid,threads>>>(ref,dst,count,errors);
        CHECK(supaGetLastError());
        int bad;
        CHECK(supaMemcpy(&bad,errors,sizeof(int),supaMemcpyDeviceToHost));
        return bad;
    };
    std::printf("device=%d mode=%s dtype=%s size=%d allocated_MiB=%.2f output_slots=%zu\n",
        o.device,o.mode.c_str(),o.dtype.c_str(),n,slots*slot_bytes/double(MiB),targets+1);
    compute(ref);
    CHECK(supaDeviceSynchronize());
    verify_samples(ref,o);
    if (o.self_test) {
        auto dst = ref+count;
        CHECK(supaMemcpy(dst,ref,slot_bytes,supaMemcpyDeviceToDevice));
        CHECK(supaMemset(dst,0xff,sizeof(T)));
        if (differences(dst) != 1) throw std::runtime_error("comparator injection self-test failed");
        std::puts("self_test=PASS injected_nan=1 detected=1");
    }
    auto start = Clock::now();
    double elapsed = 0, last_report = 0;
    unsigned long long completed = 0;
    // End-to-end rate includes compare and status readback. Reference setup is untimed.
    double ops = gemm ? 2.0*n*n*n : 2.0*count*steps;
    while (!stopping && elapsed < o.seconds) {
        size_t slot = 1+completed%targets;
        auto dst = ref+slot*count;
        compute(dst);
        int bad = differences(dst);
        if (bad) throw std::runtime_error("output slot " + std::to_string(slot) +
                                          " mismatched/nonfinite elements: " + std::to_string(bad));
        ++completed;
        elapsed = std::chrono::duration<double>(Clock::now()-start).count();
        if (elapsed-last_report >= 1.0) {
            std::printf("elapsed_s=%.2f checked=%llu effective_TFLOP/s=%.4f errors=0\n",
                        elapsed,completed,completed*ops/elapsed/1e12);
            last_report = elapsed;
        }
    }
    verify_samples(ref,o);
    std::printf("%s elapsed_s=%.3f checked=%llu targets_touched=%llu/%zu errors=0\n",
                stopping?"STOPPED":"PASS",elapsed,completed,
                std::min(completed,static_cast<unsigned long long>(targets)),targets);
    return stopping ? 130 : 0;
}

int main(int argc, char** argv) {
    try {
        auto o = parse(argc,argv);
        if (o.help) { usage(); return 0; }
        int devices;
        CHECK(supaGetDeviceCount(&devices));
        if (o.list) {
            for (int i=0; i<devices; ++i) {
                supaDeviceProp p{};
                CHECK(supaGetDeviceProperties(&p,i));
                std::printf("%d: %s (%zu MiB)\n",i,p.name,size_t(p.totalGlobalMem)/MiB);
            }
            return 0;
        }
        if (o.device >= devices) throw std::invalid_argument("device index out of range");
        CHECK(supaSetDevice(o.device));
        std::signal(SIGINT,request_stop);
        std::signal(SIGTERM,request_stop);
        std::setvbuf(stdout,nullptr,_IOLBF,0);
        if (o.dtype=="fp16") return burn<__half>(o);
        if (o.dtype=="fp64") return burn<double>(o);
        return burn<float>(o);
    } catch (const std::exception& e) {
        std::fprintf(stderr,"gpu_burn_supa: %s\n",e.what());
        return 1;
    }
}
