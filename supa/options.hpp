#pragma once
#include <charconv>
#include <climits>
#include <cstdio>
#include <stdexcept>
#include <string>

struct Options {
    int device = 0;
    int size = 2048;
    int seconds = 60;
    int memory = 256;
    bool percent = false;
    bool self_test = false;
    bool list = false;
    bool help = false;
    std::string mode = "gemm";
    std::string dtype = "fp32";
};

inline void usage() {
    std::puts("gpu_burn_supa [-l] [-i DEVICE] [-m MiB|N%] [--size N]\n"
              "              [--mode gemm|fma] [--dtype fp16|fp32|fp64] [--self-test] [SECONDS]\n"
              "Defaults: device 0, 256 MiB, N=2048, FP32 GEMM, 60 seconds.\n"
              "GEMM supports FP32. FMA supports all three precisions. -d selects FP64.");
}

inline int number(const std::string& value, int minimum, int maximum) {
    int n = 0;
    auto parsed = std::from_chars(value.data(), value.data()+value.size(), n);
    if (parsed.ec != std::errc{} || parsed.ptr != value.data()+value.size() ||
        n < minimum || n > maximum)
        throw std::invalid_argument("number out of range: " + value);
    return n;
}

inline Options parse(int argc, char** argv) {
    Options o;
    bool got_seconds = false;
    for (int i=1; i<argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() -> std::string {
            if (++i == argc) throw std::invalid_argument("missing value for " + arg);
            return argv[i];
        };
        if (arg == "-h" || arg == "--help") o.help = true;
        else if (arg == "-l") o.list = true;
        else if (arg == "-i") o.device = number(next(), 0, INT_MAX);
        else if (arg == "--size") o.size = number(next(), 1, 8192);
        else if (arg == "--dtype") o.dtype = next();
        else if (arg == "--mode") o.mode = next();
        else if (arg == "--self-test") o.self_test = true;
        else if (arg == "-d") o.dtype = "fp64";
        else if (arg == "-m") {
            auto v = next();
            o.percent = !v.empty() && v.back() == '%';
            if (o.percent) v.pop_back();
            o.memory = number(v, 1, o.percent ? 100 : INT_MAX);
        } else if (!arg.empty() && arg[0] != '-' && !got_seconds) {
            o.seconds = number(arg, 1, INT_MAX);
            got_seconds = true;
        } else throw std::invalid_argument("unexpected argument: " + arg);
    }
    if (o.mode != "gemm" && o.mode != "fma") throw std::invalid_argument("unknown workload");
    if (o.dtype != "fp16" && o.dtype != "fp32" && o.dtype != "fp64")
        throw std::invalid_argument("unknown dtype");
    if (o.mode == "gemm" && o.dtype != "fp32")
        throw std::invalid_argument("SUPA GEMM supports fp32; use --mode fma for fp16/fp64");
    return o;
}
