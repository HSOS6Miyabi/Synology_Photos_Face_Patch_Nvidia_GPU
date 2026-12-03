// SPDX-License-Identifier: GPL-3.0-only
#include <dlfcn.h>
#include <syslog.h>
#include <map>
#include <string>
#include <exception>
#include <stdexcept>
#include <cstdlib>

// Linux x86-64 Itanium C++ ABI: ExecutableNetwork has a nontrivial
// destructor, so the caller passes its return storage as the first argument.
using Config = std::map<std::string, std::string>;
using Load = void* (*)(void*, void*, const void*, const std::string&, const Config&);
#define IE_LOAD "_ZN15InferenceEngine4Core11LoadNetworkERKNS_10CNNNetworkERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt3mapIS9_S9_St4lessIS9_ESaISt4pairISA_S9_EEE"
#define CUDA_LOAD "_ZN15InferenceEngine4Core11CudaNetworkERKNS_10CNNNetworkERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt3mapIS9_S9_St4lessIS9_ESaISt4pairISA_S9_EEE"

static Load original() {
    static Load fn = [] {
        // The adapter has a DT_NEEDED dependency on the original engine.
        void* h = dlopen("libinference_engine.so", RTLD_NOW | RTLD_NOLOAD);
        if (!h) throw std::runtime_error("Photos CUDA: inference engine not loaded");
        auto f = reinterpret_cast<Load>(dlsym(h, IE_LOAD));
        dlclose(h);
        if (!f) throw std::runtime_error("Photos CUDA: incompatible LoadNetwork ABI");
        return f;
    }();
    return fn;
}

extern "C" __attribute__((visibility("default")))
void* cuda_load(void*, void*, const void*, const std::string&, const Config&) asm(CUDA_LOAD);

extern "C" void* cuda_load(void* result, void* core, const void* model,
                          const std::string& requested, const Config& config) {
    Load load = original();
    if (requested != "CPU" && requested != "GPU")
        return load(result, core, model, requested, config);
    // The original CPU/GPU configuration can contain Intel-specific options.
    // The CUDA plugin uses its own defaults; its XML properties remain intact.
    const char* strict_value = std::getenv("SPCUDA_STRICT");
    const bool strict = strict_value && std::string(strict_value) == "1";
    try {
        void* value = load(result, core, model, std::string("CUDA"), Config{});
        syslog(LOG_INFO, "SynologyPhotos CUDA: CUDA-capable network loaded");
        return value;
    } catch (const std::exception& e) {
        if (strict) throw;
        syslog(LOG_ERR, "SynologyPhotos CUDA: CUDA load failed: %.500s; using CPU", e.what());
    } catch (...) {
        if (strict) throw;
        syslog(LOG_ERR, "SynologyPhotos CUDA: CUDA load failed; using CPU");
    }
    return load(result, core, model, std::string("CPU"), requested == "CPU" ? config : Config{});
}
