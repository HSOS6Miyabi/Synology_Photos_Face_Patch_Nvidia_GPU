// SPDX-License-Identifier: GPL-3.0-only
#include "verify_inference.hpp"
#include <dlfcn.h>
#include <link.h>
#include <sys/stat.h>
#include <cstdint>
#include <cstdlib>
#include <cstring>

using namespace spcuda_verify;
using Config = std::map<std::string, std::string>;
using Load = IE::ExecutableNetwork (*)(IE::Core*, const IE::CNNNetwork&, const std::string&, const Config&);

static constexpr const char* dispatch =
    "_ZN15InferenceEngine4Core11CudaNetworkERKNS_10CNNNetworkERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt3mapIS9_S9_St4lessIS9_ESaISt4pairISA_S9_EEE";

class Library {
public:
    void* handle;
    const char* path;
    explicit Library(const char* filename) : handle(dlopen(filename, RTLD_NOW | RTLD_LOCAL)), path(filename) {
        if (!handle) throw std::runtime_error(dlerror());
    }
    ~Library() { dlclose(handle); }
    Library(const Library&) = delete;

    void* own_symbol(const char* name) const {
        void* symbol = dlsym(handle, name);
        Dl_info info{};
        struct stat supplied{}, loaded{};
        if (!symbol || !dladdr(symbol, &info) || stat(path, &supplied) || stat(info.dli_fname, &loaded) ||
            supplied.st_dev != loaded.st_dev || supplied.st_ino != loaded.st_ino)
            throw std::runtime_error(std::string("expected symbol in ") + path + ": " + name);
        return symbol;
    }
    void check_flag(const char* name, bool expected) const {
        if (reinterpret_cast<bool (*)()>(own_symbol(name))() != expected)
            throw std::runtime_error(std::string("platform predicate mismatch: ") + name);
    }
};

// Resolve the same x86-64 relocation that the Photos DSO will use for its
// LoadNetwork call. Looking up the name in its dependencies alone could pass
// even when the call site has no relocation to the adapter.
static Load bound_dispatch(const Library& model, const Library& shim) {
    link_map* map = nullptr;
    require(dlinfo(model.handle, RTLD_DI_LINKMAP, &map) == 0 && map, "cannot inspect the loaded model library");
    std::map<Elf64_Sxword, Elf64_Xword> tags;
    for (auto entry = map->l_ld; entry->d_tag != DT_NULL; ++entry)
        tags[entry->d_tag] = entry->d_un.d_val;

    auto address = [&](Elf64_Sxword tag) {
        auto value = tags.at(tag);
        // glibc adjusts dynamic pointer tags in writable dynamic segments.
        Dl_info info{};
        if (dladdr(reinterpret_cast<void*>(value), &info) &&
            reinterpret_cast<uintptr_t>(info.dli_fbase) == map->l_addr)
            return value;
        return value + map->l_addr;
    };
    const char* names = reinterpret_cast<const char*>(address(DT_STRTAB));
    auto symbols = reinterpret_cast<const Elf64_Sym*>(address(DT_SYMTAB));
    require(tags.at(DT_SYMENT) == sizeof(Elf64_Sym), "unexpected symbol entry size");
    void* expected = shim.own_symbol(dispatch);
    void* bound = nullptr;
    auto inspect = [&](Elf64_Sxword table, Elf64_Sxword size_tag) {
        if (!tags.count(table)) return;
        const auto bytes = tags.at(size_tag);
        require(bytes % sizeof(Elf64_Rela) == 0, "invalid ELF64 relocation table");
        auto rows = reinterpret_cast<const Elf64_Rela*>(address(table));
        for (size_t i = 0; i < bytes / sizeof(Elf64_Rela); ++i) {
            const auto& row = rows[i];
            const auto& symbol = symbols[ELF64_R_SYM(row.r_info)];
            if (std::strcmp(names + symbol.st_name, dispatch)) continue;
            const auto type = ELF64_R_TYPE(row.r_info);
            require((type == R_X86_64_JUMP_SLOT || type == R_X86_64_GLOB_DAT || type == R_X86_64_64)
                    && row.r_addend == 0, "unsupported model dispatch relocation");
            std::memcpy(&bound, reinterpret_cast<const void*>(map->l_addr + row.r_offset), sizeof(bound));
            require(bound == expected, "Photos model resolved the dispatch call to a different library");
        }
    };
    if (tags.count(DT_JMPREL))
        require(tags.at(DT_PLTREL) == DT_RELA, "unsupported PLT relocation format");
    inspect(DT_JMPREL, DT_PLTRELSZ);
    inspect(DT_RELA, DT_RELASZ);
    require(bound, "no bound dispatch relocation in Photos model");
    return reinterpret_cast<Load>(bound);
}

int main(int argc, char** argv) {
    try {
        require(argc == 5 || argc == 6, "usage: spcuda-verify PLUGINS_XML MODEL_XML MODEL_DSO SHIM [PLATFORM_DSO]");
        require(setenv("SPCUDA_STRICT", "1", 1) == 0, "cannot enable strict inference");
        Library model_library(argv[3]);
        Library shim(argv[4]);
        if (argc == 6) {
            Library platform(argv[5]);
            platform.check_flag("_ZN9synophoto6plugin8platform20IsSupportedIENetworkEv", true);
            platform.check_flag("_ZN9synophoto6plugin8platform23IsSupportedIENetworkGpuEv", false);
            platform.check_flag("_ZN9synophoto6plugin8platform18IsSupportedConceptEv", true);
        } else {
            model_library.check_flag("_ZN9synophoto6plugin7network9IeNetwork11IsSupportedEv", true);
        }
        Load load = bound_dispatch(model_library, shim);
        IE::Core core(argv[1]);
        auto model = core.ReadNetwork(argv[2]);
        for (auto& item : model.getInputsInfo()) item.second->setPrecision(IE::Precision::FP32);
        for (auto& item : model.getOutputsInfo()) item.second->setPrecision(IE::Precision::FP32);
        auto original = core.LoadNetwork(model, "CPU", {{"ENFORCE_BF16", "NO"}});
        auto reference = infer(original);
        auto candidate = load(&core, model, "CPU", {});
        parity(candidate, reference);
        const char* test_mode = std::getenv("SPCUDA_TEST_CPU");
        const char* expected = test_mode && !std::strcmp(test_mode, "1") ? "CPU_TEST" : "CUDA";
        require(candidate.GetMetric("SPCUDA_EXECUTION_DEVICE").as<std::string>() == expected,
                "patched Photos dispatch did not execute inference on the selected worker");
        std::cout << "Verified Photos dispatch and " << expected << " inference: " << argv[2] << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Photos runtime check failed: " << error.what() << '\n';
        return 1;
    }
}
