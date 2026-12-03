// SPDX-License-Identifier: GPL-3.0-only
#include <inference_engine.hpp>
#include <dlfcn.h>
#include <cstdlib>
#include <chrono>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <thread>
#include <vector>

namespace IE = InferenceEngine;
using Config = std::map<std::string, std::string>;
using Load = IE::ExecutableNetwork (*)(IE::Core*, const IE::CNNNetwork&, const std::string&, const Config&);
constexpr const char* symbol = "_ZN15InferenceEngine4Core11CudaNetworkERKNS_10CNNNetworkERKNSt7__cxx1112basic_stringIcSt11char_traitsIcESaIcEEERKSt3mapIS9_S9_St4lessIS9_ESaISt4pairISA_S9_EEE";

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static std::map<std::string, std::vector<float>> infer(IE::ExecutableNetwork& net) {
    auto request = net.CreateInferRequest();
    for (const auto& item : net.GetInputsInfo()) {
        auto blob = request.GetBlob(item.first);
        auto memory = blob->buffer();
        auto data = memory.as<float*>();
        for (size_t i = 0; i < blob->size(); ++i) data[i] = static_cast<float>(i % 19) / 19 - 0.5f;
    }
    request.Infer();
    std::map<std::string, std::vector<float>> outputs;
    for (const auto& item : net.GetOutputsInfo()) {
        auto blob = request.GetBlob(item.first);
        auto memory = blob->cbuffer();
        auto data = memory.as<const float*>();
        outputs[item.first] = std::vector<float>(data, data + blob->size());
    }
    return outputs;
}

static void parity(IE::ExecutableNetwork& net, const std::map<std::string, std::vector<float>>& expected) {
    auto actual = infer(net);
    require(actual.size() == expected.size(), "output count mismatch");
    for (const auto& item : expected) {
        const auto& values = actual.at(item.first);
        require(values.size() == item.second.size(), "output size mismatch");
        for (size_t i=0; i<values.size(); ++i)
            require(std::isfinite(values[i]) && std::abs(values[i]-item.second[i]) <= 0.003f + 0.015f*std::abs(item.second[i]),
                    "real ABI output mismatch");
    }
}

int main(int argc, char** argv) {
    try {
        require(argc == 5, "usage: real_bridge XML PLUGINS SHIM SOCKET");
        IE::Core core(argv[2]);
        auto model = core.ReadNetwork(argv[1]);
        for (auto& item : model.getInputsInfo()) item.second->setPrecision(IE::Precision::FP32);
        for (auto& item : model.getOutputsInfo()) item.second->setPrecision(IE::Precision::FP32);
        auto reference = core.LoadNetwork(model, "CPU", {{"ENFORCE_BF16", "NO"}});
        auto expected = infer(reference);
        void* shim = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
        if (!shim) throw std::runtime_error(dlerror());
        auto load = reinterpret_cast<Load>(dlsym(shim, symbol));
        require(load != nullptr, "adapter symbol unavailable");
        setenv("SPCUDA_STRICT", "1", 1);
        setenv("SPCUDA_SOCKET", argv[4], 1);
        {
            auto network = load(&core, model, "CPU", {});
            parity(network, expected);
            require(network.GetMetric("SPCUDA_EXECUTION_DEVICE").as<std::string>() == "CPU_TEST",
                    "real ABI did not route to worker");
        }
        const std::string offline = std::string(argv[4]) + ".missing";
        setenv("SPCUDA_SOCKET", offline.c_str(), 1);
        bool failed = false;
        try {
            auto network = load(&core, model, "CPU", {});
        } catch (const std::exception&) { failed = true; }
        require(failed, "strict mode silently selected CPU");
        unsetenv("SPCUDA_STRICT");
        {
            auto network = load(&core, model, "CPU", {});
            parity(network, expected);
            require(network.GetMetric("SPCUDA_EXECUTION_DEVICE").as<std::string>() == "CPU",
                    "offline startup did not use original CPU");
            setenv("SPCUDA_SOCKET", argv[4], 1);
            std::this_thread::sleep_for(std::chrono::seconds(11));
            parity(network, expected);
            require(network.GetMetric("SPCUDA_EXECUTION_DEVICE").as<std::string>() == "CPU_TEST",
                    "existing network did not recover worker acceleration");
        }
        dlclose(shim);
        std::cout << "PASS real Inference Engine bridge ABI, strict failure and offline-start recovery\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
