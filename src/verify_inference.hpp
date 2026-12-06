// SPDX-License-Identifier: GPL-3.0-only
#pragma once
#include <inference_engine.hpp>
#include <cmath>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

namespace spcuda_verify {
namespace IE = InferenceEngine;

static void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

static float sample(size_t i) {
    return static_cast<float>(i % 19) / 19 - 0.5f;
}

static std::map<std::string, std::vector<float>> infer(IE::ExecutableNetwork& net, bool swap_rgb = false) {
    auto request = net.CreateInferRequest();
    for (const auto& item : net.GetInputsInfo()) {
        auto blob = request.GetBlob(item.first);
        auto memory = blob->buffer();
        require(blob->getTensorDesc().getPrecision() == IE::Precision::FP32, "expected FP32 input");
        auto data = memory.as<float*>();
        require(data && blob->size(), "empty input buffer");
        const auto dims = blob->getTensorDesc().getDims();
        if (swap_rgb) {
            require(dims.size() == 4 && dims[1] == 3, "expected NCHW RGB tensor");
            const size_t plane = dims[2] * dims[3];
            for (size_t n=0; n<dims[0]; ++n)
                for (size_t c=0; c<3; ++c)
                    for (size_t i=0; i<plane; ++i)
                        data[(n*3+c)*plane+i] = sample((n*3+2-c)*plane+i);
        } else {
            for (size_t i=0; i<blob->size(); ++i) data[i] = sample(i);
        }
    }
    request.Infer();
    std::map<std::string, std::vector<float>> outputs;
    for (const auto& item : net.GetOutputsInfo()) {
        auto blob = request.GetBlob(item.first);
        auto memory = blob->cbuffer();
        require(blob->getTensorDesc().getPrecision() == IE::Precision::FP32, "expected FP32 output");
        auto data = memory.as<const float*>();
        require(data && blob->size(), "empty output buffer");
        outputs[item.first] = std::vector<float>(data, data + blob->size());
    }
    return outputs;
}

static void parity(IE::ExecutableNetwork& net, const std::map<std::string, std::vector<float>>& expected) {
    auto actual = infer(net);
    require(!expected.empty() && actual.size() == expected.size(), "output count mismatch");
    for (const auto& item : expected) {
        const auto& values = actual.at(item.first);
        require(values.size() == item.second.size(), "output size mismatch");
        for (size_t i=0; i<values.size(); ++i) {
            if (!std::isfinite(item.second[i]) || !std::isfinite(values[i]) ||
                std::abs(values[i]-item.second[i]) > 0.003f + 0.015f*std::abs(item.second[i])) {
                std::cerr << "output " << item.first << " index " << i << " actual " << values[i]
                          << " expected " << item.second[i] << '\n';
                throw std::runtime_error("real ABI output mismatch");
            }
        }
    }
}
} // namespace spcuda_verify
