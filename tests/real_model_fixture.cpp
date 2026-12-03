// SPDX-License-Identifier: GPL-3.0-only
#include <inference_engine.hpp>

extern "C"
InferenceEngine::ExecutableNetwork spcuda_test_load(
    InferenceEngine::Core* core, const InferenceEngine::CNNNetwork& model,
    const std::string& device, const std::map<std::string, std::string>& config) {
    return core->LoadNetwork(model, device, config);
}
