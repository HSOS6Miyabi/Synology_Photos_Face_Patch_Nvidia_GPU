// SPDX-License-Identifier: GPL-3.0-only
#include <inference_engine.hpp>
#include <cstdlib>

extern "C"
InferenceEngine::ExecutableNetwork spcuda_test_load(
    InferenceEngine::Core* core, const InferenceEngine::CNNNetwork& model,
    const std::string& device, const std::map<std::string, std::string>& config) {
    return core->LoadNetwork(model, device, config);
}

namespace synophoto { namespace plugin { namespace network {
struct IeNetwork {
    static bool IsSupported();
};
bool IeNetwork::IsSupported() {
    return std::getenv("SPCUDA_TEST_LEGACY_PLATFORM") != nullptr;
}
}}}
