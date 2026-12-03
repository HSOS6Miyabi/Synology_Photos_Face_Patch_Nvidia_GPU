#include <string>
#include <map>
#include <stdexcept>
namespace InferenceEngine {
struct CNNNetwork {};
struct ExecutableNetwork {
    std::string device;
    ~ExecutableNetwork() {}
};
struct Core {
    ExecutableNetwork LoadNetwork(const CNNNetwork&, const std::string&,
        const std::map<std::string,std::string>&);
};
ExecutableNetwork Core::LoadNetwork(const CNNNetwork&, const std::string& device,
        const std::map<std::string,std::string>& cfg) {
    if (device == "CUDA" && (cfg.size() || std::getenv("MOCK_CUDA_FAIL")))
        throw std::runtime_error("CUDA failed");
    return {device + (device == "CPU" && cfg.count("test") ? ":config" : "")};
}
}
