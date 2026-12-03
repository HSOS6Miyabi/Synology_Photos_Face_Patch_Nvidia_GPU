#include <string>
#include <map>
#include <cstring>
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
}
extern "C" int model(const char* device, char* output, size_t capacity) {
    InferenceEngine::Core core;
    InferenceEngine::CNNNetwork network;
    auto result = core.LoadNetwork(network, device, {{"test","preserve"}});
    if (capacity <= result.device.size()) return -1;
    std::strcpy(output, result.device.c_str());
    return 0;
}
