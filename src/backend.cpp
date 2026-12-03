// SPDX-License-Identifier: GPL-3.0-only
#include <cstdint>
#include <inference_engine.hpp>
#include <cpp_interfaces/interface/ie_iplugin_internal.hpp>
#include <cpp_interfaces/impl/ie_executable_network_thread_safe_default.hpp>
#include <sys/socket.h>
#include <sys/un.h>
#include <syslog.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace IE = InferenceEngine;
using Strings = std::vector<std::string>;
using Bytes = std::vector<char>;
constexpr size_t MaxFrame = 256u * 1024u * 1024u;

static bool setting(const char* key) {
    const char* value = std::getenv(key);
    return value && std::string(value) == "1";
}

struct ModelFiles {
    std::string dir, xml, bin;
    explicit ModelFiles(const IE::CNNNetwork& model) {
        char pattern[] = "/tmp/spcuda-model-XXXXXX";
        auto p = mkdtemp(pattern);
        if (!p) throw std::runtime_error("cannot create private model directory");
        dir = p; xml = dir + "/model.xml"; bin = dir + "/model.bin";
        try { model.serialize(xml, bin); }
        catch (...) { cleanup(); throw; }
    }
    void cleanup() noexcept {
        unlink(xml.c_str()); unlink(bin.c_str()); rmdir(dir.c_str());
    }
    ~ModelFiles() { cleanup(); }
    ModelFiles(const ModelFiles&) = delete;
};

static Bytes file_bytes(const std::string& path) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("cannot open serialized model");
    auto n = stream.tellg();
    if (n < 0 || static_cast<uint64_t>(n) > MaxFrame) throw std::runtime_error("model too large");
    Bytes result(static_cast<size_t>(n));
    stream.seekg(0);
    if (!stream.read(result.data(), result.size())) throw std::runtime_error("cannot read model");
    return result;
}

class Socket {
    int fd_ = -1;
    void transfer(void* p, size_t n, bool write) {
        auto data = static_cast<char*>(p);
        while (n) {
            auto r = write ? ::send(fd_, data, n, MSG_NOSIGNAL) : ::recv(fd_, data, n, 0);
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) throw std::runtime_error("CUDA worker disconnected or timed out");
            data += r; n -= static_cast<size_t>(r);
        }
    }
public:
    Socket() {
        const char* path = std::getenv("SPCUDA_SOCKET");
        if (!path) path = "/var/run/synophoto-cuda/worker.sock";
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (std::strlen(path) >= sizeof(address.sun_path)) throw std::runtime_error("socket path too long");
        std::strcpy(address.sun_path, path);
        fd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd_ < 0) throw std::runtime_error("cannot create CUDA worker socket");
        timeval timeout{180, 0};
        if (setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
            setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) ||
            connect(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address))) {
            close(fd_); fd_ = -1;
            throw std::runtime_error("cannot connect to CUDA worker");
        }
    }
    ~Socket() { if (fd_ >= 0) close(fd_); }
    Socket(const Socket&) = delete;
    void send_frame(const void* p, size_t n) {
        if (n > MaxFrame) throw std::runtime_error("frame too large");
        uint32_t size = static_cast<uint32_t>(n);
        transfer(&size, sizeof(size), true);
        transfer(const_cast<void*>(p), n, true);
    }
    void send_frame(const std::string& s) { send_frame(s.data(), s.size()); }
    void send_frame(const Bytes& b) { send_frame(b.data(), b.size()); }
    Bytes recv_frame() {
        uint32_t size;
        transfer(&size, sizeof(size), false);
        if (size > MaxFrame) throw std::runtime_error("frame too large");
        Bytes b(size);
        transfer(b.data(), b.size(), false);
        return b;
    }
    void status() {
        auto b = recv_frame();
        if (!b.empty()) throw std::runtime_error(std::string(b.begin(), b.end()));
    }
    void names(const Strings& names) {
        uint32_t n = names.size();
        send_frame(&n, sizeof(n));
        for (const auto& name : names) send_frame(name);
    }
};

template<class Map>
static Strings names(const Map& map) {
    Strings result;
    for (auto& item : map) result.push_back(item.first);
    return result;
}

static void check_tensor(const IE::TensorDesc& desc) {
    if (desc.getPrecision() != IE::Precision::FP32) throw std::runtime_error("CUDA adapter requires FP32 Photos buffers");
    auto layout = desc.getLayout();
    if (layout != IE::Layout::NCHW && layout != IE::Layout::NC && layout != IE::Layout::C &&
        layout != IE::Layout::CHW && layout != IE::Layout::SCALAR && layout != IE::Layout::BLOCKED)
        throw std::runtime_error("unsupported Photos tensor layout");
}

static IE::Blob::Ptr allocate(const IE::TensorDesc& desc) {
    check_tensor(desc);
    auto blob = IE::make_shared_blob<float>(desc);
    blob->allocate();
    if (!blob->size()) throw std::runtime_error("empty tensor");
    return blob;
}

class Executable;
class Request final : public IE::IInferRequestInternal {
    std::shared_ptr<Executable> executable_;
public:
    Request(const IE::InputsDataMap& in, const IE::OutputsDataMap& out, std::shared_ptr<Executable> exe);
    void InferImpl() override;
    std::map<std::string, IE::InferenceEngineProfileInfo> GetPerformanceCounts() const override { return {}; }
};

class Executable final : public IE::ExecutableNetworkThreadSafeDefault {
    ModelFiles files_;
    Strings inputs_, outputs_;
    std::mutex mutex_;
    std::unique_ptr<Socket> socket_;
    std::unique_ptr<IE::Core> cpu_core_;
    std::unique_ptr<IE::ExecutableNetwork> cpu_;
    IE::InputsDataMap input_info_;
    IE::OutputsDataMap output_info_;
    std::string name_;

    void connect_worker() {
        auto socket = std::make_unique<Socket>();
        socket->send_frame(std::string("SPCUDA1"));
        socket->send_frame(file_bytes(files_.xml));
        socket->send_frame(file_bytes(files_.bin));
        socket->names(inputs_); socket->names(outputs_);
        socket->status();
        auto provider = socket->recv_frame();
        auto mode = std::string(provider.begin(), provider.end());
        if (mode != "CUDA" && !(setting("SPCUDA_TEST_CPU") && mode == "CPU"))
            throw std::runtime_error("worker is not using CUDA");
        socket_ = std::move(socket);
    }

    void cpu_fallback(const IE::BlobMap& inputs, const IE::BlobMap& outputs) {
        if (!cpu_) {
            cpu_core_ = std::make_unique<IE::Core>();
            auto model = cpu_core_->ReadNetwork(files_.xml, files_.bin);
            for (auto& item : model.getInputsInfo()) {
                const auto& desc = input_info_.at(item.first)->getTensorDesc();
                item.second->setPrecision(desc.getPrecision());
                item.second->setLayout(desc.getLayout());
            }
            for (auto& item : model.getOutputsInfo()) {
                const auto& desc = output_info_.at(item.first)->getTensorDesc();
                item.second->setPrecision(desc.getPrecision());
                item.second->setLayout(desc.getLayout());
            }
            cpu_ = std::make_unique<IE::ExecutableNetwork>(cpu_core_->LoadNetwork(model, "CPU", {{"ENFORCE_BF16", "NO"}}));
        }
        auto request = cpu_->CreateInferRequest();
        for (auto& item : inputs) request.SetBlob(item.first, item.second);
        for (auto& item : outputs) request.SetBlob(item.first, item.second);
        request.Infer();
    }

public:
    explicit Executable(const IE::CNNNetwork& model)
        : files_(model), inputs_(names(model.getInputsInfo())), outputs_(names(model.getOutputsInfo())),
          input_info_(model.getInputsInfo()), output_info_(model.getOutputsInfo()), name_(model.getName()) {
        for (const auto& item : input_info_) check_tensor(item.second->getTensorDesc());
        for (const auto& item : output_info_) check_tensor(item.second->getTensorDesc());
        connect_worker();
    }

    IE::IInferRequestInternal::Ptr CreateInferRequestImpl(IE::InputsDataMap in, IE::OutputsDataMap out) override {
        return std::make_shared<Request>(in, out, std::static_pointer_cast<Executable>(shared_from_this()));
    }
    IE::Parameter GetMetric(const std::string& key) const override {
        if (key == "SUPPORTED_METRICS") return Strings{"SUPPORTED_METRICS", "SUPPORTED_CONFIG_KEYS", "NETWORK_NAME", "OPTIMAL_NUMBER_OF_INFER_REQUESTS"};
        if (key == "SUPPORTED_CONFIG_KEYS") return Strings{};
        if (key == "NETWORK_NAME") return name_;
        if (key == "OPTIMAL_NUMBER_OF_INFER_REQUESTS") return 1u;
        throw std::runtime_error("unsupported metric: " + key);
    }
    void infer(const IE::BlobMap& inputs, const IE::BlobMap& outputs) {
        std::lock_guard<std::mutex> lock(mutex_);
        try {
            if (!socket_) connect_worker();
            socket_->send_frame(std::string("I"));
            for (const auto& name : inputs_) {
                auto blob = IE::as<IE::MemoryBlob>(inputs.at(name));
                if (!blob) throw std::runtime_error("non-host input");
                auto memory = blob->rmap();
                socket_->send_frame(memory.as<const void*>(), blob->byteSize());
            }
            socket_->status();
            std::vector<Bytes> results;
            for (const auto& name : outputs_) {
                auto bytes = socket_->recv_frame();
                if (bytes.size() != outputs.at(name)->byteSize()) throw std::runtime_error("output tensor size mismatch");
                results.push_back(std::move(bytes));
            }
            for (size_t i=0; i<outputs_.size(); ++i) {
                auto blob = IE::as<IE::MemoryBlob>(outputs.at(outputs_[i]));
                if (!blob) throw std::runtime_error("non-host output");
                auto memory = blob->wmap();
                std::memcpy(memory.as<void*>(), results[i].data(), results[i].size());
            }
        } catch (const std::exception& e) {
            socket_.reset();
            if (setting("SPCUDA_STRICT")) throw;
            syslog(LOG_WARNING, "SynologyPhotos CUDA: inference failed: %.400s; using CPU", e.what());
            cpu_fallback(inputs, outputs);
        }
    }
};

Request::Request(const IE::InputsDataMap& in, const IE::OutputsDataMap& out, std::shared_ptr<Executable> exe)
    : IE::IInferRequestInternal(in, out), executable_(std::move(exe)) {
    for (auto& item : in) _inputs[item.first] = allocate(item.second->getTensorDesc());
    for (auto& item : out) _outputs[item.first] = allocate(item.second->getTensorDesc());
}

void Request::InferImpl() {
    if (!_preProcData.empty()) {
        _deviceInputs = _inputs;
        execDataPreprocessing(_deviceInputs);
        executable_->infer(_deviceInputs, _outputs);
    } else {
        executable_->infer(_inputs, _outputs);
    }
}

class Plugin final : public IE::IInferencePlugin {
public:
    Plugin() { _pluginName = "CUDA"; }
    void SetConfig(const std::map<std::string, std::string>&) override {}
    IE::IExecutableNetworkInternal::Ptr LoadExeNetworkImpl(const IE::CNNNetwork& network,
        const std::map<std::string, std::string>&) override {
        return std::make_shared<Executable>(network);
    }
    IE::Parameter GetMetric(const std::string& key, const std::map<std::string, IE::Parameter>&) const override {
        if (key == "SUPPORTED_METRICS") return Strings{"SUPPORTED_METRICS","SUPPORTED_CONFIG_KEYS","AVAILABLE_DEVICES","FULL_DEVICE_NAME","IMPORT_EXPORT_SUPPORT","OPTIMIZATION_CAPABILITIES"};
        if (key == "SUPPORTED_CONFIG_KEYS") return Strings{};
        if (key == "AVAILABLE_DEVICES") return Strings{"0"};
        if (key == "FULL_DEVICE_NAME") return std::string("NVIDIA CUDA inference worker");
        if (key == "IMPORT_EXPORT_SUPPORT") return false;
        if (key == "OPTIMIZATION_CAPABILITIES") return Strings{"FP32"};
        throw std::runtime_error("unsupported metric: " + key);
    }
};

static const IE::Version version = {{2, 1}, "spcuda-1", "Synology Photos CUDA worker"};
IE_DEFINE_PLUGIN_CREATE_FUNCTION(Plugin, version)
