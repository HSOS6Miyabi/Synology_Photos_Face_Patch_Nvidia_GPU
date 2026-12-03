// SPDX-License-Identifier: GPL-3.0-only
#include <cstdint>
#include <limits>
#include <algorithm>
#include <chrono>
#include <atomic>
#include <fcntl.h>
#include <poll.h>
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
constexpr size_t MaxXml = 8u * 1024u * 1024u;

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

static Bytes file_bytes(const std::string& path, size_t limit = MaxFrame) {
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    if (!stream) throw std::runtime_error("cannot open serialized model");
    auto n = stream.tellg();
    if (n < 0 || static_cast<uint64_t>(n) > limit) throw std::runtime_error("model too large");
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
        if (!path) path = "/var/lib/synophoto-cuda/run/worker.sock";
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (std::strlen(path) >= sizeof(address.sun_path)) throw std::runtime_error("socket path too long");
        std::strcpy(address.sun_path, path);
        fd_ = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC | SOCK_NONBLOCK, 0);
        if (fd_ < 0) throw std::runtime_error("cannot create CUDA worker socket");
        try {
            if (connect(fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address))) {
                if (errno != EINPROGRESS)
                    throw std::runtime_error("CUDA worker socket is unavailable");
                pollfd pending{fd_, POLLOUT, 0};
                if (poll(&pending, 1, 2000) <= 0)
                    throw std::runtime_error("CUDA worker connection timed out");
                int error = 0;
                socklen_t size = sizeof(error);
                if (getsockopt(fd_, SOL_SOCKET, SO_ERROR, &error, &size) || error)
                    throw std::runtime_error("CUDA worker connection failed");
            }
            ucred peer{};
            socklen_t peer_size = sizeof(peer);
            if (getsockopt(fd_, SOL_SOCKET, SO_PEERCRED, &peer, &peer_size) ||
                (peer.uid != 0 && !(setting("SPCUDA_TEST_CPU") && peer.uid == geteuid())))
                throw std::runtime_error("CUDA worker peer is not trusted");
            int flags = fcntl(fd_, F_GETFL);
            if (flags < 0 || fcntl(fd_, F_SETFL, flags & ~O_NONBLOCK))
                throw std::runtime_error("cannot configure CUDA worker socket");
            timeval timeout{180, 0};
            if (setsockopt(fd_, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) ||
                setsockopt(fd_, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)))
                throw std::runtime_error("cannot configure CUDA worker timeouts");
        } catch (...) {
            close(fd_); fd_ = -1;
            throw;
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
    Bytes recv_frame(size_t limit = MaxFrame) {
        uint32_t size;
        transfer(&size, sizeof(size), false);
        if (size > limit) throw std::runtime_error("frame too large");
        Bytes b(size);
        transfer(b.data(), b.size(), false);
        return b;
    }
    void status() {
        auto b = recv_frame(4096);
        if (!b.empty()) throw std::runtime_error(std::string(b.begin(), b.end()));
    }
    template<class Map>
    void descriptors(const Map& tensors) {
        if (tensors.empty() || tensors.size() > 64)
            throw std::runtime_error("invalid tensor count");
        uint32_t n = tensors.size();
        send_frame(&n, sizeof(n));
        for (const auto& item : tensors) {
            if (item.first.empty() || item.first.size() > 4096)
                throw std::runtime_error("invalid tensor name");
            send_frame(item.first);
            const auto& dims = item.second->getTensorDesc().getDims();
            std::vector<uint64_t> shape(dims.begin(), dims.end());
            send_frame(shape.data(), shape.size() * sizeof(uint64_t));
        }
    }
};

template<class Map>
static Strings names(const Map& map) {
    Strings result;
    for (auto& item : map) result.push_back(item.first);
    return result;
}

static size_t check_tensor(const IE::TensorDesc& desc) {
    if (desc.getPrecision() != IE::Precision::FP32)
        throw std::runtime_error("CUDA adapter requires FP32 Photos buffers");
    auto layout = desc.getLayout();
    if (layout != IE::Layout::NCHW && layout != IE::Layout::NC && layout != IE::Layout::C &&
        layout != IE::Layout::CHW && layout != IE::Layout::SCALAR && layout != IE::Layout::BLOCKED)
        throw std::runtime_error("unsupported Photos tensor layout");
    const auto& dims = desc.getDims();
    const auto& block = desc.getBlockingDesc();
    if (dims.size() > 8)
        throw std::runtime_error("tensor rank exceeds protocol limit");
    // The worker consumes dense, row-major FP32 tensors. A blocked layout
    // is accepted only when it describes exactly that memory representation.
    if (layout != IE::Layout::SCALAR) {
        if (block.getBlockDims() != dims || block.getOrder().size() != dims.size() ||
            block.getStrides().size() != dims.size() || block.getOffsetPadding() != 0 ||
            std::any_of(block.getOffsetPaddingToData().begin(), block.getOffsetPaddingToData().end(),
                        [](size_t x) { return x != 0; }))
            throw std::runtime_error("non-contiguous Photos tensor");
        size_t stride = 1;
        for (size_t i = dims.size(); i > 0; --i) {
            size_t k = i - 1;
            if (!dims[k] || block.getOrder()[k] != k ||
                (dims[k] > 1 && block.getStrides()[k] != stride) ||
                dims[k] > MaxFrame / sizeof(float) / stride)
                throw std::runtime_error("invalid Photos tensor dimensions or strides");
            stride *= dims[k];
        }
        return stride * sizeof(float);
    }
    if (!dims.empty() && (dims.size() != 1 || dims.front() != 1))
        throw std::runtime_error("invalid scalar tensor");
    return sizeof(float);
}

static IE::MemoryBlob::Ptr checked_blob(const IE::Blob::Ptr& blob, const IE::TensorDesc& expected) {
    auto mem = IE::as<IE::MemoryBlob>(blob);
    if (!mem || mem->getTensorDesc().getDims() != expected.getDims() ||
        check_tensor(mem->getTensorDesc()) != check_tensor(expected) ||
        mem->byteSize() != check_tensor(expected))
        throw std::runtime_error("Photos tensor buffer does not match the model");
    return mem;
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
    IE::Blob::Ptr GetBlob(const std::string& name) override;
    void SetBlob(const std::string& name, const IE::Blob::Ptr& blob) override;
    void SetBlob(const std::string& name, const IE::Blob::Ptr& blob, const IE::PreProcessInfo& info) override;
    void InferImpl() override;
    std::map<std::string, IE::InferenceEngineProfileInfo> GetPerformanceCounts() const override { return {}; }
};

class Executable final : public IE::ExecutableNetworkThreadSafeDefault {
    ModelFiles files_;
    Strings inputs_, outputs_;
    std::mutex mutex_;
    Bytes key_;
    std::chrono::steady_clock::time_point retry_after_{};
    // 0: no inference yet, 1: CUDA worker, 2: original CPU, 3: test worker.
    std::atomic<unsigned> execution_{0};
    unsigned worker_mode_ = 1;
    std::unique_ptr<IE::Core> cpu_core_;
    std::unique_ptr<IE::ExecutableNetwork> cpu_;
    IE::InputsDataMap input_info_;
    IE::OutputsDataMap output_info_;
    std::string name_;

    std::unique_ptr<Socket> connect_worker() {
        auto socket = std::make_unique<Socket>();
        socket->send_frame(std::string("SPCUDA2"));
        socket->send_frame(key_);
        auto decision = socket->recv_frame(1);
        if (decision == Bytes{'M'}) {
            socket->send_frame(file_bytes(files_.xml, MaxXml));
            socket->send_frame(file_bytes(files_.bin));
        } else if (decision != Bytes{'H'}) {
            throw std::runtime_error("incompatible CUDA worker protocol");
        }
        socket->status();
        auto key = socket->recv_frame(32);
        if (key.size() != 32 || (!key_.empty() && key != key_))
            throw std::runtime_error("worker returned an invalid model key");
        auto provider = socket->recv_frame(8);
        auto mode = std::string(provider.begin(), provider.end());
        if (mode != "CUDA" && !(setting("SPCUDA_TEST_CPU") && mode == "CPU"))
            throw std::runtime_error("worker is not using CUDA");
        socket->descriptors(input_info_);
        socket->descriptors(output_info_);
        socket->status();
        key_ = std::move(key);
        worker_mode_ = mode == "CUDA" ? 1u : 3u;
        return socket;
    }

    void cpu_fallback(const IE::BlobMap& inputs, const IE::BlobMap& outputs) {
        if (!cpu_) {
            cpu_core_ = std::make_unique<IE::Core>();
            auto model = cpu_core_->ReadNetwork(files_.xml, files_.bin);
            for (auto& item : model.getInputsInfo()) {
                const auto& desc = input_info_.at(item.first)->getTensorDesc();
                item.second->setPrecision(desc.getPrecision());
                item.second->setLayout(desc.getLayout());
                // Request::InferImpl has already performed the input preprocessing.
                item.second->getPreProcess() = IE::PreProcessInfo{};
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
        if (execution_.exchange(2) != 2)
            syslog(LOG_INFO, "SynologyPhotos CUDA: inference executing on original CPU backend");
    }

public:
    explicit Executable(const IE::CNNNetwork& model)
        : files_(model), inputs_(names(model.getInputsInfo())), outputs_(names(model.getOutputsInfo())),
          input_info_(IE::copyInfo(model.getInputsInfo())), output_info_(IE::copyInfo(model.getOutputsInfo())), name_(model.getName()) {
        for (const auto& item : input_info_) {
            check_tensor(item.second->getTensorDesc());
            if (item.second->getPreProcess().getMeanVariant() != IE::MeanVariant::NONE)
                throw std::runtime_error("model requires input mean preprocessing");
        }
        for (const auto& item : output_info_) check_tensor(item.second->getTensorDesc());
        // An offline worker during DSM startup must not permanently select CPU.
        try {
            auto socket = connect_worker();
            socket->send_frame(std::string("L"));
        } catch (const std::exception& e) {
            if (setting("SPCUDA_STRICT")) throw;
            syslog(LOG_WARNING, "SynologyPhotos CUDA: worker unavailable at model load: %.400s", e.what());
        }
    }

    IE::IInferRequestInternal::Ptr CreateInferRequestImpl(IE::InputsDataMap in, IE::OutputsDataMap out) override {
        return std::make_shared<Request>(in, out, std::static_pointer_cast<Executable>(shared_from_this()));
    }
    IE::Parameter GetMetric(const std::string& key) const override {
        if (key == "SUPPORTED_METRICS") return Strings{"SUPPORTED_METRICS", "SUPPORTED_CONFIG_KEYS", "NETWORK_NAME", "OPTIMAL_NUMBER_OF_INFER_REQUESTS", "SPCUDA_EXECUTION_DEVICE"};
        if (key == "SUPPORTED_CONFIG_KEYS") return Strings{};
        if (key == "NETWORK_NAME") return name_;
        if (key == "OPTIMAL_NUMBER_OF_INFER_REQUESTS") return 1u;
        if (key == "SPCUDA_EXECUTION_DEVICE") {
            switch (execution_.load()) {
            case 1: return std::string("CUDA");
            case 2: return std::string("CPU");
            case 3: return std::string("CPU_TEST");
            default: return std::string("NOT_RUN");
            }
        }
        throw std::runtime_error("unsupported metric: " + key);
    }
    void infer(const IE::BlobMap& inputs, const IE::BlobMap& outputs) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!setting("SPCUDA_STRICT") && std::chrono::steady_clock::now() < retry_after_) {
            cpu_fallback(inputs, outputs);
            return;
        }
        try {
            auto socket = connect_worker();
            socket->send_frame(std::string("I"));
            for (const auto& name : inputs_) {
                auto blob = checked_blob(inputs.at(name), input_info_.at(name)->getTensorDesc());
                auto memory = blob->rmap();
                auto ptr = memory.as<const void*>();
                if (!ptr) throw std::runtime_error("cannot map input");
                socket->send_frame(ptr, blob->byteSize());
            }
            socket->status();
            std::vector<Bytes> results;
            for (const auto& name : outputs_) {
                auto blob = checked_blob(outputs.at(name), output_info_.at(name)->getTensorDesc());
                auto bytes = socket->recv_frame(blob->byteSize());
                if (bytes.size() != blob->byteSize()) throw std::runtime_error("output tensor size mismatch");
                results.push_back(std::move(bytes));
            }
            for (size_t i=0; i<outputs_.size(); ++i) {
                auto blob = checked_blob(outputs.at(outputs_[i]), output_info_.at(outputs_[i])->getTensorDesc());
                auto memory = blob->wmap();
                auto ptr = memory.as<void*>();
                if (!ptr) throw std::runtime_error("cannot map output");
                std::memcpy(ptr, results[i].data(), results[i].size());
            }
            retry_after_ = {};
            if (execution_.exchange(worker_mode_) != worker_mode_)
                syslog(LOG_INFO, "SynologyPhotos CUDA: inference executing on %s",
                       worker_mode_ == 1 ? "NVIDIA CUDA" : "CPU test worker");
        } catch (const std::exception& e) {
            if (setting("SPCUDA_STRICT")) throw;
            retry_after_ = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            syslog(LOG_WARNING, "SynologyPhotos CUDA: inference failed: %.400s; using CPU", e.what());
            cpu_fallback(inputs, outputs);
        }
    }

};

Request::Request(const IE::InputsDataMap& in, const IE::OutputsDataMap& out, std::shared_ptr<Executable> exe)
    : IE::IInferRequestInternal(in, out), executable_(std::move(exe)) {
    for (auto& item : in) {
        _inputs[item.first] = allocate(item.second->getTensorDesc());
        _deviceInputs[item.first] = _inputs[item.first];
    }
    for (auto& item : out) _outputs[item.first] = allocate(item.second->getTensorDesc());
}

IE::Blob::Ptr Request::GetBlob(const std::string& name) {
    auto input = _networkInputs.find(name);
    if (input != _networkInputs.end() && _preProcData.count(name) == 0) {
        auto user = _inputs.at(name);
        if (preProcessingRequired(input->second, user, _deviceInputs.at(name))) {
            // Keep the user-visible source separate from the device destination.
            SetBlob(name, user);
        }
    }
    return IE::IInferRequestInternal::GetBlob(name);
}

void Request::SetBlob(const std::string& name, const IE::Blob::Ptr& source) {
    // Copy the shared pointer: it may refer to an element of _inputs that we replace.
    auto blob = source;
    auto input = _networkInputs.find(name);
    if (input == _networkInputs.end() || !blob) {
        IE::IInferRequestInternal::SetBlob(name, blob);
        return;
    }
    auto info = input->second;
    if (info->getPreProcess().getMeanVariant() != IE::MeanVariant::NONE)
        throw std::runtime_error("request mean preprocessing is unsupported");
    const bool preprocess = preProcessingRequired(info, blob, _deviceInputs.at(name));
    if (!preprocess) {
        IE::IInferRequestInternal::SetBlob(name, blob);
        _preProcData.erase(name);
        return;
    }
    // Do not use a previously supplied user buffer as preprocessing output.
    auto destination = allocate(info->getTensorDesc());
    auto previous = _deviceInputs[name];
    auto previous_preproc = _preProcData.find(name);
    const bool had_preproc = previous_preproc != _preProcData.end();
    decltype(_preProcData)::mapped_type saved;
    if (had_preproc) saved = previous_preproc->second;
    // Create a fresh preprocessor so an unsuccessful SetBlob cannot mutate the old ROI.
    _preProcData.erase(name);
    _deviceInputs[name] = destination;
    try {
        IE::IInferRequestInternal::SetBlob(name, blob);
        _inputs[name] = destination;
    } catch (...) {
        _deviceInputs[name] = previous;
        _preProcData.erase(name);
        if (had_preproc) _preProcData.emplace(name, saved);
        throw;
    }
}

void Request::SetBlob(const std::string& name, const IE::Blob::Ptr& blob,
                      const IE::PreProcessInfo& info) {
    if (info.getMeanVariant() != IE::MeanVariant::NONE)
        throw std::runtime_error("request mean preprocessing is unsupported");
    auto it = _networkInputs.find(name);
    if (it == _networkInputs.end()) {
        IE::IInferRequestInternal::SetBlob(name, blob, info);
        return;
    }
    auto previous = IE::copyPreProcess(it->second->getPreProcess());
    try {
        IE::IInferRequestInternal::SetBlob(name, blob, info);
    } catch (...) {
        it->second->getPreProcess() = previous;
        throw;
    }
}

void Request::InferImpl() {
    // GetBlob/SetBlob may not have been called on a default input before Infer.
    for (const auto& item : _networkInputs)
        if (_preProcData.count(item.first) == 0 &&
            preProcessingRequired(item.second, _inputs.at(item.first), _deviceInputs.at(item.first)))
            SetBlob(item.first, _inputs.at(item.first));
    if (!_preProcData.empty()) {
        // Preserve the destination buffers selected by the legacy SetBlob
        // implementation when it registers an ROI or layout conversion.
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
