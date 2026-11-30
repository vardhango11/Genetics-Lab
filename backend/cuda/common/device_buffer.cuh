#pragma once

/**
 * device_buffer.cuh - RAII GPU Device and Pinned Host Memory Buffers.
 *
 * Implements typed, move-only RAII containers managing GPU VRAM allocations
 * (cudaMalloc / cudaFree) and pinned host RAM (cudaMallocHost / cudaFreeHost)
 * with strict bounds validation and asynchronous transfer support.
 */

#include "cuda_utils.cuh"
#include <cstddef>
#include <utility>
#include <stdexcept>
#include <string>

template <typename T>
class DeviceBuffer {
public:
    DeviceBuffer() : ptr_(nullptr), size_(0), bytes_(0) {}

    explicit DeviceBuffer(size_t size) : ptr_(nullptr), size_(0), bytes_(0) {
        allocate(size);
    }

    ~DeviceBuffer() {
        free();
    }

    // Disable copy semantics to prevent double-free
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    // Enable move semantics
    DeviceBuffer(DeviceBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), bytes_(other.bytes_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.bytes_ = 0;
    }

    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = other.ptr_;
            size_ = other.size_;
            bytes_ = other.bytes_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.bytes_ = 0;
        }
        return *this;
    }

    void allocate(size_t size) {
        if (size == size_ && ptr_ != nullptr) {
            return;
        }
        free();
        if (size == 0) {
            return;
        }

        // Check for potential integer overflow during byte calculation
        if (size > (SIZE_MAX / sizeof(T))) {
            std::cerr << "[ERROR] DeviceBuffer allocation overflow: requested "
                      << size << " elements of size " << sizeof(T) << std::endl;
            std::exit(EXIT_FAILURE);
        }

        size_ = size;
        bytes_ = size * sizeof(T);

        cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&ptr_), bytes_);
        if (err != cudaSuccess) {
            std::cerr << "[CUDA OOM ERROR] Failed to allocate " << format_bytes(bytes_)
                      << " on GPU device: " << cudaGetErrorString(err)
                      << " (code " << static_cast<int>(err) << ")" << std::endl;
            ptr_ = nullptr;
            size_ = 0;
            bytes_ = 0;
            std::exit(EXIT_FAILURE);
        }
    }

    void free() {
        if (ptr_ != nullptr) {
            cudaError_t err = cudaFree(ptr_);
            if (err != cudaSuccess) {
                std::cerr << "[CUDA ERROR] cudaFree failed: "
                          << cudaGetErrorString(err) << std::endl;
            }
            ptr_ = nullptr;
        }
        size_ = 0;
        bytes_ = 0;
    }

    void copy_from_host(const T* host_ptr, size_t count = 0, cudaStream_t stream = 0) {
        if (host_ptr == nullptr || ptr_ == nullptr) {
            return;
        }
        size_t n = (count == 0) ? size_ : count;
        if (n > size_) {
            std::cerr << "[ERROR] DeviceBuffer::copy_from_host bounds overflow: target capacity "
                      << size_ << " < requested " << n << std::endl;
            std::exit(EXIT_FAILURE);
        }

        size_t copy_bytes = n * sizeof(T);
        if (stream != 0) {
            CUDA_CHECK(cudaMemcpyAsync(ptr_, host_ptr, copy_bytes, cudaMemcpyHostToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpy(ptr_, host_ptr, copy_bytes, cudaMemcpyHostToDevice));
        }
    }

    void copy_to_host(T* host_ptr, size_t count = 0, cudaStream_t stream = 0) const {
        if (host_ptr == nullptr || ptr_ == nullptr) {
            return;
        }
        size_t n = (count == 0) ? size_ : count;
        if (n > size_) {
            std::cerr << "[ERROR] DeviceBuffer::copy_to_host bounds overflow: source capacity "
                      << size_ << " < requested " << n << std::endl;
            std::exit(EXIT_FAILURE);
        }

        size_t copy_bytes = n * sizeof(T);
        if (stream != 0) {
            CUDA_CHECK(cudaMemcpyAsync(host_ptr, ptr_, copy_bytes, cudaMemcpyDeviceToHost, stream));
        } else {
            CUDA_CHECK(cudaMemcpy(host_ptr, ptr_, copy_bytes, cudaMemcpyDeviceToHost));
        }
    }

    void copy_from_device(const T* dev_ptr, size_t count = 0, cudaStream_t stream = 0) {
        if (dev_ptr == nullptr || ptr_ == nullptr) {
            return;
        }
        size_t n = (count == 0) ? size_ : count;
        if (n > size_) {
            std::cerr << "[ERROR] DeviceBuffer::copy_from_device bounds overflow: target capacity "
                      << size_ << " < requested " << n << std::endl;
            std::exit(EXIT_FAILURE);
        }

        size_t copy_bytes = n * sizeof(T);
        if (stream != 0) {
            CUDA_CHECK(cudaMemcpyAsync(ptr_, dev_ptr, copy_bytes, cudaMemcpyDeviceToDevice, stream));
        } else {
            CUDA_CHECK(cudaMemcpy(ptr_, dev_ptr, copy_bytes, cudaMemcpyDeviceToDevice));
        }
    }

    void fill_zero(cudaStream_t stream = 0) {
        if (ptr_ == nullptr || bytes_ == 0) return;
        if (stream != 0) {
            CUDA_CHECK(cudaMemsetAsync(ptr_, 0, bytes_, stream));
        } else {
            CUDA_CHECK(cudaMemset(ptr_, 0, bytes_));
        }
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    size_t size() const { return size_; }
    size_t bytes() const { return bytes_; }
    bool is_empty() const { return ptr_ == nullptr || size_ == 0; }

private:
    T* ptr_;
    size_t size_;
    size_t bytes_;
};

/**
 * Pinned host memory buffer for high-bandwidth asynchronous PCIe DMA transfers.
 */
template <typename T>
class PinnedHostBuffer {
public:
    PinnedHostBuffer() : ptr_(nullptr), size_(0), bytes_(0) {}

    explicit PinnedHostBuffer(size_t size) : ptr_(nullptr), size_(0), bytes_(0) {
        allocate(size);
    }

    ~PinnedHostBuffer() {
        free();
    }

    PinnedHostBuffer(const PinnedHostBuffer&) = delete;
    PinnedHostBuffer& operator=(const PinnedHostBuffer&) = delete;

    PinnedHostBuffer(PinnedHostBuffer&& other) noexcept
        : ptr_(other.ptr_), size_(other.size_), bytes_(other.bytes_) {
        other.ptr_ = nullptr;
        other.size_ = 0;
        other.bytes_ = 0;
    }

    PinnedHostBuffer& operator=(PinnedHostBuffer&& other) noexcept {
        if (this != &other) {
            free();
            ptr_ = other.ptr_;
            size_ = other.size_;
            bytes_ = other.bytes_;
            other.ptr_ = nullptr;
            other.size_ = 0;
            other.bytes_ = 0;
        }
        return *this;
    }

    void allocate(size_t size) {
        if (size == size_ && ptr_ != nullptr) return;
        free();
        if (size == 0) return;

        if (size > (SIZE_MAX / sizeof(T))) {
            std::cerr << "[ERROR] PinnedHostBuffer allocation overflow" << std::endl;
            std::exit(EXIT_FAILURE);
        }

        size_ = size;
        bytes_ = size * sizeof(T);

        cudaError_t err = cudaMallocHost(reinterpret_cast<void**>(&ptr_), bytes_);
        if (err != cudaSuccess) {
            std::cerr << "[CUDA ERROR] Failed to allocate pinned host memory "
                      << format_bytes(bytes_) << ": " << cudaGetErrorString(err) << std::endl;
            ptr_ = nullptr;
            size_ = 0;
            bytes_ = 0;
            std::exit(EXIT_FAILURE);
        }
    }

    void free() {
        if (ptr_ != nullptr) {
            cudaFreeHost(ptr_);
            ptr_ = nullptr;
        }
        size_ = 0;
        bytes_ = 0;
    }

    T* data() { return ptr_; }
    const T* data() const { return ptr_; }
    T* get() { return ptr_; }
    const T* get() const { return ptr_; }
    size_t size() const { return size_; }
    size_t bytes() const { return bytes_; }
    bool is_empty() const { return ptr_ == nullptr || size_ == 0; }

private:
    T* ptr_;
    size_t size_;
    size_t bytes_;
};
