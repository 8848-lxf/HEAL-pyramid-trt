#pragma once

#include <NvInfer.h>
#include <cuda_runtime_api.h>

#include <cassert>
#include <cstring>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

namespace heal_trt
{

constexpr char const* kPluginNamespace = "";
constexpr char const* kPluginVersion = "2";

#define HEAL_CUDA_CHECK(expr)                                                                                         \
    do                                                                                                                \
    {                                                                                                                 \
        cudaError_t _err = (expr);                                                                                    \
        if (_err != cudaSuccess)                                                                                      \
        {                                                                                                             \
            std::cerr << "[heal_trt][CUDA] " << cudaGetErrorString(_err) << " at " << __FILE__ << ":" << __LINE__  \
                      << std::endl;                                                                                   \
            return static_cast<int>(_err);                                                                            \
        }                                                                                                             \
    } while (0)

template <typename T>
inline void writeToBuffer(char*& buffer, T const& value)
{
    std::memcpy(buffer, &value, sizeof(T));
    buffer += sizeof(T);
}

template <typename T>
inline T readFromBuffer(char const*& buffer)
{
    T value{};
    std::memcpy(&value, buffer, sizeof(T));
    buffer += sizeof(T);
    return value;
}

inline int64_t volume(nvinfer1::Dims const& dims)
{
    int64_t v = 1;
    for (int32_t i = 0; i < dims.nbDims; ++i)
    {
        v *= static_cast<int64_t>(dims.d[i]);
    }
    return v;
}

inline char const* dtypeName(nvinfer1::DataType type)
{
    switch (type)
    {
    case nvinfer1::DataType::kFLOAT: return "FP32";
    case nvinfer1::DataType::kHALF: return "FP16";
    case nvinfer1::DataType::kINT32: return "INT32";
    case nvinfer1::DataType::kBOOL: return "BOOL";
    default: return "UNKNOWN";
    }
}

inline bool isFp(nvinfer1::DataType type)
{
    return type == nvinfer1::DataType::kFLOAT || type == nvinfer1::DataType::kHALF;
}

struct PluginFieldReader
{
    nvinfer1::PluginFieldCollection const* fc{nullptr};

    explicit PluginFieldReader(nvinfer1::PluginFieldCollection const* fields)
        : fc(fields)
    {
    }

    template <typename T>
    T get(char const* name, T defaultValue) const
    {
        if (fc == nullptr)
        {
            return defaultValue;
        }
        for (int32_t i = 0; i < fc->nbFields; ++i)
        {
            auto const& f = fc->fields[i];
            if (std::strcmp(f.name, name) == 0 && f.data != nullptr)
            {
                return *static_cast<T const*>(f.data);
            }
        }
        return defaultValue;
    }
};

// CUDA launchers implemented in bev_pool_kernel.cu.
void launchInverse3x3(
    void const* input, void* output, int64_t numMatrices, nvinfer1::DataType dtype, float eps, cudaStream_t stream);

void launchSE3Inverse(
    void const* input, void* output, int64_t numMatrices, nvinfer1::DataType dtype, bool debug, cudaStream_t stream);

void launchBEVPool(
    void const* features,
    void const* geom,
    void const* agentMask,
    void* output,
    int32_t B,
    int32_t N,
    int32_t D,
    int32_t H,
    int32_t W,
    int32_t C,
    int32_t nxX,
    int32_t nxY,
    int32_t nxZ,
    float dxX,
    float dxY,
    float dxZ,
    float bxX,
    float bxY,
    float bxZ,
    bool hasAgentMask,
    nvinfer1::DataType featureType,
    nvinfer1::DataType geomType,
    nvinfer1::DataType maskType,
    cudaStream_t stream);

void launchBEVWarp(
    void const* feature,
    void const* theta,
    void const* agentMask,
    void* output,
    int32_t N,
    int32_t C,
    int32_t H,
    int32_t W,
    bool alignCorners,
    bool hasAgentMask,
    nvinfer1::DataType featureType,
    nvinfer1::DataType thetaType,
    nvinfer1::DataType maskType,
    cudaStream_t stream);

} // namespace heal_trt
