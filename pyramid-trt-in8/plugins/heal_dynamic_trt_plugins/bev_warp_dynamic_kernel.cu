#include "plugin_common.h"

#include <cuda_fp16.h>
#include <cmath>

namespace heal_trt
{
namespace
{

template <typename T>
__device__ float readScalar(T const* ptr, int64_t idx)
{
    return static_cast<float>(ptr[idx]);
}

template <>
__device__ float readScalar<half>(half const* ptr, int64_t idx)
{
    return __half2float(ptr[idx]);
}

template <typename T>
__device__ void writeScalar(T* ptr, int64_t idx, float value)
{
    ptr[idx] = static_cast<T>(value);
}

template <>
__device__ void writeScalar<half>(half* ptr, int64_t idx, float value)
{
    ptr[idx] = __float2half(value);
}

__device__ bool maskValid(void const* mask, int32_t idx, nvinfer1::DataType type)
{
    if (mask == nullptr)
    {
        return true;
    }
    if (type == nvinfer1::DataType::kINT32)
    {
        return static_cast<int32_t const*>(mask)[idx] != 0;
    }
    if (type == nvinfer1::DataType::kBOOL)
    {
        return static_cast<bool const*>(mask)[idx];
    }
    if (type == nvinfer1::DataType::kHALF)
    {
        return __half2float(static_cast<half const*>(mask)[idx]) > 0.5F;
    }
    return static_cast<float const*>(mask)[idx] > 0.5F;
}

__device__ float normalizedFromPixel(int32_t p, int32_t size, bool alignCorners)
{
    if (alignCorners)
    {
        return size > 1 ? -1.0F + 2.0F * static_cast<float>(p) / static_cast<float>(size - 1) : 0.0F;
    }
    return (2.0F * (static_cast<float>(p) + 0.5F) / static_cast<float>(size)) - 1.0F;
}

__device__ float pixelFromNormalized(float coord, int32_t size, bool alignCorners)
{
    if (alignCorners)
    {
        return size > 1 ? ((coord + 1.0F) * 0.5F) * static_cast<float>(size - 1) : 0.0F;
    }
    return ((coord + 1.0F) * static_cast<float>(size) - 1.0F) * 0.5F;
}

template <typename T, typename G>
__global__ void bevWarpKernel(
    T const* feature,
    G const* theta,
    void const* agentMask,
    T* output,
    int64_t numel,
    int32_t N,
    int32_t C,
    int32_t H,
    int32_t W,
    bool alignCorners,
    bool hasAgentMask,
    nvinfer1::DataType maskType)
{
    int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= numel)
    {
        return;
    }

    int32_t w = static_cast<int32_t>(linear % W);
    int64_t tmp = linear / W;
    int32_t h = static_cast<int32_t>(tmp % H);
    tmp /= H;
    int32_t c = static_cast<int32_t>(tmp % C);
    int32_t n = static_cast<int32_t>(tmp / C);

    if (hasAgentMask && !maskValid(agentMask, n, maskType))
    {
        writeScalar(output, linear, 0.0F);
        return;
    }

    int64_t to = static_cast<int64_t>(n) * 6;
    float t00 = readScalar(theta, to + 0);
    float t01 = readScalar(theta, to + 1);
    float t02 = readScalar(theta, to + 2);
    float t10 = readScalar(theta, to + 3);
    float t11 = readScalar(theta, to + 4);
    float t12 = readScalar(theta, to + 5);

    float xOut = normalizedFromPixel(w, W, alignCorners);
    float yOut = normalizedFromPixel(h, H, alignCorners);
    float xNorm = t00 * xOut + t01 * yOut + t02;
    float yNorm = t10 * xOut + t11 * yOut + t12;
    float x = pixelFromNormalized(xNorm, W, alignCorners);
    float y = pixelFromNormalized(yNorm, H, alignCorners);

    int32_t x0 = static_cast<int32_t>(floorf(x));
    int32_t y0 = static_cast<int32_t>(floorf(y));
    int32_t x1 = x0 + 1;
    int32_t y1 = y0 + 1;
    float wx1 = x - static_cast<float>(x0);
    float wy1 = y - static_cast<float>(y0);
    float wx0 = 1.0F - wx1;
    float wy0 = 1.0F - wy1;

    float value = 0.0F;
    int64_t base = (static_cast<int64_t>(n) * C + c) * H * W;
    if (x0 >= 0 && x0 < W && y0 >= 0 && y0 < H)
    {
        value += readScalar(feature, base + y0 * W + x0) * wx0 * wy0;
    }
    if (x1 >= 0 && x1 < W && y0 >= 0 && y0 < H)
    {
        value += readScalar(feature, base + y0 * W + x1) * wx1 * wy0;
    }
    if (x0 >= 0 && x0 < W && y1 >= 0 && y1 < H)
    {
        value += readScalar(feature, base + y1 * W + x0) * wx0 * wy1;
    }
    if (x1 >= 0 && x1 < W && y1 >= 0 && y1 < H)
    {
        value += readScalar(feature, base + y1 * W + x1) * wx1 * wy1;
    }

    writeScalar(output, linear, value);
}

template <typename T, typename G>
void launchBEVWarpTyped(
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
    nvinfer1::DataType maskType,
    cudaStream_t stream)
{
    int64_t numel = static_cast<int64_t>(N) * C * H * W;
    int threads = 256;
    int blocks = static_cast<int>((numel + threads - 1) / threads);
    bevWarpKernel<T, G><<<blocks, threads, 0, stream>>>(
        static_cast<T const*>(feature), static_cast<G const*>(theta), agentMask, static_cast<T*>(output), numel,
        N, C, H, W, alignCorners, hasAgentMask, maskType);
}

template <typename T>
void launchBEVWarpByThetaType(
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
    nvinfer1::DataType thetaType,
    nvinfer1::DataType maskType,
    cudaStream_t stream)
{
    if (thetaType == nvinfer1::DataType::kHALF)
    {
        launchBEVWarpTyped<T, half>(
            feature, theta, agentMask, output, N, C, H, W, alignCorners, hasAgentMask, maskType, stream);
    }
    else
    {
        launchBEVWarpTyped<T, float>(
            feature, theta, agentMask, output, N, C, H, W, alignCorners, hasAgentMask, maskType, stream);
    }
}

} // namespace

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
    cudaStream_t stream)
{
    if (featureType == nvinfer1::DataType::kHALF)
    {
        launchBEVWarpByThetaType<half>(
            feature, theta, agentMask, output, N, C, H, W, alignCorners, hasAgentMask, thetaType, maskType, stream);
    }
    else
    {
        launchBEVWarpByThetaType<float>(
            feature, theta, agentMask, output, N, C, H, W, alignCorners, hasAgentMask, thetaType, maskType, stream);
    }
}

} // namespace heal_trt
