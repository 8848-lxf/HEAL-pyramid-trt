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

template <typename T>
__global__ void inverse3x3Kernel(T const* input, T* output, int64_t n, float eps)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n)
    {
        return;
    }
    int64_t off = idx * 9;
    float a00 = readScalar(input, off + 0);
    float a01 = readScalar(input, off + 1);
    float a02 = readScalar(input, off + 2);
    float a10 = readScalar(input, off + 3);
    float a11 = readScalar(input, off + 4);
    float a12 = readScalar(input, off + 5);
    float a20 = readScalar(input, off + 6);
    float a21 = readScalar(input, off + 7);
    float a22 = readScalar(input, off + 8);

    float c00 = a11 * a22 - a12 * a21;
    float c01 = a02 * a21 - a01 * a22;
    float c02 = a01 * a12 - a02 * a11;
    float c10 = a12 * a20 - a10 * a22;
    float c11 = a00 * a22 - a02 * a20;
    float c12 = a02 * a10 - a00 * a12;
    float c20 = a10 * a21 - a11 * a20;
    float c21 = a01 * a20 - a00 * a21;
    float c22 = a00 * a11 - a01 * a10;
    float det = a00 * c00 + a01 * c10 + a02 * c20;
    float safeDet = fabsf(det) < eps ? copysignf(eps, det == 0.0F ? 1.0F : det) : det;
    float invDet = 1.0F / safeDet;

    writeScalar(output, off + 0, c00 * invDet);
    writeScalar(output, off + 1, c01 * invDet);
    writeScalar(output, off + 2, c02 * invDet);
    writeScalar(output, off + 3, c10 * invDet);
    writeScalar(output, off + 4, c11 * invDet);
    writeScalar(output, off + 5, c12 * invDet);
    writeScalar(output, off + 6, c20 * invDet);
    writeScalar(output, off + 7, c21 * invDet);
    writeScalar(output, off + 8, c22 * invDet);
}

template <typename T>
__global__ void se3InverseKernel(T const* input, T* output, int64_t n)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n)
    {
        return;
    }
    int64_t o = idx * 16;
    float r00 = readScalar(input, o + 0);
    float r01 = readScalar(input, o + 1);
    float r02 = readScalar(input, o + 2);
    float tx = readScalar(input, o + 3);
    float r10 = readScalar(input, o + 4);
    float r11 = readScalar(input, o + 5);
    float r12 = readScalar(input, o + 6);
    float ty = readScalar(input, o + 7);
    float r20 = readScalar(input, o + 8);
    float r21 = readScalar(input, o + 9);
    float r22 = readScalar(input, o + 10);
    float tz = readScalar(input, o + 11);

    writeScalar(output, o + 0, r00);
    writeScalar(output, o + 1, r10);
    writeScalar(output, o + 2, r20);
    writeScalar(output, o + 3, -(r00 * tx + r10 * ty + r20 * tz));
    writeScalar(output, o + 4, r01);
    writeScalar(output, o + 5, r11);
    writeScalar(output, o + 6, r21);
    writeScalar(output, o + 7, -(r01 * tx + r11 * ty + r21 * tz));
    writeScalar(output, o + 8, r02);
    writeScalar(output, o + 9, r12);
    writeScalar(output, o + 10, r22);
    writeScalar(output, o + 11, -(r02 * tx + r12 * ty + r22 * tz));
    writeScalar(output, o + 12, 0.0F);
    writeScalar(output, o + 13, 0.0F);
    writeScalar(output, o + 14, 0.0F);
    writeScalar(output, o + 15, 1.0F);
}

template <typename T>
__global__ void zeroKernel(T* output, int64_t n)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        output[idx] = T(0);
    }
}

template <>
__global__ void zeroKernel<half>(half* output, int64_t n)
{
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx < n)
    {
        output[idx] = __float2half(0.0F);
    }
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

template <typename T>
__device__ void atomicAddTyped(T* ptr, float value)
{
    atomicAdd(ptr, static_cast<T>(value));
}

template <>
__device__ void atomicAddTyped<half>(half* ptr, float value)
{
#if __CUDA_ARCH__ >= 700
    atomicAdd(ptr, __float2half(value));
#endif
}

template <typename T, typename G>
__global__ void bevScatterKernel(
    T const* features,
    G const* geom,
    void const* agentMask,
    T* output,
    int64_t pointChannels,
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
    nvinfer1::DataType maskType)
{
    int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (linear >= pointChannels)
    {
        return;
    }
    int32_t c = static_cast<int32_t>(linear % C);
    int64_t p = linear / C;

    int32_t b = static_cast<int32_t>(p / (static_cast<int64_t>(N) * D * H * W));
    if (hasAgentMask && !maskValid(agentMask, b, maskType))
    {
        return;
    }

    int64_t geomBase = p * 3;
    float gx = readScalar(geom, geomBase + 0);
    float gy = readScalar(geom, geomBase + 1);
    float gz = readScalar(geom, geomBase + 2);
    int32_t ix = static_cast<int32_t>(floorf((gx - (bxX - dxX * 0.5F)) / dxX));
    int32_t iy = static_cast<int32_t>(floorf((gy - (bxY - dxY * 0.5F)) / dxY));
    int32_t iz = static_cast<int32_t>(floorf((gz - (bxZ - dxZ * 0.5F)) / dxZ));
    if (ix < 0 || ix >= nxX || iy < 0 || iy >= nxY || iz < 0 || iz >= nxZ)
    {
        return;
    }

    int64_t outIndex = (((static_cast<int64_t>(b) * (C * nxZ) + iz * C + c) * nxY + iy) * nxX + ix);
    atomicAddTyped(output + outIndex, readScalar(features, p * C + c));
}

template <typename T>
void launchInverse3x3Typed(void const* input, void* output, int64_t n, float eps, cudaStream_t stream)
{
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    inverse3x3Kernel<T><<<blocks, threads, 0, stream>>>(static_cast<T const*>(input), static_cast<T*>(output), n, eps);
}

template <typename T>
void launchSE3InverseTyped(void const* input, void* output, int64_t n, cudaStream_t stream)
{
    int threads = 256;
    int blocks = static_cast<int>((n + threads - 1) / threads);
    se3InverseKernel<T><<<blocks, threads, 0, stream>>>(static_cast<T const*>(input), static_cast<T*>(output), n);
}

template <typename T, typename G>
void launchBEVPoolTyped(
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
    nvinfer1::DataType maskType,
    cudaStream_t stream)
{
    int64_t outElems = static_cast<int64_t>(B) * C * nxZ * nxY * nxX;
    int threads = 256;
    int blocks = static_cast<int>((outElems + threads - 1) / threads);
    zeroKernel<T><<<blocks, threads, 0, stream>>>(static_cast<T*>(output), outElems);

    int64_t pointChannels = static_cast<int64_t>(B) * N * D * H * W * C;
    blocks = static_cast<int>((pointChannels + threads - 1) / threads);
    bevScatterKernel<T, G><<<blocks, threads, 0, stream>>>(
        static_cast<T const*>(features), static_cast<G const*>(geom), agentMask, static_cast<T*>(output),
        pointChannels, B, N, D, H, W, C, nxX, nxY, nxZ, dxX, dxY, dxZ, bxX, bxY, bxZ, hasAgentMask, maskType);
}

template <typename T>
void launchBEVPoolByGeomType(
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
    nvinfer1::DataType geomType,
    nvinfer1::DataType maskType,
    cudaStream_t stream)
{
    if (geomType == nvinfer1::DataType::kHALF)
    {
        launchBEVPoolTyped<T, half>(
            features, geom, agentMask, output, B, N, D, H, W, C, nxX, nxY, nxZ, dxX, dxY, dxZ, bxX, bxY, bxZ,
            hasAgentMask, maskType, stream);
    }
    else
    {
        launchBEVPoolTyped<T, float>(
            features, geom, agentMask, output, B, N, D, H, W, C, nxX, nxY, nxZ, dxX, dxY, dxZ, bxX, bxY, bxZ,
            hasAgentMask, maskType, stream);
    }
}

} // namespace

void launchInverse3x3(
    void const* input, void* output, int64_t numMatrices, nvinfer1::DataType dtype, float eps, cudaStream_t stream)
{
    if (dtype == nvinfer1::DataType::kHALF)
    {
        launchInverse3x3Typed<half>(input, output, numMatrices, eps, stream);
    }
    else
    {
        launchInverse3x3Typed<float>(input, output, numMatrices, eps, stream);
    }
}

void launchSE3Inverse(
    void const* input, void* output, int64_t numMatrices, nvinfer1::DataType dtype, bool, cudaStream_t stream)
{
    if (dtype == nvinfer1::DataType::kHALF)
    {
        launchSE3InverseTyped<half>(input, output, numMatrices, stream);
    }
    else
    {
        launchSE3InverseTyped<float>(input, output, numMatrices, stream);
    }
}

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
    cudaStream_t stream)
{
    if (featureType == nvinfer1::DataType::kHALF)
    {
        launchBEVPoolByGeomType<half>(
            features, geom, agentMask, output, B, N, D, H, W, C, nxX, nxY, nxZ, dxX, dxY, dxZ, bxX, bxY, bxZ,
            hasAgentMask, geomType, maskType, stream);
    }
    else
    {
        launchBEVPoolByGeomType<float>(
            features, geom, agentMask, output, B, N, D, H, W, C, nxX, nxY, nxZ, dxX, dxY, dxZ, bxX, bxY, bxZ,
            hasAgentMask, geomType, maskType, stream);
    }
}

} // namespace heal_trt
