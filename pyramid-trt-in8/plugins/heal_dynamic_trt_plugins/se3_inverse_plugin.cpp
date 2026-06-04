#include "se3_inverse_plugin.h"

#include <NvInferPlugin.h>

using namespace nvinfer1;

namespace heal_trt
{
namespace
{
char const* kName = "SE3InverseTRT";
} // namespace

SE3InversePlugin::SE3InversePlugin(bool debug)
    : mDebug(debug)
{
}

SE3InversePlugin::SE3InversePlugin(void const* data, size_t length)
{
    assert(length == getSerializationSize());
    char const* d = static_cast<char const*>(data);
    mDebug = readFromBuffer<bool>(d);
}

IPluginV2DynamicExt* SE3InversePlugin::clone() const noexcept
{
    auto* plugin = new SE3InversePlugin(mDebug);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

int32_t SE3InversePlugin::getNbOutputs() const noexcept { return 1; }

DimsExprs SE3InversePlugin::getOutputDimensions(
    int32_t, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder&) noexcept
{
    assert(nbInputs == 1);
    return inputs[0];
}

bool SE3InversePlugin::supportsFormatCombination(
    int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    assert(nbInputs == 1 && nbOutputs == 1);
    if (pos == 0)
    {
        return isFp(inOut[pos].type) && inOut[pos].format == TensorFormat::kLINEAR;
    }
    return inOut[pos].type == inOut[0].type && inOut[pos].format == TensorFormat::kLINEAR;
}

void SE3InversePlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const*, int32_t) noexcept
{
    if (nbInputs != 1 || in[0].desc.dims.nbDims < 2)
    {
        std::cerr << "[SE3InverseTRT] expected one [...,4,4] input." << std::endl;
        return;
    }
    auto const& d = in[0].desc.dims;
    if (d.d[d.nbDims - 1] != 4 || d.d[d.nbDims - 2] != 4)
    {
        std::cerr << "[SE3InverseTRT] last two dimensions must be 4x4." << std::endl;
    }
}

size_t SE3InversePlugin::getWorkspaceSize(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) const noexcept
{
    return 0;
}

int32_t SE3InversePlugin::enqueue(
    PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
    void*, cudaStream_t stream) noexcept
{
    int64_t numMatrices = volume(inputDesc[0].dims) / 16;
    launchSE3Inverse(inputs[0], outputs[0], numMatrices, inputDesc[0].type, mDebug, stream);
    return 0;
}

size_t SE3InversePlugin::getSerializationSize() const noexcept { return sizeof(bool); }

void SE3InversePlugin::serialize(void* buffer) const noexcept
{
    char* d = static_cast<char*>(buffer);
    writeToBuffer<bool>(d, mDebug);
}

void SE3InversePlugin::destroy() noexcept { delete this; }
void SE3InversePlugin::setPluginNamespace(char const* pluginNamespace) noexcept { mNamespace = pluginNamespace ? pluginNamespace : ""; }
char const* SE3InversePlugin::getPluginNamespace() const noexcept { return mNamespace.c_str(); }
char const* SE3InversePlugin::getPluginType() const noexcept { return kName; }
char const* SE3InversePlugin::getPluginVersion() const noexcept { return kPluginVersion; }
DataType SE3InversePlugin::getOutputDataType(int32_t, DataType const* inputTypes, int32_t) const noexcept { return inputTypes[0]; }
void SE3InversePlugin::attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept {}
void SE3InversePlugin::detachFromContext() noexcept {}
int32_t SE3InversePlugin::initialize() noexcept { return 0; }
void SE3InversePlugin::terminate() noexcept {}

SE3InversePluginCreator::SE3InversePluginCreator()
{
    mFields.emplace_back(PluginField{"debug", nullptr, PluginFieldType::kINT32, 1});
    mFC.nbFields = static_cast<int32_t>(mFields.size());
    mFC.fields = mFields.data();
}

char const* SE3InversePluginCreator::getPluginName() const noexcept { return kName; }
char const* SE3InversePluginCreator::getPluginVersion() const noexcept { return kPluginVersion; }
PluginFieldCollection const* SE3InversePluginCreator::getFieldNames() noexcept { return &mFC; }

IPluginV2* SE3InversePluginCreator::createPlugin(char const*, PluginFieldCollection const* fc) noexcept
{
    PluginFieldReader reader(fc);
    int32_t debug = reader.get<int32_t>("debug", 0);
    auto* plugin = new SE3InversePlugin(debug != 0);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

IPluginV2* SE3InversePluginCreator::deserializePlugin(char const*, void const* serialData, size_t serialLength) noexcept
{
    auto* plugin = new SE3InversePlugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

void SE3InversePluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept { mNamespace = pluginNamespace ? pluginNamespace : ""; }
char const* SE3InversePluginCreator::getPluginNamespace() const noexcept { return mNamespace.c_str(); }

} // namespace heal_trt

