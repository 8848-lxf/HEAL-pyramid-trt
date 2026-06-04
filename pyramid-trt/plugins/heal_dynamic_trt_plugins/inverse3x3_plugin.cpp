#include "inverse3x3_plugin.h"

#include <NvInferPlugin.h>

using namespace nvinfer1;

namespace heal_trt
{

namespace
{
char const* kName = "Inverse3x3TRT";
} // namespace

Inverse3x3Plugin::Inverse3x3Plugin(float eps, bool debug)
    : mEps(eps)
    , mDebug(debug)
{
}

Inverse3x3Plugin::Inverse3x3Plugin(void const* data, size_t length)
{
    assert(length == getSerializationSize());
    char const* d = static_cast<char const*>(data);
    mEps = readFromBuffer<float>(d);
    mDebug = readFromBuffer<bool>(d);
}

IPluginV2DynamicExt* Inverse3x3Plugin::clone() const noexcept
{
    auto* plugin = new Inverse3x3Plugin(mEps, mDebug);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

int32_t Inverse3x3Plugin::getNbOutputs() const noexcept
{
    return 1;
}

DimsExprs Inverse3x3Plugin::getOutputDimensions(
    int32_t, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder&) noexcept
{
    assert(nbInputs == 1);
    return inputs[0];
}

bool Inverse3x3Plugin::supportsFormatCombination(
    int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    assert(nbInputs == 1 && nbOutputs == 1);
    auto const& desc = inOut[pos];
    if (pos == 0)
    {
        return isFp(desc.type) && desc.format == TensorFormat::kLINEAR;
    }
    return desc.type == inOut[0].type && desc.format == TensorFormat::kLINEAR;
}

void Inverse3x3Plugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const*, int32_t) noexcept
{
    if (nbInputs != 1 || in[0].desc.dims.nbDims < 2)
    {
        std::cerr << "[Inverse3x3TRT] expected one [...,3,3] input." << std::endl;
        return;
    }
    auto const& d = in[0].desc.dims;
    if (d.d[d.nbDims - 1] != 3 || d.d[d.nbDims - 2] != 3)
    {
        std::cerr << "[Inverse3x3TRT] last two dimensions must be 3x3." << std::endl;
    }
}

size_t Inverse3x3Plugin::getWorkspaceSize(
    PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) const noexcept
{
    return 0;
}

int32_t Inverse3x3Plugin::enqueue(
    PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
    void*, cudaStream_t stream) noexcept
{
    int64_t elems = volume(inputDesc[0].dims);
    int64_t numMatrices = elems / 9;
    launchInverse3x3(inputs[0], outputs[0], numMatrices, inputDesc[0].type, mEps, stream);
    return 0;
}

size_t Inverse3x3Plugin::getSerializationSize() const noexcept
{
    return sizeof(float) + sizeof(bool);
}

void Inverse3x3Plugin::serialize(void* buffer) const noexcept
{
    char* d = static_cast<char*>(buffer);
    writeToBuffer<float>(d, mEps);
    writeToBuffer<bool>(d, mDebug);
}

void Inverse3x3Plugin::destroy() noexcept
{
    delete this;
}

void Inverse3x3Plugin::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace ? pluginNamespace : "";
}

char const* Inverse3x3Plugin::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

char const* Inverse3x3Plugin::getPluginType() const noexcept
{
    return kName;
}

char const* Inverse3x3Plugin::getPluginVersion() const noexcept
{
    return kPluginVersion;
}

DataType Inverse3x3Plugin::getOutputDataType(int32_t, DataType const* inputTypes, int32_t) const noexcept
{
    return inputTypes[0];
}

void Inverse3x3Plugin::attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept {}
void Inverse3x3Plugin::detachFromContext() noexcept {}
int32_t Inverse3x3Plugin::initialize() noexcept { return 0; }
void Inverse3x3Plugin::terminate() noexcept {}

Inverse3x3PluginCreator::Inverse3x3PluginCreator()
{
    mFields.emplace_back(PluginField{"eps", nullptr, PluginFieldType::kFLOAT32, 1});
    mFields.emplace_back(PluginField{"debug", nullptr, PluginFieldType::kINT32, 1});
    mFC.nbFields = static_cast<int32_t>(mFields.size());
    mFC.fields = mFields.data();
}

char const* Inverse3x3PluginCreator::getPluginName() const noexcept { return kName; }
char const* Inverse3x3PluginCreator::getPluginVersion() const noexcept { return kPluginVersion; }
PluginFieldCollection const* Inverse3x3PluginCreator::getFieldNames() noexcept { return &mFC; }

IPluginV2* Inverse3x3PluginCreator::createPlugin(char const*, PluginFieldCollection const* fc) noexcept
{
    PluginFieldReader reader(fc);
    float eps = reader.get<float>("eps", 1.0e-8F);
    int32_t debug = reader.get<int32_t>("debug", 0);
    auto* plugin = new Inverse3x3Plugin(eps, debug != 0);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

IPluginV2* Inverse3x3PluginCreator::deserializePlugin(char const*, void const* serialData, size_t serialLength) noexcept
{
    auto* plugin = new Inverse3x3Plugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

void Inverse3x3PluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept
{
    mNamespace = pluginNamespace ? pluginNamespace : "";
}

char const* Inverse3x3PluginCreator::getPluginNamespace() const noexcept
{
    return mNamespace.c_str();
}

} // namespace heal_trt

