#include "bev_warp_dynamic_plugin.h"

#include <NvInferPlugin.h>

using namespace nvinfer1;

namespace heal_trt
{
namespace
{
char const* kName = "BEVWarpDynamicTRT";
} // namespace

BEVWarpPlugin::BEVWarpPlugin(BEVWarpParams params)
    : mParams(params)
{
}

BEVWarpPlugin::BEVWarpPlugin(void const* data, size_t length)
{
    assert(length == getSerializationSize());
    char const* d = static_cast<char const*>(data);
    mParams = readFromBuffer<BEVWarpParams>(d);
}

IPluginV2DynamicExt* BEVWarpPlugin::clone() const noexcept
{
    auto* plugin = new BEVWarpPlugin(mParams);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

int32_t BEVWarpPlugin::getNbOutputs() const noexcept { return 1; }

DimsExprs BEVWarpPlugin::getOutputDimensions(
    int32_t, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder&) noexcept
{
    assert(nbInputs == 2 || nbInputs == 3);
    return inputs[0];
}

bool BEVWarpPlugin::supportsFormatCombination(
    int32_t pos, PluginTensorDesc const* inOut, int32_t nbInputs, int32_t nbOutputs) noexcept
{
    assert((nbInputs == 2 || nbInputs == 3) && nbOutputs == 1);
    if (pos == 0)
    {
        return isFp(inOut[pos].type) && inOut[pos].format == TensorFormat::kLINEAR;
    }
    if (pos == 1)
    {
        return isFp(inOut[pos].type) && inOut[pos].format == TensorFormat::kLINEAR;
    }
    if (nbInputs == 3 && pos == 2)
    {
        return (inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kHALF
                   || inOut[pos].type == DataType::kINT32 || inOut[pos].type == DataType::kBOOL)
            && inOut[pos].format == TensorFormat::kLINEAR;
    }
    return inOut[pos].type == inOut[0].type && inOut[pos].format == TensorFormat::kLINEAR;
}

void BEVWarpPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const*, int32_t) noexcept
{
    if (nbInputs != 2 && nbInputs != 3)
    {
        std::cerr << "[BEVWarpDynamicTRT] expected feature, theta, optional agent_mask." << std::endl;
        return;
    }
    auto const& x = in[0].desc.dims;
    auto const& theta = in[1].desc.dims;
    if (x.nbDims != 4 || theta.nbDims != 3 || theta.d[1] != 2 || theta.d[2] != 3)
    {
        std::cerr << "[BEVWarpDynamicTRT] expected feature [N,C,H,W] and theta [N,2,3]." << std::endl;
    }
}

size_t BEVWarpPlugin::getWorkspaceSize(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) const noexcept
{
    return 0;
}

int32_t BEVWarpPlugin::enqueue(
    PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
    void*, cudaStream_t stream) noexcept
{
    auto const& d = inputDesc[0].dims;
    int32_t N = d.d[0];
    int32_t C = d.d[1];
    int32_t H = d.d[2];
    int32_t W = d.d[3];
    bool hasMask = mParams.hasAgentMask != 0;
    launchBEVWarp(
        inputs[0], inputs[1], hasMask ? inputs[2] : nullptr, outputs[0], N, C, H, W, mParams.alignCorners != 0,
        hasMask, inputDesc[0].type, inputDesc[1].type, hasMask ? inputDesc[2].type : DataType::kFLOAT, stream);
    return 0;
}

size_t BEVWarpPlugin::getSerializationSize() const noexcept { return sizeof(BEVWarpParams); }

void BEVWarpPlugin::serialize(void* buffer) const noexcept
{
    char* d = static_cast<char*>(buffer);
    writeToBuffer<BEVWarpParams>(d, mParams);
}

void BEVWarpPlugin::destroy() noexcept { delete this; }
void BEVWarpPlugin::setPluginNamespace(char const* pluginNamespace) noexcept { mNamespace = pluginNamespace ? pluginNamespace : ""; }
char const* BEVWarpPlugin::getPluginNamespace() const noexcept { return mNamespace.c_str(); }
char const* BEVWarpPlugin::getPluginType() const noexcept { return kName; }
char const* BEVWarpPlugin::getPluginVersion() const noexcept { return kPluginVersion; }
DataType BEVWarpPlugin::getOutputDataType(int32_t, DataType const* inputTypes, int32_t) const noexcept { return inputTypes[0]; }
void BEVWarpPlugin::attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept {}
void BEVWarpPlugin::detachFromContext() noexcept {}
int32_t BEVWarpPlugin::initialize() noexcept { return 0; }
void BEVWarpPlugin::terminate() noexcept {}

BEVWarpPluginCreator::BEVWarpPluginCreator()
{
    mFields.emplace_back(PluginField{"align_corners", nullptr, PluginFieldType::kINT32, 1});
    mFields.emplace_back(PluginField{"has_agent_mask", nullptr, PluginFieldType::kINT32, 1});
    mFields.emplace_back(PluginField{"height", nullptr, PluginFieldType::kINT32, 1});
    mFields.emplace_back(PluginField{"width", nullptr, PluginFieldType::kINT32, 1});
    mFields.emplace_back(PluginField{"mode", nullptr, PluginFieldType::kCHAR, 1});
    mFields.emplace_back(PluginField{"padding_mode", nullptr, PluginFieldType::kCHAR, 1});
    mFC.nbFields = static_cast<int32_t>(mFields.size());
    mFC.fields = mFields.data();
}

char const* BEVWarpPluginCreator::getPluginName() const noexcept { return kName; }
char const* BEVWarpPluginCreator::getPluginVersion() const noexcept { return kPluginVersion; }
PluginFieldCollection const* BEVWarpPluginCreator::getFieldNames() noexcept { return &mFC; }

IPluginV2* BEVWarpPluginCreator::createPlugin(char const*, PluginFieldCollection const* fc) noexcept
{
    PluginFieldReader reader(fc);
    BEVWarpParams p{};
    p.alignCorners = reader.get<int32_t>("align_corners", 0);
    p.hasAgentMask = reader.get<int32_t>("has_agent_mask", 0);
    auto* plugin = new BEVWarpPlugin(p);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

IPluginV2* BEVWarpPluginCreator::deserializePlugin(char const*, void const* serialData, size_t serialLength) noexcept
{
    auto* plugin = new BEVWarpPlugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

void BEVWarpPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept { mNamespace = pluginNamespace ? pluginNamespace : ""; }
char const* BEVWarpPluginCreator::getPluginNamespace() const noexcept { return mNamespace.c_str(); }

} // namespace heal_trt
