#include "bev_pool_dynamic_plugin.h"

#include <NvInferPlugin.h>

using namespace nvinfer1;

namespace heal_trt
{
namespace
{
char const* kName = "BEVPoolDynamicTRT";
} // namespace

BEVPoolPlugin::BEVPoolPlugin(BEVPoolParams params)
    : mParams(params)
{
}

BEVPoolPlugin::BEVPoolPlugin(void const* data, size_t length)
{
    assert(length == getSerializationSize());
    char const* d = static_cast<char const*>(data);
    mParams = readFromBuffer<BEVPoolParams>(d);
}

IPluginV2DynamicExt* BEVPoolPlugin::clone() const noexcept
{
    auto* plugin = new BEVPoolPlugin(mParams);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

int32_t BEVPoolPlugin::getNbOutputs() const noexcept { return 1; }

DimsExprs BEVPoolPlugin::getOutputDimensions(
    int32_t, DimsExprs const* inputs, int32_t nbInputs, IExprBuilder& exprBuilder) noexcept
{
    assert(nbInputs == 2 || nbInputs == 3);
    DimsExprs out{};
    out.nbDims = 4;
    out.d[0] = inputs[0].d[0]; // N_agents/B
    out.d[1] = exprBuilder.operation(DimensionOperation::kPROD, *inputs[0].d[5], *exprBuilder.constant(mParams.nxZ));
    out.d[2] = exprBuilder.constant(mParams.nxY);
    out.d[3] = exprBuilder.constant(mParams.nxX);
    return out;
}

bool BEVPoolPlugin::supportsFormatCombination(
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
        return (inOut[pos].type == DataType::kFLOAT || inOut[pos].type == DataType::kINT32 || inOut[pos].type == DataType::kBOOL)
            && inOut[pos].format == TensorFormat::kLINEAR;
    }
    return inOut[pos].type == inOut[0].type && inOut[pos].format == TensorFormat::kLINEAR;
}

void BEVPoolPlugin::configurePlugin(
    DynamicPluginTensorDesc const* in, int32_t nbInputs, DynamicPluginTensorDesc const*, int32_t) noexcept
{
    if (nbInputs != 2 && nbInputs != 3)
    {
        std::cerr << "[BEVPoolDynamicTRT] expected lifted_features, geom_feats, optional agent_mask." << std::endl;
        return;
    }
    auto const& x = in[0].desc.dims;
    auto const& g = in[1].desc.dims;
    if (x.nbDims != 6 || g.nbDims != 6 || g.d[5] != 3)
    {
        std::cerr << "[BEVPoolDynamicTRT] expected features [N,num_cams,D,H,W,C] and geom [N,num_cams,D,H,W,3]." << std::endl;
    }
}

size_t BEVPoolPlugin::getWorkspaceSize(PluginTensorDesc const*, int32_t, PluginTensorDesc const*, int32_t) const noexcept
{
    return 0;
}

int32_t BEVPoolPlugin::enqueue(
    PluginTensorDesc const* inputDesc, PluginTensorDesc const*, void const* const* inputs, void* const* outputs,
    void*, cudaStream_t stream) noexcept
{
    auto const& d = inputDesc[0].dims;
    int32_t B = d.d[0];
    int32_t N = d.d[1];
    int32_t D = d.d[2];
    int32_t H = d.d[3];
    int32_t W = d.d[4];
    int32_t C = d.d[5];
    bool hasMask = mParams.hasAgentMask != 0;
    launchBEVPool(
        inputs[0], inputs[1], hasMask ? inputs[2] : nullptr, outputs[0], B, N, D, H, W, C, mParams.nxX,
        mParams.nxY, mParams.nxZ, mParams.dxX, mParams.dxY, mParams.dxZ, mParams.bxX, mParams.bxY, mParams.bxZ,
        hasMask, inputDesc[0].type, inputDesc[1].type, hasMask ? inputDesc[2].type : DataType::kFLOAT, stream);
    return 0;
}

size_t BEVPoolPlugin::getSerializationSize() const noexcept { return sizeof(BEVPoolParams); }

void BEVPoolPlugin::serialize(void* buffer) const noexcept
{
    char* d = static_cast<char*>(buffer);
    writeToBuffer<BEVPoolParams>(d, mParams);
}

void BEVPoolPlugin::destroy() noexcept { delete this; }
void BEVPoolPlugin::setPluginNamespace(char const* pluginNamespace) noexcept { mNamespace = pluginNamespace ? pluginNamespace : ""; }
char const* BEVPoolPlugin::getPluginNamespace() const noexcept { return mNamespace.c_str(); }
char const* BEVPoolPlugin::getPluginType() const noexcept { return kName; }
char const* BEVPoolPlugin::getPluginVersion() const noexcept { return kPluginVersion; }
DataType BEVPoolPlugin::getOutputDataType(int32_t, DataType const* inputTypes, int32_t) const noexcept { return inputTypes[0]; }
void BEVPoolPlugin::attachToContext(cudnnContext*, cublasContext*, IGpuAllocator*) noexcept {}
void BEVPoolPlugin::detachFromContext() noexcept {}
int32_t BEVPoolPlugin::initialize() noexcept { return 0; }
void BEVPoolPlugin::terminate() noexcept {}

BEVPoolPluginCreator::BEVPoolPluginCreator()
{
    mFields.emplace_back(PluginField{"nx_x", nullptr, PluginFieldType::kINT32, 1});
    mFields.emplace_back(PluginField{"nx_y", nullptr, PluginFieldType::kINT32, 1});
    mFields.emplace_back(PluginField{"nx_z", nullptr, PluginFieldType::kINT32, 1});
    mFields.emplace_back(PluginField{"dx_x", nullptr, PluginFieldType::kFLOAT32, 1});
    mFields.emplace_back(PluginField{"dx_y", nullptr, PluginFieldType::kFLOAT32, 1});
    mFields.emplace_back(PluginField{"dx_z", nullptr, PluginFieldType::kFLOAT32, 1});
    mFields.emplace_back(PluginField{"bx_x", nullptr, PluginFieldType::kFLOAT32, 1});
    mFields.emplace_back(PluginField{"bx_y", nullptr, PluginFieldType::kFLOAT32, 1});
    mFields.emplace_back(PluginField{"bx_z", nullptr, PluginFieldType::kFLOAT32, 1});
    mFields.emplace_back(PluginField{"has_agent_mask", nullptr, PluginFieldType::kINT32, 1});
    mFC.nbFields = static_cast<int32_t>(mFields.size());
    mFC.fields = mFields.data();
}

char const* BEVPoolPluginCreator::getPluginName() const noexcept { return kName; }
char const* BEVPoolPluginCreator::getPluginVersion() const noexcept { return kPluginVersion; }
PluginFieldCollection const* BEVPoolPluginCreator::getFieldNames() noexcept { return &mFC; }

IPluginV2* BEVPoolPluginCreator::createPlugin(char const*, PluginFieldCollection const* fc) noexcept
{
    PluginFieldReader reader(fc);
    BEVPoolParams p{};
    p.nxX = reader.get<int32_t>("nx_x", 0);
    p.nxY = reader.get<int32_t>("nx_y", 0);
    p.nxZ = reader.get<int32_t>("nx_z", 1);
    p.dxX = reader.get<float>("dx_x", 1.0F);
    p.dxY = reader.get<float>("dx_y", 1.0F);
    p.dxZ = reader.get<float>("dx_z", 1.0F);
    p.bxX = reader.get<float>("bx_x", 0.0F);
    p.bxY = reader.get<float>("bx_y", 0.0F);
    p.bxZ = reader.get<float>("bx_z", 0.0F);
    p.hasAgentMask = reader.get<int32_t>("has_agent_mask", 0);
    auto* plugin = new BEVPoolPlugin(p);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

IPluginV2* BEVPoolPluginCreator::deserializePlugin(char const*, void const* serialData, size_t serialLength) noexcept
{
    auto* plugin = new BEVPoolPlugin(serialData, serialLength);
    plugin->setPluginNamespace(mNamespace.c_str());
    return plugin;
}

void BEVPoolPluginCreator::setPluginNamespace(char const* pluginNamespace) noexcept { mNamespace = pluginNamespace ? pluginNamespace : ""; }
char const* BEVPoolPluginCreator::getPluginNamespace() const noexcept { return mNamespace.c_str(); }

} // namespace heal_trt
