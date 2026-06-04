#include "bev_pool_dynamic_plugin.h"
#include "bev_warp_dynamic_plugin.h"
#include "inverse3x3_plugin.h"
#include "se3_inverse_plugin.h"

#include <NvInferPlugin.h>

#include <array>
#include <cstdint>

namespace
{
static nvinfer1::PluginRegistrar<heal_trt::Inverse3x3PluginCreator> gInverse3x3PluginRegistrar{};
static nvinfer1::PluginRegistrar<heal_trt::SE3InversePluginCreator> gSE3InversePluginRegistrar{};
static nvinfer1::PluginRegistrar<heal_trt::BEVPoolPluginCreator> gBEVPoolPluginRegistrar{};
static nvinfer1::PluginRegistrar<heal_trt::BEVWarpPluginCreator> gBEVWarpPluginRegistrar{};

static heal_trt::Inverse3x3PluginCreator gInverse3x3Creator{};
static heal_trt::SE3InversePluginCreator gSE3InverseCreator{};
static heal_trt::BEVPoolPluginCreator gBEVPoolCreator{};
static heal_trt::BEVWarpPluginCreator gBEVWarpCreator{};
static std::array<nvinfer1::IPluginCreatorInterface*, 4> gPluginCreators{
    &gInverse3x3Creator,
    &gSE3InverseCreator,
    &gBEVPoolCreator,
    &gBEVWarpCreator,
};
static nvinfer1::ILoggerFinder* gLoggerFinder{nullptr};
} // namespace

extern "C" void setLoggerFinder(nvinfer1::ILoggerFinder* finder)
{
    gLoggerFinder = finder;
}

extern "C" nvinfer1::IPluginCreatorInterface* const* getCreators(int32_t& nbCreators)
{
    nbCreators = static_cast<int32_t>(gPluginCreators.size());
    return gPluginCreators.data();
}
