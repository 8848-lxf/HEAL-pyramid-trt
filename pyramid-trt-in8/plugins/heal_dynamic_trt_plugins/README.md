# HEAL Dynamic TensorRT Plugins

This plugin library is the isolated dynamic-agent variant used by
`prune_model/pyramid-trt`.

Creators:

- `Inverse3x3TRT`, version `2`, namespace `""`
- `SE3InverseTRT`, version `2`, namespace `""`
- `BEVPoolDynamicTRT`, version `2`, namespace `""`
- `BEVWarpDynamicTRT`, version `2`, namespace `""`

`BEVPoolDynamicTRT` expects lifted camera features `[N,num_cams,D,H,W,C]` and
geometry `[N,num_cams,D,H,W,3]`; the output first dimension inherits the runtime
agent count `N`.

`BEVWarpDynamicTRT` expects feature `[N,C,H,W]` and theta `[N,2,3]`; the output
shape inherits the input feature shape. It follows PyTorch bilinear
`affine_grid/grid_sample` semantics with `padding_mode=zeros`.

Build:

```bash
TRT_ROOT=/home/lixingfeng/UniAD_examine/TensorRT-10.9_x86_cu118 CUDA_ARCHS="89;90" ./build_plugins.sh
```

The shared library exports `getCreators` and `setLoggerFinder` for optional
TensorRT plan plugin serialization.
