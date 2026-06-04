#!/usr/bin/env python3
"""Export HEAL/Pyramid camera model to a true dynamic-agent plugin ONNX graph.

Example:
CUDA_VISIBLE_DEVICES=7 python export_dynamic_onnx.py \
  --config /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/config.yaml \
  --checkpoint /home/lixingfeng/UniAD_examine/HEAL/ckpts/camera/pyramid/backup_pth/net_epoch_bestval_at21.pth \
  --out original_heal_dynamic_plugin.onnx \
  --device cuda:0 \
  --example-npz deploy_inputs_dynamic_val/frame_000000.npz
"""

import argparse
import json
import re
import sys
from pathlib import Path
from types import MethodType

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


TRT_DIR = Path(__file__).resolve().parent
HEAL_ROOT = TRT_DIR.parents[1]
PYRAMID_DIR = HEAL_ROOT / "prune_model" / "pyramid"
PLUGIN_VERSION = "2"
PLUGIN_NAMESPACE = ""
PLUGIN_EXPORT_DOMAIN = "com.heal.dynamic"
PLUGIN_OPS = ("BEVWarpDynamicTRT", "BEVPoolDynamicTRT", "Inverse3x3TRT", "SE3InverseTRT")

for path in (TRT_DIR, HEAL_ROOT, PYRAMID_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from common import create_heal_model, load_hypes  # noqa: E402
except Exception as exc:  # pragma: no cover
    create_heal_model = None
    load_hypes = None
    _COMMON_IMPORT_ERROR = exc
else:
    _COMMON_IMPORT_ERROR = None


def _plugin_op(op_type):
    return "{}::{}".format(PLUGIN_EXPORT_DOMAIN, op_type)


class HealInverse3x3Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor, eps=1.0e-8, debug=0):
        del ctx, eps, debug
        out = torch.linalg.inv(input_tensor.float())
        return out.to(dtype=input_tensor.dtype)

    @staticmethod
    def symbolic(g, input_tensor, eps=1.0e-8, debug=0):
        return g.op(
            _plugin_op("Inverse3x3TRT"),
            input_tensor,
            eps_f=float(eps),
            debug_i=int(debug),
            plugin_version_s=PLUGIN_VERSION,
            plugin_namespace_s=PLUGIN_NAMESPACE,
        )


class HealSE3InverseFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input_tensor, debug=0):
        del ctx, debug
        work = input_tensor.float()
        out = torch.zeros_like(work)
        r = work[..., :3, :3]
        t = work[..., :3, 3:4]
        rt = r.transpose(-1, -2)
        out[..., :3, :3] = rt
        out[..., :3, 3:4] = -rt.matmul(t)
        out[..., 3, 3] = 1
        return out.to(dtype=input_tensor.dtype)

    @staticmethod
    def symbolic(g, input_tensor, debug=0):
        return g.op(
            _plugin_op("SE3InverseTRT"),
            input_tensor,
            debug_i=int(debug),
            plugin_version_s=PLUGIN_VERSION,
            plugin_namespace_s=PLUGIN_NAMESPACE,
        )


def _bev_pool_reference_dynamic(
    lifted_features,
    geom_feats,
    nx_x,
    nx_y,
    nx_z,
    dx_x,
    dx_y,
    dx_z,
    bx_x,
    bx_y,
    bx_z,
):
    bsz, num_cams, depth, height, width, channels = lifted_features.shape
    nprime = bsz * num_cams * depth * height * width
    x = lifted_features.reshape(nprime, channels)
    device = lifted_features.device
    dx = torch.tensor([dx_x, dx_y, dx_z], device=device, dtype=torch.float32)
    bx = torch.tensor([bx_x, bx_y, bx_z], device=device, dtype=torch.float32)
    geom = torch.floor((geom_feats.float() - (bx - dx * 0.5)) / dx).long().view(nprime, 3)
    batch_ix = torch.arange(bsz, device=device, dtype=torch.long)
    batch_ix = batch_ix.repeat_interleave(nprime // bsz)
    kept = (
        (geom[:, 0] >= 0)
        & (geom[:, 0] < int(nx_x))
        & (geom[:, 1] >= 0)
        & (geom[:, 1] < int(nx_y))
        & (geom[:, 2] >= 0)
        & (geom[:, 2] < int(nx_z))
    )
    pooled = x.new_zeros((bsz * int(nx_z) * int(nx_y) * int(nx_x), channels))
    geom = geom[kept]
    x = x[kept]
    batch_ix = batch_ix[kept]
    linear_idx = (
        batch_ix * (int(nx_z) * int(nx_y) * int(nx_x))
        + geom[:, 2] * (int(nx_y) * int(nx_x))
        + geom[:, 1] * int(nx_x)
        + geom[:, 0]
    )
    pooled.index_add_(0, linear_idx, x)
    pooled = pooled.view(bsz, int(nx_z), int(nx_y), int(nx_x), channels)
    pooled = pooled.permute(0, 4, 1, 2, 3).contiguous()
    return torch.cat(pooled.unbind(dim=2), 1)


def make_dynamic_bev_pool_fn(nx_x, nx_y, nx_z, dx_x, dx_y, dx_z, bx_x, bx_y, bx_z):
    class _HealBEVPoolDynamicFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, lifted_features, geom_feats):
            del ctx
            if torch.onnx.is_in_onnx_export():
                return lifted_features.new_zeros(
                    (lifted_features.shape[0], lifted_features.shape[-1] * int(nx_z), int(nx_y), int(nx_x))
                )
            return _bev_pool_reference_dynamic(
                lifted_features,
                geom_feats,
                nx_x,
                nx_y,
                nx_z,
                dx_x,
                dx_y,
                dx_z,
                bx_x,
                bx_y,
                bx_z,
            )

        @staticmethod
        def symbolic(g, lifted_features, geom_feats):
            return g.op(
                _plugin_op("BEVPoolDynamicTRT"),
                lifted_features,
                geom_feats,
                nx_x_i=int(nx_x),
                nx_y_i=int(nx_y),
                nx_z_i=int(nx_z),
                dx_x_f=float(dx_x),
                dx_y_f=float(dx_y),
                dx_z_f=float(dx_z),
                bx_x_f=float(bx_x),
                bx_y_f=float(bx_y),
                bx_z_f=float(bx_z),
                has_agent_mask_i=0,
                plugin_version_s=PLUGIN_VERSION,
                plugin_namespace_s=PLUGIN_NAMESPACE,
            )

    return _HealBEVPoolDynamicFn


def make_dynamic_bev_warp_fn(height, width, align_corners=False):
    height = int(height)
    width = int(width)
    align_corners = bool(align_corners)

    class _HealBEVWarpDynamicFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, feature, theta):
            del ctx
            if torch.onnx.is_in_onnx_export():
                return feature.new_zeros(feature.shape)
            grid = F.affine_grid(
                theta.float(),
                [feature.shape[0], feature.shape[1], height, width],
                align_corners=align_corners,
            ).to(dtype=feature.dtype, device=feature.device)
            return F.grid_sample(
                feature,
                grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=align_corners,
            )

        @staticmethod
        def symbolic(g, feature, theta):
            return g.op(
                _plugin_op("BEVWarpDynamicTRT"),
                feature,
                theta,
                align_corners_i=1 if align_corners else 0,
                has_agent_mask_i=0,
                mode_s="bilinear",
                padding_mode_s="zeros",
                height_i=height,
                width_i=width,
                plugin_version_s=PLUGIN_VERSION,
                plugin_namespace_s=PLUGIN_NAMESPACE,
            )

    return _HealBEVWarpDynamicFn


def _as_list3(value, default):
    if value is None:
        return list(default)
    if torch.is_tensor(value):
        value = value.detach().cpu().flatten().tolist()
    return [float(v) for v in value[:3]]


def _as_int_list3(value, default):
    return [int(round(v)) for v in _as_list3(value, default)]


def _module_has_lss_layout(module):
    return all(hasattr(module, name) for name in ("frustum", "dx", "bx", "nx")) and hasattr(module, "voxel_pooling")


def _dynamic_get_geometry(self, rots, trans, intrins, post_rots, post_trans):
    bsz, num_cams, _ = trans.shape
    frustum = self.frustum.to(device=trans.device, dtype=trans.dtype)
    points = frustum - post_trans.view(bsz, num_cams, 1, 1, 1, 3)
    post_inv = HealInverse3x3Fn.apply(post_rots, 1.0e-8, 0)
    points = post_inv.view(bsz, num_cams, 1, 1, 1, 3, 3).matmul(points.unsqueeze(-1))
    points = torch.cat((points[..., :2, :] * points[..., 2:3, :], points[..., 2:3, :]), 5)
    intr_inv = HealInverse3x3Fn.apply(intrins, 1.0e-8, 0)
    combine = rots.matmul(intr_inv)
    points = combine.view(bsz, num_cams, 1, 1, 1, 3, 3).matmul(points).squeeze(-1)
    points = points + trans.view(bsz, num_cams, 1, 1, 1, 3)
    return points


def _dynamic_get_cam_feats(self, imgs):
    bsz = imgs.shape[0]
    num_cams = imgs.shape[1]
    channels = imgs.shape[2]
    image_h = imgs.shape[3]
    image_w = imgs.shape[4]
    flat = imgs.reshape(-1, channels, image_h, image_w)
    depth_items, feat = self.camencode(flat)
    feat_h = feat.shape[-2]
    feat_w = feat.shape[-1]
    feat = feat.reshape(bsz, num_cams, self.camC, self.D, feat_h, feat_w)
    return feat.permute(0, 1, 3, 4, 5, 2), depth_items


def _dynamic_voxel_pooling(self, geom_feats, x):
    nx_x, nx_y, nx_z = _as_int_list3(getattr(self, "nx", None), [1, 1, 1])
    dx_x, dx_y, dx_z = _as_list3(getattr(self, "dx", None), [1.0, 1.0, 1.0])
    bx_x, bx_y, bx_z = _as_list3(getattr(self, "bx", None), [0.0, 0.0, 0.0])
    params_key = (nx_x, nx_y, nx_z, dx_x, dx_y, dx_z, bx_x, bx_y, bx_z)
    if getattr(self, "_heal_dynamic_bevpool_params_key", None) != params_key:
        self._heal_dynamic_bevpool_fn = make_dynamic_bev_pool_fn(*params_key)
        self._heal_dynamic_bevpool_params_key = params_key
    return self._heal_dynamic_bevpool_fn.apply(x, geom_feats)


def install_plugin_patches(model):
    patched = []
    for name, module in model.named_modules():
        if not _module_has_lss_layout(module):
            continue
        module.get_geometry = MethodType(_dynamic_get_geometry, module)
        module.get_cam_feats = MethodType(_dynamic_get_cam_feats, module)
        module.voxel_pooling = MethodType(_dynamic_voxel_pooling, module)
        patched.append(name)
    if not patched:
        raise RuntimeError("No LSS-style module with frustum/dx/bx/nx/voxel_pooling was found.")
    return patched


def _first_camera_modality_name(model):
    for modality_name in getattr(model, "modality_name_list", []):
        if getattr(model, "sensor_type_dict", {}).get(modality_name) == "camera":
            return modality_name
    for name in getattr(model, "modality_name_list", []):
        if hasattr(model, "encoder_{}".format(name)):
            return name
    raise RuntimeError("Cannot find a camera modality on the HEAL model.")


def static_center_crop_2d(x, target_h, target_w, src_h, src_w):
    target_h = int(target_h)
    target_w = int(target_w)
    src_h = int(src_h)
    src_w = int(src_w)
    top = (src_h - target_h) // 2
    left = (src_w - target_w) // 2
    return x[..., top:top + target_h, left:left + target_w]


def _record_crop_params(model, modality_name, example_inputs):
    crop_params = {}
    aligner = getattr(model, "aligner_{}".format(modality_name), None)
    if aligner is None:
        return crop_params

    def hook(_, __, output):
        feature = output.get("spatial_features_2d") if isinstance(output, dict) else output
        if not torch.is_tensor(feature) or feature.dim() < 4:
            return
        src_h = int(feature.shape[-2])
        src_w = int(feature.shape[-1])
        ratio_h = float(getattr(model, "crop_ratio_H_{}".format(modality_name)))
        ratio_w = float(getattr(model, "crop_ratio_W_{}".format(modality_name)))
        crop_params[modality_name] = {
            "src_h": src_h,
            "src_w": src_w,
            "target_h": int(src_h * ratio_h),
            "target_w": int(src_w * ratio_w),
        }

    handle = aligner.register_forward_hook(hook)
    try:
        wrapper = DynamicAgentExportWrapper(model, modality_name, crop_params={}, insert_se3_inverse=False).eval()
        with torch.no_grad():
            wrapper(*example_inputs)
    finally:
        handle.remove()
    if modality_name not in crop_params:
        print("[export][warning] failed to record crop params for {}; crop will be skipped.".format(modality_name))
    return crop_params


def _resnet_modified_static_3(resnet, spatial_features):
    if int(getattr(resnet, "layernum", 0)) != 3:
        raise RuntimeError(
            "Dynamic plugin export expects a fixed 3-scale pyramid resnet, got layernum={}.".format(
                getattr(resnet, "layernum", None)
            )
        )
    feat0 = resnet.layer0(spatial_features)
    feat1 = resnet.layer1(feat0)
    feat2 = resnet.layer2(feat1)
    return feat0, feat1, feat2


def _decode_multiscale_feature_static_3(backbone, feat0, feat1, feat2):
    if int(getattr(backbone, "num_levels", 0)) != 3:
        raise RuntimeError("Dynamic plugin export expects backbone.num_levels == 3.")
    if len(backbone.deblocks) > 0:
        up0 = backbone.deblocks[0](feat0)
        up1 = backbone.deblocks[1](feat1)
        up2 = backbone.deblocks[2](feat2)
    else:
        up0, up1, up2 = feat0, feat1, feat2
    decoded = torch.cat((up0, up1, up2), dim=1)
    if len(backbone.deblocks) > int(backbone.num_levels):
        decoded = backbone.deblocks[-1](decoded)
    return decoded


def _dynamic_bev_warp(src, matrix, align_corners=False):
    height = int(src.shape[-2])
    width = int(src.shape[-1])
    key = (height, width, bool(align_corners))
    cache = getattr(_dynamic_bev_warp, "_fn_cache", {})
    if key not in cache:
        cache[key] = make_dynamic_bev_warp_fn(height, width, bool(align_corners))
        _dynamic_bev_warp._fn_cache = cache
    return cache[key].apply(src, matrix)


def _weighted_fuse_dynamic_agents(feature, score, affine_matrix, align_corners):
    theta_ego_from_all = affine_matrix[0, 0, :, :, :]
    feature_in_ego = _dynamic_bev_warp(feature, theta_ego_from_all, align_corners)
    score_in_ego = _dynamic_bev_warp(score, theta_ego_from_all, align_corners)
    score_in_ego = torch.where(score_in_ego == 0, torch.full_like(score_in_ego, -1.0e20), score_in_ego)
    score_in_ego = torch.softmax(score_in_ego, dim=0)
    return torch.sum(feature_in_ego * score_in_ego, dim=0, keepdim=True)


def _normalize_pairwise(pairwise_t_matrix, H, W, fake_voxel_size):
    matrix = pairwise_t_matrix[:, :, :, [0, 1], :][:, :, :, :, [0, 1, 3]]
    row0 = torch.stack(
        (
            matrix[..., 0, 0],
            matrix[..., 0, 1] * float(H) / float(W),
            matrix[..., 0, 2] / (float(fake_voxel_size) * float(W)) * 2,
        ),
        dim=-1,
    )
    row1 = torch.stack(
        (
            matrix[..., 1, 0] * float(W) / float(H),
            matrix[..., 1, 1],
            matrix[..., 1, 2] / (float(fake_voxel_size) * float(H)) * 2,
        ),
        dim=-1,
    )
    return torch.stack((row0, row1), dim=-2)


class DynamicAgentExportWrapper(nn.Module):
    image_arg_names = ("imgs", "rots", "trans", "intrins", "post_rots", "post_trans")

    def __init__(self, model, modality_name=None, crop_params=None, insert_se3_inverse=True):
        super().__init__()
        self.model = model
        self.modality_name = modality_name or _first_camera_modality_name(model)
        self.crop_params = crop_params or {}
        self.insert_se3_inverse = bool(insert_se3_inverse)

    def _encoder(self):
        return getattr(self.model, "encoder_{}".format(self.modality_name))

    def _backbone(self):
        return getattr(self.model, "backbone_{}".format(self.modality_name))

    def _aligner(self):
        return getattr(self.model, "aligner_{}".format(self.modality_name))

    def _forward_lss(self, imgs, rots, trans, intrins, post_rots, post_trans):
        data_dict = {
            "inputs_{}".format(self.modality_name): {
                "imgs": imgs,
                "rots": rots,
                "trans": trans,
                "intrins": intrins,
                "post_rots": post_rots,
                "post_trans": post_trans,
            }
        }
        return self._encoder()(data_dict, self.modality_name)

    def _bev_backbone(self, spatial_features):
        return self._backbone()({"spatial_features": spatial_features})["spatial_features_2d"]

    def _center_crop(self, feature):
        if getattr(self.model, "sensor_type_dict", {}).get(self.modality_name) != "camera":
            return feature
        crop = self.crop_params.get(self.modality_name)
        if not crop:
            return feature
        return static_center_crop_2d(feature, crop["target_h"], crop["target_w"], crop["src_h"], crop["src_w"])

    def _pyramid_forward_dynamic(self, spatial_features, affine_matrix):
        pyramid = self.model.pyramid_backbone
        feat0, feat1, feat2 = _resnet_modified_static_3(pyramid.resnet, spatial_features)
        occ0 = pyramid.single_head_0(feat0)
        occ1 = pyramid.single_head_1(feat1)
        occ2 = pyramid.single_head_2(feat2)
        align_corners = bool(getattr(pyramid, "align_corners", False))
        fused0 = _weighted_fuse_dynamic_agents(feat0, torch.sigmoid(occ0) + 1.0e-4, affine_matrix, align_corners)
        fused1 = _weighted_fuse_dynamic_agents(feat1, torch.sigmoid(occ1) + 1.0e-4, affine_matrix, align_corners)
        fused2 = _weighted_fuse_dynamic_agents(feat2, torch.sigmoid(occ2) + 1.0e-4, affine_matrix, align_corners)
        fused_feature = _decode_multiscale_feature_static_3(pyramid, fused0, fused1, fused2)
        return fused_feature, occ0, occ1, occ2

    def forward(self, imgs, rots, trans, intrins, post_rots, post_trans, pairwise_t_matrix):
        feature = self._forward_lss(imgs, rots, trans, intrins, post_rots, post_trans)
        feature = self._bev_backbone(feature)
        feature = self._aligner()(feature)
        feature = self._center_crop(feature)
        if bool(getattr(self.model, "compress", False)):
            feature = self.model.compressor(feature)

        if self.insert_se3_inverse:
            pairwise_t_matrix = HealSE3InverseFn.apply(HealSE3InverseFn.apply(pairwise_t_matrix, 0), 0)
        affine_matrix = _normalize_pairwise(
            pairwise_t_matrix,
            float(self.model.H),
            float(self.model.W),
            float(self.model.fake_voxel_size),
        )
        fused_feature, occ0, occ1, occ2 = self._pyramid_forward_dynamic(feature, affine_matrix)
        if bool(getattr(self.model, "shrink_flag", False)):
            fused_feature = self.model.shrink_conv(fused_feature)
        cls_preds = self.model.cls_head(fused_feature)
        reg_preds = self.model.reg_head(fused_feature)
        dir_preds = self.model.dir_head(fused_feature)
        return cls_preds, reg_preds, dir_preds, occ0, occ1, occ2


def _load_checkpoint_object(path, device):
    return torch.load(str(path), map_location=device)


def move_plain_tensor_attrs(model, device):
    def move(value):
        if torch.is_tensor(value):
            return value.to(device), True
        if isinstance(value, tuple):
            changed = False
            out = []
            for item in value:
                moved, did = move(item)
                changed = changed or did
                out.append(moved)
            return tuple(out), changed
        if isinstance(value, list):
            changed = False
            out = []
            for item in value:
                moved, did = move(item)
                changed = changed or did
                out.append(moved)
            return out, changed
        if isinstance(value, dict):
            changed = False
            out = {}
            for key, item in value.items():
                moved, did = move(item)
                changed = changed or did
                out[key] = moved
            return out, changed
        return value, False

    for _, module in model.named_modules():
        skip = set(getattr(module, "_parameters", {})) | set(getattr(module, "_buffers", {})) | set(getattr(module, "_modules", {}))
        for attr_name, value in list(module.__dict__.items()):
            if attr_name.startswith("_") or attr_name in skip:
                continue
            moved, changed = move(value)
            if changed:
                setattr(module, attr_name, moved)


def load_model_and_hypes(checkpoint, config, device):
    obj = _load_checkpoint_object(checkpoint, device)
    if isinstance(obj, dict) and "model" in obj and isinstance(obj["model"], nn.Module):
        model = obj["model"].to(device).eval()
        move_plain_tensor_attrs(model, device)
        return model, obj.get("hypes")
    if isinstance(obj, nn.Module):
        model = obj.to(device).eval()
        move_plain_tensor_attrs(model, device)
        return model, None
    if _COMMON_IMPORT_ERROR is not None:
        raise RuntimeError("Cannot import HEAL pyramid common.py: {}".format(_COMMON_IMPORT_ERROR))
    if config is None:
        raise RuntimeError("Checkpoint does not contain a pickled model. Please pass --config.")
    hypes = load_hypes(config)
    model = create_heal_model(hypes, device, checkpoint_path=str(checkpoint))
    move_plain_tensor_attrs(model, device)
    return model, hypes


def _npz_tensor(npz, key, device):
    if key not in npz:
        raise KeyError("example npz is missing required key '{}'".format(key))
    return torch.from_numpy(np.asarray(npz[key])).to(device=device, dtype=torch.float32)


def _matrix_from_npz(npz, key, inverse_key, device):
    if key in npz:
        return _npz_tensor(npz, key, device)
    if inverse_key not in npz:
        raise KeyError("example npz must contain '{}' or '{}'".format(key, inverse_key))
    inv = np.asarray(npz[inverse_key]).astype(np.float32)
    matrix = np.linalg.inv(inv.reshape(-1, inv.shape[-2], inv.shape[-1])).reshape(inv.shape)
    return torch.from_numpy(matrix).to(device=device, dtype=torch.float32)


def load_example_inputs(example_npz, device, require_num_agents=0):
    example_npz = Path(example_npz)
    if not example_npz.is_file():
        raise FileNotFoundError("example npz not found: {}".format(example_npz))
    with np.load(str(example_npz)) as data:
        npz = {key: data[key] for key in data.files}
    imgs = _npz_tensor(npz, "imgs", device)
    total_agents = int(imgs.shape[0])
    if require_num_agents and total_agents != int(require_num_agents):
        raise RuntimeError(
            "--require-num-agents {} was set, but example has N={} in {}".format(
                require_num_agents, total_agents, example_npz
            )
        )
    rots = _npz_tensor(npz, "rots", device)
    trans = _npz_tensor(npz, "trans", device)
    intrins = _matrix_from_npz(npz, "intrins", "intrins_inv", device)
    post_rots = _matrix_from_npz(npz, "post_rots", "post_rots_inv", device)
    post_trans = _npz_tensor(npz, "post_trans", device)
    pairwise = _npz_tensor(npz, "pairwise_t_matrix", device)
    if pairwise.dim() == 5 and pairwise.shape[0] == 1 and pairwise.shape[1] >= total_agents and pairwise.shape[2] >= total_agents:
        pairwise = pairwise[:, :total_agents, :total_agents, :, :]
    if pairwise.shape[:3] != (1, total_agents, total_agents) or tuple(pairwise.shape[-2:]) != (4, 4):
        raise RuntimeError("pairwise_t_matrix must be [1,N,N,4,4], got {}".format(list(pairwise.shape)))
    return (imgs, rots, trans, intrins, post_rots, post_trans, pairwise)


def _npz_num_agents(path):
    try:
        with np.load(str(path)) as data:
            if "imgs" not in data:
                return None
            return int(data["imgs"].shape[0])
    except Exception:
        return None


def resolve_example_npz(path, prefer_num_agents=2, require_num_agents=0):
    path = Path(path)
    if require_num_agents or not prefer_num_agents:
        return path
    current_n = _npz_num_agents(path)
    if current_n == int(prefer_num_agents):
        return path
    for candidate in sorted(path.parent.glob("*.npz")):
        if _npz_num_agents(candidate) == int(prefer_num_agents):
            print(
                "[export] example {} has N={}; using preferred {}-agent example instead: {}".format(
                    path,
                    current_n,
                    int(prefer_num_agents),
                    candidate,
                )
            )
            return candidate
    print(
        "[export][warning] preferred {}-agent example not found under {}; using {} with N={}.".format(
            int(prefer_num_agents),
            path.parent,
            path,
            current_n,
        )
    )
    return path


def _input_dynamic_axes():
    return {
        "imgs": {0: "num_agents"},
        "rots": {0: "num_agents"},
        "trans": {0: "num_agents"},
        "intrins": {0: "num_agents"},
        "post_rots": {0: "num_agents"},
        "post_trans": {0: "num_agents"},
        "pairwise_t_matrix": {1: "num_agents", 2: "num_agents"},
        "occ_single_0": {0: "num_agents"},
        "occ_single_1": {0: "num_agents"},
        "occ_single_2": {0: "num_agents"},
    }


def _scan_exported_onnx(path):
    import onnx

    model = onnx.load(str(path))
    forbidden_patterns = ("aten::", "org.pytorch", "GridSample", "AffineGrid", "linalg_inv", "inverse", "Sequence", "Loop")
    hits = []
    for node in model.graph.node:
        label = "{}::{}".format(node.domain or "", node.op_type)
        if any(pattern.lower() in label.lower() for pattern in forbidden_patterns):
            if node.op_type not in PLUGIN_OPS:
                hits.append({"name": node.name, "domain": node.domain, "op_type": node.op_type})
    return hits


def _normalize_plugin_domains_for_trt(path):
    import onnx

    model = onnx.load(str(path))
    changed = False
    for node in model.graph.node:
        if node.domain == PLUGIN_EXPORT_DOMAIN and node.op_type in PLUGIN_OPS:
            node.domain = ""
            changed = True
    if changed:
        kept = [opset for opset in model.opset_import if opset.domain != PLUGIN_EXPORT_DOMAIN]
        del model.opset_import[:]
        model.opset_import.extend(kept)
        onnx.save(model, str(path))
    return changed


def _safe_jit_pass(pass_fn, pass_name):
    def _wrapped(*args, **kwargs):
        try:
            return pass_fn(*args, **kwargs)
        except Exception as exc:
            message = str(exc)
            known_exporter_bug = (
                "Argument passed to at() was not in the map" in message
                or "INTERNAL ASSERT FAILED" in message
            )
            if not known_exporter_bug:
                raise
            print("[export][warning] skipped {} due to PyTorch exporter bug: {}".format(pass_name, exc))
            return None

    return _wrapped


def _diagnose_onnx_graph(wrapper, example_inputs, input_names, output_names, dynamic_axes, args, out_path):
    try:
        from torch.onnx import utils as onnx_utils

        graph, _, _ = onnx_utils._model_to_graph(
            wrapper,
            example_inputs,
            verbose=False,
            input_names=input_names,
            output_names=output_names,
            operator_export_type=torch.onnx.OperatorExportTypes.ONNX,
            do_constant_folding=True,
            fixed_batch_size=False,
            training=torch.onnx.TrainingMode.EVAL,
            dynamic_axes=dynamic_axes,
        )
    except Exception as exc:
        print("[export][diagnose] failed to build diagnostic graph:", repr(exc))
        return
    kinds = {}
    suspicious = []
    for node in graph.nodes():
        kind = node.kind()
        kinds[kind] = kinds.get(kind, 0) + 1
        if not (
            kind.startswith("onnx::")
            or kind.startswith("prim::")
            or kind.startswith("aten::")
            or kind.startswith("{}::".format(PLUGIN_EXPORT_DOMAIN))
        ):
            suspicious.append(kind)
    diag = {
        "error_context": "torch.onnx.export failed before writing ONNX",
        "op_kinds": dict(sorted(kinds.items())),
        "suspicious_kinds": sorted(set(suspicious)),
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": dynamic_axes,
        "opset": int(args.opset),
    }
    diag_path = out_path.with_suffix(".jit_graph_diagnose.json")
    diag_path.write_text(json.dumps(diag, indent=2, ensure_ascii=False))
    txt_path = out_path.with_suffix(".jit_graph.txt")
    txt_path.write_text(str(graph))
    print("[export][diagnose] graph summary:", diag_path)
    print("[export][diagnose] graph text:", txt_path)
    if suspicious:
        print("[export][diagnose] suspicious node kinds:", sorted(set(suspicious)))


def _run_torch_onnx_export(
    wrapper,
    example_inputs,
    out_path,
    args,
    input_names,
    output_names,
    dynamic_axes,
    do_constant_folding,
):
    torch.onnx.export(
        wrapper,
        example_inputs,
        str(out_path),
        opset_version=args.opset,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes,
        do_constant_folding=bool(do_constant_folding),
        custom_opsets={PLUGIN_EXPORT_DOMAIN: 1},
    )


def export_dynamic(args):
    device = torch.device(args.device if args.device else ("cuda:0" if torch.cuda.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.set_device(0 if device.index is None else device.index)
    model, _ = load_model_and_hypes(Path(args.checkpoint), args.config, device)
    patched_lss = install_plugin_patches(model)
    modality_name = args.modality or _first_camera_modality_name(model)
    example_npz = resolve_example_npz(
        args.example_npz,
        prefer_num_agents=args.prefer_num_agents,
        require_num_agents=args.require_num_agents,
    )
    example_inputs = load_example_inputs(example_npz, device, require_num_agents=args.require_num_agents)
    crop_params = _record_crop_params(model, modality_name, example_inputs)
    wrapper = DynamicAgentExportWrapper(
        model,
        modality_name=modality_name,
        crop_params=crop_params,
        insert_se3_inverse=not args.no_insert_se3_plugin_node,
    ).to(device).eval()

    with torch.no_grad():
        outputs = wrapper(*example_inputs)
    input_names = ["imgs", "rots", "trans", "intrins", "post_rots", "post_trans", "pairwise_t_matrix"]
    output_names = ["cls_preds", "reg_preds", "dir_preds", "occ_single_0", "occ_single_1", "occ_single_2"]
    print("[export] patched LSS modules:", patched_lss)
    print("[export] modality:", modality_name)
    print("[export] requested example npz:", args.example_npz)
    print("[export] resolved example npz:", example_npz)
    print("[export] inputs:")
    for name, tensor in zip(input_names, example_inputs):
        print("  - {} {}".format(name, list(tensor.shape)))
    print("[export] outputs:")
    for name, tensor in zip(output_names, outputs):
        print("  - {} {}".format(name, list(tensor.shape)))

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    check_onnx_proto = getattr(torch._C, "_check_onnx_proto", None)
    jit_pass_peephole = getattr(torch._C, "_jit_pass_peephole", None)
    jit_pass_onnx_peephole = getattr(torch._C, "_jit_pass_onnx_peephole", None)
    if check_onnx_proto is not None:
        torch._C._check_onnx_proto = lambda proto: None
    if jit_pass_peephole is not None:
        torch._C._jit_pass_peephole = _safe_jit_pass(jit_pass_peephole, "_jit_pass_peephole")
    if jit_pass_onnx_peephole is not None:
        torch._C._jit_pass_onnx_peephole = _safe_jit_pass(jit_pass_onnx_peephole, "_jit_pass_onnx_peephole")
    used_constant_folding = True
    try:
        try:
            _run_torch_onnx_export(
                wrapper,
                example_inputs,
                out_path,
                args,
                input_names,
                output_names,
                _input_dynamic_axes(),
                True,
            )
        except Exception as first_exc:
            message = str(first_exc)
            retryable = "INTERNAL ASSERT FAILED" in message or "Argument passed to at() was not in the map" in message
            if not retryable:
                _diagnose_onnx_graph(
                    wrapper,
                    example_inputs,
                    input_names,
                    output_names,
                    _input_dynamic_axes(),
                    args,
                    out_path,
                )
                raise
            print("[export][warning] export failed with constant folding enabled: {}".format(first_exc))
            print("[export][warning] retrying with do_constant_folding=False")
            used_constant_folding = False
            try:
                _run_torch_onnx_export(
                    wrapper,
                    example_inputs,
                    out_path,
                    args,
                    input_names,
                    output_names,
                    _input_dynamic_axes(),
                    False,
                )
            except Exception:
                _diagnose_onnx_graph(
                    wrapper,
                    example_inputs,
                    input_names,
                    output_names,
                    _input_dynamic_axes(),
                    args,
                    out_path,
                )
                raise
    finally:
        if check_onnx_proto is not None:
            torch._C._check_onnx_proto = check_onnx_proto
        if jit_pass_peephole is not None:
            torch._C._jit_pass_peephole = jit_pass_peephole
        if jit_pass_onnx_peephole is not None:
            torch._C._jit_pass_onnx_peephole = jit_pass_onnx_peephole

    normalized_domains = _normalize_plugin_domains_for_trt(out_path)
    forbidden_hits = _scan_exported_onnx(out_path)
    if forbidden_hits:
        raise RuntimeError("Exported ONNX still contains forbidden ops: {}".format(forbidden_hits[:20]))

    meta = {
        "config": str(args.config) if args.config else None,
        "checkpoint": str(args.checkpoint),
        "onnx": str(out_path),
        "input_names": input_names,
        "output_names": output_names,
        "dynamic_axes": _input_dynamic_axes(),
        "example_npz": str(args.example_npz),
        "resolved_example_npz": str(example_npz),
        "opset": int(args.opset),
        "fixed_image_size": [int(example_inputs[0].shape[-2]), int(example_inputs[0].shape[-1])],
        "agent_profile": {"min": 1, "opt": 2, "max": 2},
        "modality": modality_name,
        "crop_params": crop_params,
        "patched_lss_modules": patched_lss,
        "plugin_ops": {name: {"version": PLUGIN_VERSION, "namespace": PLUGIN_NAMESPACE} for name in PLUGIN_OPS},
        "plugin_export_domain": PLUGIN_EXPORT_DOMAIN,
        "plugin_domains_normalized_for_trt": bool(normalized_domains),
        "do_constant_folding": bool(used_constant_folding),
        "note": "True dynamic-agent export: imgs first dimension and pairwise_t_matrix agent dimensions are dynamic N in [1,2].",
    }
    meta_path = out_path.with_suffix(".export_meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print("[export] saved:", out_path)
    print("[export] meta:", meta_path)


def parse_args():
    parser = argparse.ArgumentParser(description="Export HEAL/Pyramid dynamic-agent TensorRT plugin ONNX.")
    parser.add_argument("--config", default=None, help="HEAL yaml config.")
    parser.add_argument("--checkpoint", required=True, help="Original or pruned PyTorch checkpoint.")
    parser.add_argument("--out", default="heal_dynamic_plugin.onnx")
    parser.add_argument("--device", default=None)
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--example-npz", required=True, help="Dynamic deployment npz, preferably a 2-agent sample.")
    parser.add_argument("--require-num-agents", type=int, default=0, help="0 disables the example N check.")
    parser.add_argument(
        "--prefer-num-agents",
        type=int,
        default=2,
        help="If --require-num-agents is 0, prefer a sibling npz with this N for tracing. Use 0 to disable.",
    )
    parser.add_argument("--modality", default=None, help="Camera modality name, e.g. m2. Default: first camera modality.")
    parser.add_argument(
        "--no-insert-se3-plugin-node",
        action="store_true",
        help="Do not insert SE3InverseTRT(SE3InverseTRT(pairwise_t_matrix)) identity nodes.",
    )
    return parser.parse_args()


def main():
    export_dynamic(parse_args())


if __name__ == "__main__":
    main()
