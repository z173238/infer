import torch
import torch.nn as nn
from PIL import Image
import numpy as np
from pathlib import Path
import sys

from ..experiments.roma_outdoor import get_model


class MatchAnything_Model(nn.Module):
    def __init__(self, config, test_mode=False) -> None:
        super().__init__()
        self.config = config
        self.test_mode = test_mode
        self.resize_by_stretch = config['resize_by_stretch']
        self.norm_image = config['normalize_img']
        model_config = self.config['model']
        if not test_mode:
            self.model = get_model(pretrained_backbone=True, amp=model_config['amp'],
                                   coarse_backbone_type=model_config['coarse_backbone'],
                                   coarse_feat_dim=model_config['coarse_feat_dim'],
                                   medium_feat_dim=model_config['medium_feat_dim'],
                                   coarse_patch_size=model_config['coarse_patch_size'])  # Train mode
        else:
            self.model = get_model(pretrained_backbone=True, amp=model_config['amp'],
                                   coarse_backbone_type=model_config['coarse_backbone'],
                                   coarse_feat_dim=model_config['coarse_feat_dim'],
                                   medium_feat_dim=model_config['medium_feat_dim'],
                                   coarse_patch_size=model_config['coarse_patch_size'],
                                   coarse_resolution=self.config['test_time']['coarse_res'],
                                   symmetric=self.config['test_time']['symmetric'],
                                   upsample_preds=self.config['test_time']['upsample'],
                                   attenuate_cert=self.config['test_time']['attenutate_cert'])  # Test mode
            self.model.upsample_res = self.config['test_time']['upsample_res']
        self.model.sample_mode = self.config['sample']['method']
        self.model.sample_thresh = self.config['sample']['thresh']
        self._roma_cpu_amp_disabled = False


    def _disable_amp_for_cpu_if_needed(self, *tensors):
        """Force ROMA to float32 when the actual runtime tensors are on CPU."""
        needs_cpu_fallback = any(
            isinstance(t, torch.Tensor) and t.device.type == "cpu"
            for t in tensors
        )
        if not needs_cpu_fallback:
            return

        if getattr(self, "_roma_cpu_amp_disabled", False):
            return

        print("[ROMA CPU] CPU tensors detected. Disabling AMP/FP16 and converting ROMA model to float32.")
        self.model.float()
        for module in self.model.modules():
            if hasattr(module, "amp"):
                module.amp = False
            if hasattr(module, "amp_dtype"):
                module.amp_dtype = torch.float32
        self._roma_cpu_amp_disabled = True

    def forward(self, data):
        if not self.test_mode:
            return self.forward_train_framework(data)
        else:
            return self.forward_inference(data)

    def forward_train_framework(self, data):
        # Get already resize & padded images by dataloader
        img0, img1 = data['image0'], data['image1']  # B * C * H * W
        self._disable_amp_for_cpu_if_needed(img0, img1)
        if img0.device.type == "cpu" or img1.device.type == "cpu":
            img0 = img0.float()
            img1 = img1.float()
        corresps = self.model.forward({"im_A": img0, "im_B": img1}, batched=True)

        data.update({"corresps": corresps})  # for supervision

        warp, certainity = self.model.self_train_time_match(data, corresps)  # batched and padded

        m_bids = []
        mkpts0_f = []
        mkpts1_f = []
        m_conf = []
        for b_id in range(warp.shape[0]):
            if self.resize_by_stretch:
                H_A, W_A = data["origin_img_size0"][b_id][0], data["origin_img_size0"][b_id][1]
                H_B, W_B = data["origin_img_size1"][b_id][0], data["origin_img_size1"][b_id][1]
            else:
                # By padding:
                H_A, W_A = data["origin_img_size0"][b_id].max(), data["origin_img_size0"][b_id].max()
                H_B, W_B = data["origin_img_size1"][b_id].max(), data["origin_img_size1"][b_id].max()
            # # Sample matches for estimation
            matches, certainity_ = self.model.sample(warp[b_id], certainity[b_id],
                                                     num=self.config['sample']['n_sample'])
            kpts0, kpts1 = self.model.to_pixel_coordinates(matches, H_A, W_A, H_B, W_B)
            m_bids.append(torch.ones((kpts0.shape[0],), device=matches.device, dtype=torch.long) * b_id)
            mkpts0_f.append(kpts0)
            mkpts1_f.append(kpts1)
            m_conf.append(certainity_)

        # 如果列表为空，处理为空 tensor
        if len(m_bids) > 0:
            data.update({'m_bids': torch.cat(m_bids), "mkpts0_f": torch.cat(mkpts0_f), "mkpts1_f": torch.cat(mkpts1_f),
                         "mconf": torch.cat(m_conf)})
        else:
            data.update({'m_bids': torch.empty(0, dtype=torch.long, device=img0.device),
                         "mkpts0_f": torch.empty((0, 2), device=img0.device),
                         "mkpts1_f": torch.empty((0, 2), device=img0.device),
                         "mconf": torch.empty(0, device=img0.device)})

    def forward_inference(self, data):
        # 【核心修改部分：适配 Pipeline 传入的 Batch Tensor】
        if 'image0' in data:
            # 1. 提取 Tensor (B, C, H, W)
            img0, img1 = data['image0'], data['image1']

            # RoMa (DINOv2) 必须使用 3 通道图像。如果输入是灰度图 (1通道)，必须复制为 3 通道。
            if img0.shape[1] == 1:
                img0 = img0.repeat(1, 3, 1, 1)
            if img1.shape[1] == 1:
                img1 = img1.repeat(1, 3, 1, 1)

            # CPU fallback: inference path must also disable ROMA AMP/FP16.
            self._disable_amp_for_cpu_if_needed(img0, img1)
            if img0.device.type == "cpu" or img1.device.type == "cpu":
                img0 = img0.float()
                img1 = img1.float()

            # 2. 构造 RoMa 需要的字典，并执行 forward
            # 注意：im_A 和 im_B 是 RoMa 底层需要的键
            corresps = self.model.forward({"im_A": img0, "im_B": img1}, batched=True)

            # 3. 后处理：从稠密流 (Warp) 中采样出关键点
            # 复用 self_train_time_match 的逻辑，因为它能很好地处理 Tensor Batch
            data.update({"corresps": corresps})
            warp, certainity = self.model.self_train_time_match(data, corresps)

            m_bids = []
            mkpts0_f = []
            mkpts1_f = []
            m_conf = []

            for b_id in range(warp.shape[0]):
                # 既然是 Tensor 输入，直接使用 Tensor 的尺寸作为 H, W
                H_A, W_A = img0.shape[-2], img0.shape[-1]
                H_B, W_B = img1.shape[-2], img1.shape[-1]

                # 采样匹配点
                matches, certainity_ = self.model.sample(warp[b_id], certainity[b_id],
                                                         num=self.config['sample']['n_sample'])
                # 归一化坐标转像素坐标
                kpts0, kpts1 = self.model.to_pixel_coordinates(matches, H_A, W_A, H_B, W_B)

                m_bids.append(torch.ones((kpts0.shape[0],), device=matches.device, dtype=torch.long) * b_id)
                mkpts0_f.append(kpts0)
                mkpts1_f.append(kpts1)
                m_conf.append(certainity_)

            # 4. 更新返回字典 (兼容 LoFTRWrapper 接口)
            if len(m_bids) > 0:
                data.update({
                    'm_bids': torch.cat(m_bids),
                    "mkpts0_f": torch.cat(mkpts0_f),
                    "mkpts1_f": torch.cat(mkpts1_f),
                    "mconf": torch.cat(m_conf)
                })
            else:
                # 必须处理无匹配的情况，否则 concat 会报错
                data.update({
                    'm_bids': torch.empty(0, dtype=torch.long, device=img0.device),
                    "mkpts0_f": torch.empty((0, 2), device=img0.device),
                    "mkpts1_f": torch.empty((0, 2), device=img0.device),
                    "mconf": torch.empty(0, device=img0.device)
                })

            return data

        # === 以下是 MatchAnything 原始 Demo 的逻辑 (处理 Numpy List 输入) ===
        # Assume Loaded image in original image shape
        elif 'image0_rgb_origin' in data:
            img0, img1 = data['image0_rgb_origin'][0], data['image1_rgb_origin'][0]
        elif 'image0_rgb' in data:
            img0, img1 = data['image0_rgb'][0], data['image1_rgb'][0]
        else:
            # 如果什么都没有，只能报错
            raise ValueError("Input data missing 'image0' tensor or 'image0_rgb' numpy array.")

        warp, dense_certainity = self.model.self_inference_time_match(img0, img1,
                                                                      resize_by_stretch=self.resize_by_stretch,
                                                                      norm_img=self.norm_image)

        if self.resize_by_stretch:
            H_A, W_A = img0.shape[-2], img0.shape[-1]
            H_B, W_B = img1.shape[-2], img1.shape[-1]
        else:
            A_max_edge = max(img0.shape[-2:])
            H_A, W_A = A_max_edge, A_max_edge
            B_max_edge = max(img1.shape[-2:])
            H_B, W_B = B_max_edge, B_max_edge

        # Sample matches for estimation
        matches, certainity = self.model.sample(warp, dense_certainity, num=self.config['sample']['n_sample'])
        kpts0, kpts1 = self.model.to_pixel_coordinates(matches, H_A, W_A, H_B, W_B)

        mask = certainity > self.config['match_thresh']
        # Mask borders:
        mask *= (kpts0[:, 0] <= img0.shape[-1] - 1) * (kpts0[:, 1] <= img0.shape[-2] - 1) * (
                    kpts1[:, 0] <= img1.shape[-1] - 1) * (kpts1[:, 1] <= img1.shape[-2] - 1)
        data.update({'m_bids': torch.zeros_like(kpts0[:, 0])[mask], "mkpts0_f": kpts0[mask], "mkpts1_f": kpts1[mask],
                     "mconf": certainity[mask]})

        # Warp query points:
        if 'query_points' in data:
            detector_kpts0 = data['query_points'].to(torch.float32)  # B * N * 2
            within_mask = (detector_kpts0[..., 0] >= 0) & (detector_kpts0[..., 0] <= (W_A - 1)) & (
                        detector_kpts0[..., 1] >= 0) & (detector_kpts0[..., 1] <= (H_A - 1))
            internal_detector_kpts0 = detector_kpts0[within_mask]
            warped_detector_kpts0, cert_A_to_B = self.model.warp_keypoints(internal_detector_kpts0, warp,
                                                                           dense_certainity, H_A, W_A, H_B, W_B)
            data.update({"query_points_warpped": warped_detector_kpts0})
        return data

    def load_state_dict(self, state_dict, *args, **kwargs):
        for k in list(state_dict.keys()):
            if k.startswith('matcher.'):
                state_dict[k.replace('matcher.', '', 1)] = state_dict.pop(k)
        return super().load_state_dict(state_dict, *args, **kwargs)
