"""
Greenhouse Segmentation — 农业塑料大棚高分遥感语义分割。

核心模块:
  - model.py:   SAM ViT-B / DINOv2 / Prithvi / SegFormer 编码器-解码器
  - dataset.py: CAU-APC-SEG 数据加载 & 增强
  - config.py:  训练/推理配置
  - metrics.py: IoU / Dice / F1 评估指标
  - inference.py: 模型加载 & 推理工具
"""

__version__ = "1.0.0"
__model__ = "SAM ViT-B + MLP Decoder (94.8M params, mIoU=0.9388)"
