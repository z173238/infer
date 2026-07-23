# XoFTR 推理插件说明

本目录来自官方 XoFTR 实现，仅保留推理需要的
模型、主干网络、位置编码、粗匹配和精匹配模块。训练、数据集、Lightning 和评估
代码没有复制进统一仓库。

除 `config.py`、`__init__.py` 和本说明文件外，其余模型文件尽量保持上游原样，
包括英文注释，以便后续通过文件差异或哈希快速核对上游版本。框架相关的中文说明
集中在以下位置：

- `configs/matcher_profiles/xoftr.py`：插件自注册和模型语义；
- `multi_model_registration/matching/backends/xoftr_backend.py`：模型构建与权重加载；
- `multi_model_registration/matching/adapters/xoftr_adapter.py`：输出字段转换；
- 根目录 `README.md`：热插拔和置信度策略总览。

上游 XoFTR 项目采用 Apache License 2.0，本仓库根目录也保留了相同许可证文本。
