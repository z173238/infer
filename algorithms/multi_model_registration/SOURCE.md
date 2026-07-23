# 配准后端来源

- 源目录：`E:\program\Python\multi-model-registration`
- 源分支：`ht`
- 源提交：`18932ffd070c578ab16a763d95590b97a1119d5a`
- 接入日期：`2026-07-23`

`backend_project/` 包含运行入口 `main.py`、默认配置 `config.py`、通用
`configs/` 和完整 `multi_model_registration/` Python 后端。模型权重未复制，
通过 `infer.model_weight` 或后端 Profile 的服务器路径提供。

源仓库的 `vgsp_xl/vendor/dinov3` 子模块在该 checkout 中未初始化，因此本次接入
也不包含其内容；使用其他已内置 Profile 不受影响。如服务器要启用 `vgsp_xl`，
需额外挂载或补齐该子模块及相应权重。
