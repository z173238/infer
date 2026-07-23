# 电塔检测插件

算法注册名为 `tower_detect`。本目录包含完整独立实现，不依赖桥梁算法或共用检测
模块。优先使用 `algorithm.checkpoint`，未配置时读取
`TOWER_DETECT_CKPT`，权重文件不包含在本目录中。

配置样例见 `tower_detect.json`。
