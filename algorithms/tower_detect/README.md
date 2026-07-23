# 电塔检测插件

算法注册名为 `tower_detect`，与桥梁检测共用同一套地理 YOLO 推理实现，通过权重
切换任务。优先使用 `algorithm.checkpoint`，未配置时读取
`TOWER_DETECT_CKPT`，权重文件不包含在本目录中。

配置样例见 `tower_detect.json`。
