# 桥梁检测插件

算法注册名为 `bridge_detect`。本目录包含完整独立实现，不依赖其他算法目录或
共用检测模块。实现保留 `Detect_bridge.py` 的 300/500/1000 米
多尺度视野、150 米重叠、NoData 缩略掩膜、YOLO 多 GPU batch 推理和按类别全局
NMS。三个阶段分别生成窗口清单、原始检测框和最终 Shapefile。

权重不随代码入库。优先使用 `algorithm.checkpoint`，未配置时读取环境变量
`BRIDGE_DETECT_CKPT`。`infer.gpu_ids` 可写成数组；兼容平台通用字段
`infer.cuda_id`，多个设备可写成 `"0,1,2,3"`。

配置样例见 `bridge_detect.json`。
