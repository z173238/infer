## 1. 镜像
    harborai.htwisdom.local/algorithm_prod/open_vocabulary_detect:v0.0.1

## 2. 相关文件
    /workspace/ht_infer/algorithms/open_vocabulary_detect/algorithm.py    算法实现部分
    /workspace/ht_infer/algorithms/open_vocabulary_detect/open_vocabulary_detect.json  配置文件
    /workspace/ht_infer/algorithms/open_vocabulary_detect/categories.py  类别文件

## 3. 外部挂载
    docker run -it --gpus='"device=0"' --net=host --name lsy_ovd \
    -v /data/workdir/lsy_workdir/data:/workspace/TIF \
    -v /data/workdir/lsy_workdir/output:/workspace/ovd \
    -v /data/workdir/xksz_test/api_config.py:/workspace/api_config.py \
    -v /path/to/open-vocabulary-detector:/workspace/open-vocabulary-detector \
    -v /path/to/weights:/workspace/pth \
    harborai.htwisdom.local/algorithm_prod/open_vocabulary_detect:v0.0.1 /bin/bash

## 4. 内部调试运行

    python -m ht_infer.cli preprocess -c ht_infer/algorithms/open_vocabulary_detect/open_vocabulary_detect.json
    python -m ht_infer.cli infer -c ht_infer/algorithms/open_vocabulary_detect/open_vocabulary_detect.json
    python -m ht_infer.cli postprocess -c ht_infer/algorithms/open_vocabulary_detect/open_vocabulary_detect.json
    python -m ht_infer.cli run-local -c ht_infer/algorithms/open_vocabulary_detect/open_vocabulary_detect.json

## 5. infer.texts 用法

    零样本开放词汇检测，通过 `infer.texts` 指定目标类别，多个类别用 ` . ` 分隔：

    ```json
    "infer": {
        "cuda_id": "0",
        "texts": "airplane . ship . vehicle . bridge . harbor . storage tank",
        "score_thr": 0.3,
        "nms_thr": 0.5
    }
    ```

    常用类别示例：

    | 场景 | texts |
    |---|---|
    | 机场/港口 | `"airplane . ship . vehicle . bridge . harbor . storage tank"` |
    | 城市地物 | `"building . road . vehicle . tree . parking lot . playground"` |
    | 能源设施 | `"wind turbine . solar panel . storage tank . chimney . dam"` |
    | 农业 | `"greenhouse . farmland . irrigation . orchard . livestock"` |
    | 灾害评估 | `"collapsed building . landslide . flood . fire . debris"` |

    类别名称支持任意英文，LAE-DINO 基于文本语义匹配，无需重新训练。
