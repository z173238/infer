
## 1. 镜像
    harborai.htwisdom.local/algorithm_prod/building:v0.0.1
## 2. 相关文件
    /workspace/ht_infer/algorithms/building_detect/algorithm.py 算法实现部分
    /workspace/ht_infer/algorithms/building_detect/building.json  配置文件
    /workspace/ht_infer/algorithms/building_detect/categories.py  类别文件

## 2. 外部挂载
    docker run  -it  --gpus='"device=0"' --net=host --name lsy_building \
    -v /data/workdir/lsy_workdir/data:/workspace/TIF \
    -v /home/dell/ht_wj/data/build_deploy/out:/workspace/building. \ 
    -v /data/workdir/xksz_test/api_config.py:/workspace/api_config.py \ 
    4bd3919aad13 /bin/bash


## 3.内部调试运行

 python -m ht_infer.cli preprocess -c  ht_infer/algorithms/building_detect/building.json 
 python -m ht_infer.cli infer -c  ht_infer/algorithms/building_detect/building.json 
 python -m ht_infer.cli postprocess -c  ht_infer/algorithms/building_detect/building.json 
 python -m ht_infer.cli run-local -c  ht_infer/algorithms/building_detect/building.json 