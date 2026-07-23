import os
# 从你的模块中导入该函数
from multi_model_registration.warping.vector_tools import warp_shapefile_tps

if __name__ == "__main__":
    # ==========================================
    # 1. 配置必要的 4 个文件路径
    # ==========================================

    # [1] 原始的、待配准的矢量文件路径 (确保同目录下有 .dbf, .shx 等)
    INPUT_SHP = "/home/sicau_zyz/temp/danling/2023_danlengxian.shp"

    # [2] 变形后要保存的新矢量文件路径
    OUTPUT_SHP = "/home/sicau_zyz/project/MatchAnything/dataoutput_engineering_sensitive_final_pyramid_danling/aligned_polygons_standalone2.shp"

    # [3] 之前运行匹配阶段保存下来的同名点对文件
    # 这是变形的“灵魂”，里面存了特征点的对应关系
    MATCHES_NPZ = "/home/sicau_zyz/project/MatchAnything/dataoutput_engineering_sensitive_final_pyramid_danling/matches_global.npz"

    # [4] 基准底图路径
    # 变形算法需要读取它的元数据（坐标系、仿射变换矩阵）来做经纬度和像素的换算
    REF_TIF = "/home/sicau_zyz/temp/danling/tif_202506_danling_50_L5_20250814.tif"  # 请换成真实的底图路径

    # ==========================================
    # 2. 直接调用函数执行形变
    # ==========================================
    print("开始单独执行矢量 TPS 变形...")

    # 检查控制点文件是否存在
    if not os.path.exists(MATCHES_NPZ):
        print(f"[错误] 找不到控制点文件: {MATCHES_NPZ}，请先运行匹配流程生成它！")
    else:
        # 调用核心函数
        success = warp_shapefile_tps(
            input_shp=INPUT_SHP,
            output_shp=OUTPUT_SHP,
            matches_npz=MATCHES_NPZ,
            ref_tif_path=REF_TIF
        )

        if success:
            print(f"\n[成功] 矢量已成功变形并保存至: {OUTPUT_SHP}")
        else:
            print("\n[失败] 变形过程出现错误。")