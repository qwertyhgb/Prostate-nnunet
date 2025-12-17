import SimpleITK as sitk
import os
import numpy as np
import pandas as pd
from tqdm import tqdm
from collections import defaultdict

# ================= 配置区域 =================
# 原始数据根目录
RAW_DATA_ROOT = "../raw_data_storage"
# ===========================================

def check_image_health(file_path):
    """
    检查单个图像的健康状况
    返回: (status_code, message, max_value)
    status_code: 0=正常, 1=全黑(Max=0), 2=损坏(打不开), 3=极低信号(疑似几乎全黑)
    """
    try:
        # 尝试读取
        image = sitk.ReadImage(file_path)
        
        # 获取像素数据
        # 注意：如果是4D数据，sitk.GetArrayFromImage 会返回 4维数组，这没问题
        arr = sitk.GetArrayFromImage(image)
        
        # 检查是否为空文件
        if arr.size == 0:
            return 2, "文件内容为空 (Size=0)", 0
            
        # 计算统计量
        max_val = np.max(arr)
        min_val = np.min(arr)
        mean_val = np.mean(arr)
        
        # 判决逻辑
        if max_val == 0:
            return 1, "❌ 彻底全黑 (Max=0)", 0
        
        # 阈值判断：如果最大值特别小（比如小于10），通常也是坏的（除了某些特殊系数图）
        # 这里设个保守阈值 1.0 (针对float类型的mask或特殊图)
        if max_val < 1e-6: 
             return 1, "❌ 接近全黑 (Max≈0)", max_val
             
        # 正常
        return 0, "✅ 正常", max_val

    except Exception as e:
        return 2, f"💀 无法读取: {str(e)}", 0

def main():
    print(f"正在扫描目录: {os.path.abspath(RAW_DATA_ROOT)} ...")
    
    scan_results = []
    file_list = []
    
    # 1. 遍历所有文件
    for root, dirs, files in os.walk(RAW_DATA_ROOT):
        for f in files:
            if f.endswith(".nii") or f.endswith(".nii.gz"):
                file_list.append(os.path.join(root, f))
    
    print(f"找到 {len(file_list)} 个 NIfTI 文件，开始体检...")
    
    # 2. 逐个检查
    stats = defaultdict(lambda: {"total": 0, "bad": 0, "error": 0})
    
    bad_files_report = []

    for file_path in tqdm(file_list):
        # 获取模态名称 (假设路径结构是 BPH/ADC/xxx.nii)
        # parent_dir = ADC, grand_parent = BPH
        parent_dir = os.path.basename(os.path.dirname(file_path))
        
        status, msg, max_val = check_image_health(file_path)
        
        # 记录统计
        stats[parent_dir]["total"] += 1
        
        if status != 0:
            if status == 1:
                stats[parent_dir]["bad"] += 1
            elif status == 2:
                stats[parent_dir]["error"] += 1
            
            # 记录详细报告
            bad_files_report.append({
                "path": file_path,
                "modality": parent_dir,
                "reason": msg,
                "max_value": max_val
            })

    # 3. 输出报告
    print("\n" + "="*50)
    print("📊 数据健康体检报告")
    print("="*50)
    
    print(f"{'模态文件夹':<15} | {'总数':<8} | {'损坏/全黑':<10} | {'损坏率':<8}")
    print("-" * 55)
    
    for modality, data in stats.items():
        bad_count = data["bad"] + data["error"]
        rate = (bad_count / data["total"]) * 100 if data["total"] > 0 else 0
        
        # 高亮显示损坏率高的
        flag = "🔴" if rate > 10 else "🟢"
        if rate == 0: flag = "✅"
            
        print(f"{flag} {modality:<12} | {data['total']:<8} | {bad_count:<10} | {rate:.1f}%")

    print("\n" + "="*50)
    if bad_files_report:
        print(f"❌ 发现 {len(bad_files_report)} 个损坏文件！(前10个示例):")
        for item in bad_files_report[:10]:
            print(f"  - [{item['modality']}] {os.path.basename(item['path'])} -> {item['reason']}")
        
        if len(bad_files_report) > 10:
            print(f"  ... 以及其他 {len(bad_files_report)-10} 个")
            
        # 建议保存到CSV方便查看
        df = pd.DataFrame(bad_files_report)
        csv_path = "broken_files_report.csv"
        df.to_csv(csv_path, index=False)
        print(f"\n📝 详细损坏名单已保存至: {csv_path}")
    else:
        print("🎉 恭喜！所有文件均健康！")

if __name__ == "__main__":
    main()