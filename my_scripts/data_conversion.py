"""
===============================================================================
前列腺癌多模态MRI图像数据转换脚本
用于将原始数据转换为nnU-Net框架所需的格式
===============================================================================

功能说明：
1. 读取原始的多模态MRI图像（T2加权、ADC等）
2. 将不同模态的图像配准到统一的空间坐标系
3. 按照nnU-Net的命名规范保存图像和标签
4. 自动生成dataset.json配置文件

nnU-Net数据格式要求：
- 图像命名：{案例名称}_{通道编号}.nii.gz
  例如：Prostate_001_0000.nii.gz (T2通道)
        Prostate_001_0001.nii.gz (ADC通道)
- 标签命名：{案例名称}.nii.gz
  例如：Prostate_001.nii.gz
===============================================================================
"""

import SimpleITK as sitk
import os
import json
import glob
import numpy as np  # 用于健康检查
from typing import Optional, Tuple, List, Dict
from tqdm import tqdm  # 进度条显示


# ============================================================================
# 路径配置
# ============================================================================

# 获取脚本所在目录的绝对路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(SCRIPT_DIR)  # nnunet目录

# 原始数据根目录
RAW_DATA_ROOT = os.path.join(BASE_DIR, "raw_data_storage")

# ROI标签根目录（与图像数据分开存储）
ROI_DATA_ROOT = os.path.join(BASE_DIR, "raw_data_storage", "ROI(BPH+PCA)")

# nnU-Net输出目录
NNUNET_RAW_DIR = os.path.join(BASE_DIR, "nnUNet_frame", "nnUNet_raw", "Dataset001_Prostate")

# 训练图像和标签目录
TARGET_IMG_DIR = os.path.join(NNUNET_RAW_DIR, "imagesTr")
TARGET_LBL_DIR = os.path.join(NNUNET_RAW_DIR, "labelsTr")
TARGET_TEST_DIR = os.path.join(NNUNET_RAW_DIR, "imagesTs")

# 数据集配置文件路径
DATASET_JSON_PATH = os.path.join(NNUNET_RAW_DIR, "dataset.json")

# 数据集划分配置
# 设置用于测试集的病例比例（0.0-1.0），0表示所有数据用于训练
TEST_SPLIT_RATIO = 0.0  # 默认不划分测试集，全部用于训练
# 随机种子，用于可重复的数据集划分
RANDOM_SEED = 42

# 配准配置
# 配准模式：'resample' (仅重采样) 或 'rigid' (刚体配准+重采样)
REGISTRATION_MODE = "rigid"  # 'resample' 或 'rigid'
# 刚体配准的学习率
REGISTRATION_LEARNING_RATE = 1.0
# 刚体配准的迭代次数
REGISTRATION_ITERATIONS = 100

# 多进程配置
# 并行处理的进程数（0 = 不使用多进程，-1 = 使用所有CPU核心）
NUM_WORKERS = 0  # 默认单进程（更稳定，便于调试）
# 建议值：4-8 可以显著加速，但会占用更多内存

# 标签映射配置
# ⚠️ 关键配置：确保所有病例的标签值一致性！
# 
# 问题说明：
# - 这是一个二分类任务：背景(0) vs 病灶(1)
# - 不同病例的标注软件可能使用不同的标签值（1, 2, 255等）
# - 自动检测会导致不同病例的相同语义标签被映射为不同数值
#
# 解决方案：
# - 使用硬编码映射，将所有常见的非零值都强制映射为 1 (病灶)
# - 这样确保所有病例的标签语义一致
#
# 映射规则：
#   0   -> 0 (背景)
#   1   -> 1 (病灶) 
#   2   -> 1 (病灶，某些病例可能用2)
#   255 -> 1 (病灶，某些标注软件默认值)
LABEL_MAPPING = {0: 0, 1: 1, 2: 1, 255: 1}

# 关闭自动检测，强制使用上述映射
AUTO_REMAP_LABELS = True  # 保持True，但使用硬编码的LABEL_MAPPING


# ============================================================================
# 工具函数
# ============================================================================

def is_file_healthy(file_path: str) -> bool:
    """
    [新增] 快速检查文件是否健康
    1. 能否读取
    2. 是否全黑 (最大值为0)
    3. 是否几乎全黑 (最大值 < 1e-6)
    
    参数:
        file_path: str
            要检查的文件路径
    
    返回:
        bool: True=健康, False=损坏/全黑
    """
    try:
        # 读取图像
        img = sitk.ReadImage(file_path)
        # 获取统计信息（更高效，不需要转numpy）
        stat_filter = sitk.StatisticsImageFilter()
        stat_filter.Execute(img)
        max_val = stat_filter.GetMaximum()
        
        # 如果最大值接近0，认为是坏文件
        if max_val < 1e-6:
            return False
            
        return True
    except:
        return False


def ensure_3d(image: sitk.Image) -> sitk.Image:
    """
    [强壮版 V2.0] 强制将图像转换为3D，并修复非法Spacing。
    
    处理策略：
    1. 4D -> 3D (取第一帧)
    2. 2D -> 3D (升维)
    3. 修复 Spacing=0 的非法情况
    
    参数:
        image: sitk.Image - 输入图像
    
    返回:
        sitk.Image: 修复后的3D图像
    """
    dim = image.GetDimension()
    
    # --- 1. 维度处理 ---
    if dim == 4:
        # 4D 降维到 3D（取第一帧）
        image = image[:, :, :, 0]
    
    elif dim == 2:
        # 2D 升维到 3D
        # 注意：JoinSeries 必须传入列表 [image]
        image = sitk.JoinSeries([image])
        # 升维后，SimpleITK默认 Z-Spacing=1.0
        
    # --- 2. 非法 Spacing 修复 (关键！) ---
    # 检查是否有间距为 0 的情况 (会引发 ITK ERROR)
    spacing = list(image.GetSpacing())
    is_spacing_changed = False
    
    # 遍历检查 XYZ 三个方向的间距
    for i in range(len(spacing)):
        if spacing[i] < 1e-6:  # 如果间距接近 0 (例如 0.0)
            print(f"  ⚠️ 发现非法 Spacing[{i}]={spacing[i]}，强制修正为 1.0")
            spacing[i] = 1.0   # 强制设为 1.0mm
            is_spacing_changed = True
            
    if is_spacing_changed:
        image.SetSpacing(spacing)
        
    return image


def resample_image_to_reference(
    moving_image: sitk.Image,
    reference_image: sitk.Image,
    interpolator: int = sitk.sitkLinear,
    default_value: float = 0.0
) -> sitk.Image:
    """
    将移动图像重采样到参考图像的空间坐标系
    
    这个函数用于解决不同模态MRI图像之间的空间不对齐问题。
    例如，ADC图像和T2图像可能有不同的分辨率和视野范围，
    通过重采样可以将它们对齐到同一个空间坐标系。
    
    参数:
        moving_image: sitk.Image
            需要被重采样的图像（移动图像）
        reference_image: sitk.Image
            作为参考的目标图像，移动图像将被重采样到这个空间
        interpolator: int
            插值方法，常用选项：
            - sitk.sitkLinear: 线性插值（适用于灰度图像，默认）
            - sitk.sitkNearestNeighbor: 最近邻插值（适用于标签/分割图）
            - sitk.sitkBSpline: B样条插值（更平滑但计算量大）
        default_value: float
            重采样后超出原图像范围的像素填充值
    
    返回:
        sitk.Image: 重采样后的图像，与参考图像具有相同的空间属性
    
    示例:
        >>> t2 = sitk.ReadImage("t2.nii.gz")
        >>> adc = sitk.ReadImage("adc.nii.gz")
        >>> adc_resampled = resample_image_to_reference(adc, t2)
    """
    # 创建重采样滤波器
    resampler = sitk.ResampleImageFilter()
    
    # 设置参考图像的空间属性作为目标
    resampler.SetReferenceImage(reference_image)
    
    # 设置插值方法
    resampler.SetInterpolator(interpolator)
    
    # 设置默认填充值
    resampler.SetDefaultPixelValue(default_value)
    
    # 设置输出像素类型与移动图像一致
    resampler.SetOutputPixelType(moving_image.GetPixelID())
    
    # 使用恒等变换（假设图像已经在物理空间上大致对齐）
    resampler.SetTransform(sitk.Transform())
    
    # 执行重采样
    resampled_image = resampler.Execute(moving_image)
    
    return resampled_image


def resample_label_to_reference(
    label_image: sitk.Image,
    reference_image: sitk.Image,
    default_value: int = 0
) -> sitk.Image:
    """
    将标签图像重采样到参考图像的空间坐标系
    
    标签图像（分割掩模）必须使用最近邻插值，
    以避免产生无效的标签值（例如0.5这样的中间值）
    
    参数:
        label_image: sitk.Image
            需要被重采样的标签图像
        reference_image: sitk.Image
            作为参考的目标图像
        default_value: int
            填充值（通常为0，表示背景）
    
    返回:
        sitk.Image: 重采样后的标签图像
    """
    return resample_image_to_reference(
        moving_image=label_image,
        reference_image=reference_image,
        interpolator=sitk.sitkNearestNeighbor,  # 标签必须用最近邻插值
        default_value=float(default_value)
    )


def rigid_register_to_reference(
    moving_image: sitk.Image,
    reference_image: sitk.Image,
    learning_rate: float = 1.0,
    num_iterations: int = 100
) -> Tuple[sitk.Image, sitk.Transform]:
    """
    使用刚体配准将移动图像对齐到参考图像
    
    刚体配准可以纠正平移和旋转偏差，适用于同一患者不同序列的扫描。
    
    参数:
        moving_image: sitk.Image
            需要配准的移动图像
        reference_image: sitk.Image
            参考图像（固定图像）
        learning_rate: float
            梯度下降的学习率
        num_iterations: int
            迭代次数
    
    返回:
        Tuple[sitk.Image, sitk.Transform]: (配准后的图像, 变换参数)
    """
    # **关键修复**：在配准前确保两个图像都是3D且类型一致
    # CenteredTransformInitializer 要求输入图像的维度和类型必须匹配
    
    # 1. 确保都是3D（虽然外部已经检查过，这里加一层保险）
    moving_image = ensure_3d(moving_image)
    reference_image = ensure_3d(reference_image)
    
    # 2. 转换为Float32类型（配准算法需要浮点数）
    moving_image_f32 = sitk.Cast(moving_image, sitk.sitkFloat32)
    reference_image_f32 = sitk.Cast(reference_image, sitk.sitkFloat32)
    
    # 初始化配准框架
    registration_method = sitk.ImageRegistrationMethod()
    
    # 设置相似性度量（互信息适用于多模态图像）
    registration_method.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    registration_method.SetMetricSamplingStrategy(registration_method.RANDOM)
    registration_method.SetMetricSamplingPercentage(0.01)
    
    # 设置插值器
    registration_method.SetInterpolator(sitk.sitkLinear)
    
    # 设置优化器（梯度下降）
    registration_method.SetOptimizerAsGradientDescent(
        learningRate=learning_rate,
        numberOfIterations=num_iterations,
        convergenceMinimumValue=1e-6,
        convergenceWindowSize=10
    )
    registration_method.SetOptimizerScalesFromPhysicalShift()
    
    # 使用Euler3DTransform（刚体变换：3个平移 + 3个旋转）
    # **修复**：使用已转换为Float32的图像
    initial_transform = sitk.CenteredTransformInitializer(
        reference_image_f32,  # 使用Float32版本
        moving_image_f32,     # 使用Float32版本
        sitk.Euler3DTransform(),
        sitk.CenteredTransformInitializerFilter.GEOMETRY
    )
    registration_method.SetInitialTransform(initial_transform, inPlace=False)
    
    # 执行配准（已经是Float32了，不需要再Cast）
    final_transform = registration_method.Execute(
        reference_image_f32,  # 直接使用Float32版本
        moving_image_f32      # 直接使用Float32版本
    )
    
    # 应用变换
    registered_image = sitk.Resample(
        moving_image,
        reference_image,
        final_transform,
        sitk.sitkLinear,
        0.0,
        moving_image.GetPixelID()
    )
    
    return registered_image, final_transform


def remap_label_values(
    label_image: sitk.Image,
    label_mapping: Optional[Dict[int, int]] = None,
    auto_detect: bool = True
) -> Tuple[sitk.Image, Dict[int, int]]:
    """
    重映射标签值为连续整数（0, 1, 2, ...）
    
    nnU-Net要求标签必须是连续整数。这个函数可以将任意标签值
    （如0, 1, 255）映射为连续序列（如0, 1, 2）。
    
    参数:
        label_image: sitk.Image
            输入的标签图像
        label_mapping: Optional[Dict[int, int]]
            预定义的映射字典，如 {0: 0, 255: 1}
            如果为None，将自动检测并创建映射
        auto_detect: bool
            是否自动检测标签值
    
    返回:
        Tuple[sitk.Image, Dict[int, int]]: (重映射后的标签图像, 使用的映射字典)
    """
    # 转换为numpy数组
    label_array = sitk.GetArrayFromImage(label_image)
    
    # 如果没有提供映射，自动检测
    if label_mapping is None and auto_detect:
        unique_labels = sorted(set(label_array.flat))
        # 创建映射：原始值 -> 连续整数
        label_mapping = {old_val: new_val for new_val, old_val in enumerate(unique_labels)}
    
    # 如果仍然没有映射，直接返回
    if label_mapping is None:
        return label_image, {}
    
    # 检查是否有未在映射中定义的标签值
    unique_labels = set(label_array.flat)
    unmapped_labels = unique_labels - set(label_mapping.keys())
    if unmapped_labels:
        print(f"  ⚠️ 警告：发现未映射的标签值 {unmapped_labels}，将映射为1（病灶）")
        # 将所有未映射的非零值都映射为1（病灶）
        for val in unmapped_labels:
            if val != 0:  # 保持背景为0
                label_mapping[int(val)] = 1
            else:
                label_mapping[int(val)] = 0
    
    # 应用映射
    remapped_array = label_array.copy()
    for old_val, new_val in label_mapping.items():
        remapped_array[label_array == old_val] = new_val
    
    # 转换回SimpleITK图像
    remapped_image = sitk.GetImageFromArray(remapped_array)
    remapped_image.CopyInformation(label_image)
    
    return remapped_image, label_mapping


def process_single_case_wrapper(args):
    """
    多进程处理的包装函数
    
    由于多进程需要可序列化的参数，这个函数将参数解包并调用真正的处理函数
    
    参数:
        args: tuple
            包含所有convert_single_case需要的参数
    
    返回:
        tuple: (case_id, success, error_message)
    """
    (case_id, data_category, output_case_name, modality_config, 
     reference_modality, include_roi, is_training) = args
    
    try:
        success = convert_single_case(
            case_id=case_id,
            data_category=data_category,
            output_case_name=output_case_name,
            modality_config=modality_config,
            reference_modality=reference_modality,
            include_roi=include_roi,
            is_training=is_training
        )
        return (case_id, success, None)
    except Exception as e:
        return (case_id, False, str(e))


def find_matching_files(
    case_id: str,
    data_category: str,
    modalities: List[str],
    include_roi: bool = False
) -> Dict[str, Optional[str]]:
    """
    根据病例ID查找所有模态的对应文件
    
    参数:
        case_id: str
            病例ID，例如 "0000000441"
        data_category: str
            数据类别，"BPH" 或 "PCA"
        modalities: List[str]
            需要查找的模态列表，例如 ["T2 not fs", "ADC", "DWI"]
        include_roi: bool
            是否包含ROI标签文件
    
    返回:
        Dict[str, Optional[str]]: 模态名称到文件路径的映射
    """
    files = {}
    
    # 查找图像模态文件
    for modality in modalities:
        # 构建可能的文件路径
        file_path = os.path.join(
            RAW_DATA_ROOT, 
            data_category, 
            modality, 
            f"{case_id}.nii"
        )
        # 也尝试 .nii.gz 格式
        file_path_gz = f"{file_path}.gz"
        
        if os.path.exists(file_path):
            files[modality] = file_path
        elif os.path.exists(file_path_gz):
            files[modality] = file_path_gz
        else:
            files[modality] = None
    
    # 查找ROI标签文件（存储在独立目录中）
    if include_roi:
        roi_file_path = os.path.join(
            ROI_DATA_ROOT,
            data_category,
            f"{case_id}.nii"
        )
        roi_file_path_gz = f"{roi_file_path}.gz"
        
        if os.path.exists(roi_file_path):
            files["ROI"] = roi_file_path
        elif os.path.exists(roi_file_path_gz):
            files["ROI"] = roi_file_path_gz
        else:
            files["ROI"] = None
    
    return files


def get_all_case_ids(data_category: str, reference_modality: str = "ADC") -> List[str]:
    """
    获取指定数据类别下的所有病例ID
    
    参数:
        data_category: str
            数据类别，"BPH" 或 "PCA"
        reference_modality: str
            用作参考的模态文件夹名称
    
    返回:
        List[str]: 病例ID列表
    """
    modality_dir = os.path.join(RAW_DATA_ROOT, data_category, reference_modality)
    
    if not os.path.exists(modality_dir):
        print(f"警告: 目录不存在 - {modality_dir}")
        return []
    
    case_ids = []
    for filename in os.listdir(modality_dir):
        if filename.endswith(('.nii', '.nii.gz')):
            # 提取病例ID（去除扩展名）
            case_id = filename.replace('.nii.gz', '').replace('.nii', '')
            case_ids.append(case_id)
    
    return sorted(case_ids)


def convert_single_case(
    case_id: str,
    data_category: str,
    output_case_name: str,
    modality_config: Dict[str, int],
    reference_modality: str = "T2 not fs",
    include_roi: bool = True,
    is_training: bool = True
) -> bool:
    """
    转换单个病例的数据 (含健康检查版)
    
    参数:
        case_id: str
            原始病例ID
        data_category: str
            数据类别，"BPH" 或 "PCA"
        output_case_name: str
            输出的案例名称，例如 "Prostate_001"
        modality_config: Dict[str, int]
            模态配置，键为模态名称，值为通道编号
            例如: {"T2 not fs": 0, "ADC": 1}
        reference_modality: str
            作为空间参考的模态名称
        include_roi: bool
            是否包含ROI标签
        is_training: bool
            是否为训练数据（决定保存到imagesTr还是imagesTs）
    
    返回:
        bool: 转换是否成功
    """
    try:
        # 1. 查找所有模态文件
        modalities_to_find = list(modality_config.keys())
        files = find_matching_files(
            case_id, 
            data_category, 
            modalities_to_find,
            include_roi=include_roi
        )
        
        # ==================== [新增] 严格健康检查安检门 ====================
        # 只要有一个必要的模态缺失或损坏，直接跳过整个病例
        for mod_name in modality_config.keys():
            file_path = files.get(mod_name)
            
            # 检查1: 文件是否存在
            if file_path is None:
                print(f"  ⚠️ [跳过] 病例 {case_id} 缺失文件: {mod_name}")
                return False
            
            # 检查2: 文件是否健康 (非全黑)
            if not is_file_healthy(file_path):
                print(f"  ❌ [剔除] 病例 {case_id} 的 {mod_name} 文件损坏/全黑，放弃该样本。")
                return False
        # ================================================================
        
        # 检查参考模态是否存在 (双重保险)
        ref_modality_key = reference_modality
        if files.get(ref_modality_key) is None:
            return False
        
        # 读取参考图像
        reference_image = sitk.ReadImage(files[ref_modality_key])
        
        # 强制确保参考图像是3D（修正4D或2D图像）
        reference_image = ensure_3d(reference_image)
        if reference_image.GetDimension() != 3:
            print(f"❌ 错误: 病例 {case_id} 的参考模态 {reference_modality} 维度异常，无法转换为3D")
            return False
        
        # 确定输出目录
        output_img_dir = TARGET_IMG_DIR if is_training else TARGET_TEST_DIR
        
        # 处理每个模态
        for modality_name, channel_id in modality_config.items():
            file_path = files.get(modality_name)
            
            if file_path is None:
                print(f"警告: 病例 {case_id} 缺少模态 {modality_name}")
                continue
            
            # 读取图像
            image = sitk.ReadImage(file_path)
            
            # 强制确保图像是3D（修正4D或2D图像）
            original_dim = image.GetDimension()
            image = ensure_3d(image)
            if image.GetDimension() != 3:
                print(f"❌ 错误: 病例 {case_id} 的 {modality_name} 维度异常 ({original_dim}D)，无法转换为3D。跳过此模态。")
                continue  # 跳过这个模态，继续处理其他模态
            
            # 如果不是参考模态，需要配准/重采样
            if modality_name != reference_modality:
                try:
                    if REGISTRATION_MODE == "rigid":
                        try:
                            # 尝试刚体配准（可纠正位移和旋转）
                            image, transform = rigid_register_to_reference(
                                image, 
                                reference_image,
                                learning_rate=REGISTRATION_LEARNING_RATE,
                                num_iterations=REGISTRATION_ITERATIONS
                            )
                        except Exception as reg_err:
                            # 配准失败，降级为重采样
                            print(f"  ⚠️ 病例 {case_id} ({modality_name}) 刚体配准失败，降级为重采样。")
                            image = resample_image_to_reference(image, reference_image)
                    else:
                        # 仅重采样（假设已对齐）
                        image = resample_image_to_reference(image, reference_image)
                except Exception as e:
                    # 所有配准/重采样都失败了
                    print(f"  ❌ 病例 {case_id} ({modality_name}) 配准严重错误: {e}")
                    print(f"  💀 彻底失败，跳过此模态。")
                    continue  # 跳过这个模态
            
            # 构建输出文件名
            output_filename = f"{output_case_name}_{channel_id:04d}.nii.gz"
            output_path = os.path.join(output_img_dir, output_filename)
            
            # 保存图像
            sitk.WriteImage(image, output_path)
        
        # 处理ROI标签（如果有的话且是训练数据）
        if include_roi and files.get("ROI") is not None and is_training:
            label_image = sitk.ReadImage(files["ROI"])
            
            # 重采样标签到参考空间（标签始终用最近邻插值）
            label_resampled = resample_label_to_reference(label_image, reference_image)
            
            # 标签值重映射（确保nnU-Net兼容性）
            if AUTO_REMAP_LABELS:
                label_remapped, mapping = remap_label_values(
                    label_resampled,
                    label_mapping=LABEL_MAPPING,
                    auto_detect=True
                )
                # 首次处理时打印映射信息
                if mapping and case_id.endswith(sorted([case_id])[0]):
                    print(f"  标签映射: {mapping}")
            else:
                label_remapped = label_resampled
            
            # 保存标签
            label_output_path = os.path.join(TARGET_LBL_DIR, f"{output_case_name}.nii.gz")
            sitk.WriteImage(label_remapped, label_output_path)
        
        return True
    
    except Exception as e:
        print(f"错误: 处理病例 {case_id} 时出错 - {str(e)}")
        return False


def process_cases_batch(
    case_list: List[str],
    data_category: str,
    start_counter: int,
    modality_config: Dict[str, int],
    reference_modality: str,
    include_roi: bool,
    is_training: bool,
    num_workers: int = 0,
    desc: str = "Processing"
) -> Tuple[int, int, List[str]]:
    """
    批量处理病例（支持单进程和多进程）
    
    参数:
        case_list List[str]
            病例ID列表
        data_category: str
            数据类别 ("BPH" 或 "PCA")
        start_counter: int
            起始计数器（用于命名）
        modality_config: Dict[str, int]
            模态配置
        reference_modality: str
            参考模态
        include_roi: bool
            是否包含ROI
        is_training: bool
            是否为训练数据
        num_workers: int
            工作进程数（0=单进程，-1=全部CPU）
        desc: str
            进度条描述
    
    返回:
        Tuple[int, int, List[str]]: (成功数量, 最终counter, 失败病例列表)
    """
    from concurrent.futures import ProcessPoolExecutor, as_completed
    import multiprocessing
    
    case_counter = start_counter
    successful = 0
    failed = []
    
    # 确定实际使用的进程数
    if num_workers == -1:
        num_workers = multiprocessing.cpu_count()
    
    if num_workers <= 0:
        # 单进程模式
        for case_id in tqdm(case_list, desc=desc):
            output_name = f"Prostate_{case_counter:04d}"
            success = convert_single_case(
                case_id=case_id,
                data_category=data_category,
                output_case_name=output_name,
                modality_config=modality_config,
                reference_modality=reference_modality,
                include_roi=include_roi,
                is_training=is_training
            )
            if success:
                successful += 1
                case_counter += 1
            else:
                failed.append(f"{data_category}/{case_id}")
    else:
        # 多进程模式
        print(f"  使用 {num_workers} 个进程并行处理...")
        
        # 准备参数列表
        args_list = []
        for case_id in case_list:
            output_name = f"Prostate_{case_counter:04d}"
            args_list.append((
                case_id,
                data_category,
                output_name,
                modality_config,
                reference_modality,
                include_roi,
                is_training
            ))
            case_counter += 1
        
        # 重置counter用于计数成功的
        case_counter = start_counter
        
        # 使用进程池
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            # 提交所有任务
            futures = {executor.submit(process_single_case_wrapper, args): args[0] 
                      for args in args_list}
            
            # 收集结果
            for future in tqdm(as_completed(futures), total=len(futures), desc=desc):
                case_id = futures[future]
                try:
                    result_case_id, success, error = future.result()
                    if success:
                        successful += 1
                        case_counter += 1
                    else:
                        failed.append(f"{data_category}/{result_case_id}")
                        if error:
                            print(f"  错误 ({result_case_id}): {error}")
                except Exception as exc:
                    failed.append(f"{data_category}/{case_id}")
                    print(f"  异常 ({case_id}): {exc}")
    
    return successful, case_counter, failed


def validate_converted_data(case_name: str, num_channels: int, is_training: bool = True) -> Dict[str, bool]:
    """
    验证转换后的数据完整性
    
    参数:
        case_name: str
            案例名称，例如 "Prostate_001"
        num_channels: int
            期望的通道数量
        is_training: bool
            是否为训练数据
    
    返回:
        Dict[str, bool]: 验证结果字典
    """
    results = {"images": True, "label": True, "all_ok": True}
    
    # 检查所有通道的图像文件
    img_dir = TARGET_IMG_DIR if is_training else TARGET_TEST_DIR
    for channel_id in range(num_channels):
        img_path = os.path.join(img_dir, f"{case_name}_{channel_id:04d}.nii.gz")
        if not os.path.exists(img_path):
            results["images"] = False
            results["all_ok"] = False
    
    # 检查标签文件（仅训练数据）
    if is_training:
        label_path = os.path.join(TARGET_LBL_DIR, f"{case_name}.nii.gz")
        if not os.path.exists(label_path):
            results["label"] = False
            results["all_ok"] = False
    
    return results


def get_image_statistics(image_path: str) -> Dict[str, any]:
    """
    获取图像的基本统计信息
    
    参数:
        image_path: str
            图像文件路径
    
    返回:
        Dict[str, any]: 包含图像统计信息的字典
    """
    try:
        image = sitk.ReadImage(image_path)
        arr = sitk.GetArrayFromImage(image)
        
        return {
            "shape": arr.shape,
            "spacing": image.GetSpacing(),
            "origin": image.GetOrigin(),
            "direction": image.GetDirection(),
            "min": float(arr.min()),
            "max": float(arr.max()),
            "mean": float(arr.mean()),
            "std": float(arr.std())
        }
    except Exception as e:
        return {"error": str(e)}


def split_train_test(
    case_list: List[str], 
    test_ratio: float = 0.2, 
    random_seed: int = 42
) -> Tuple[List[str], List[str]]:
    """
    划分训练集和测试集
    
    参数:
        case_list: List[str]
            病例ID列表
        test_ratio: float
            测试集比例（0.0-1.0）
        random_seed: int
            随机种子，用于可重复的结果
    
    返回:
        Tuple[List[str], List[str]]: (训练集列表, 测试集列表)
    """
    import random
    
    if test_ratio <= 0.0:
        return case_list, []
    
    # 复制列表并打乱
    shuffled_cases = case_list.copy()
    random.seed(random_seed)
    random.shuffle(shuffled_cases)
    
    # 计算划分点
    test_size = int(len(shuffled_cases) * test_ratio)
    
    test_cases = shuffled_cases[:test_size]
    train_cases = shuffled_cases[test_size:]
    
    return train_cases, test_cases


def create_dataset_json(
    dataset_name: str,
    channel_names: Dict[int, str],
    labels: Dict[str, int],
    num_training: int,
    file_ending: str = ".nii.gz",
    description: str = ""
) -> None:
    """
    创建nnU-Net所需的dataset.json配置文件
    
    参数:
        dataset_name: str
            数据集名称
        channel_names: Dict[int, str]
            通道配置，键为通道编号，值为通道名称
            例如: {0: "T2", 1: "ADC"}
        labels: Dict[str, int]
            标签配置，键为标签名称，值为标签值
            例如: {"background": 0, "prostate": 1, "lesion": 2}
        num_training: int
            训练样本数量
        file_ending: str
            文件扩展名
        description: str
            数据集描述
    """
    dataset_config = {
        "channel_names": channel_names,
        "labels": labels,
        "numTraining": num_training,
        "file_ending": file_ending,
        "name": dataset_name,
        "description": description
    }
    
    with open(DATASET_JSON_PATH, 'w', encoding='utf-8') as f:
        json.dump(dataset_config, f, indent=4, ensure_ascii=False)
    
    print(f"已创建数据集配置文件: {DATASET_JSON_PATH}")


# ============================================================================
# 主转换流程
# ============================================================================

def main():
    """
    主函数：执行完整的数据转换流程
    """
    print("=" * 70)
    print("前列腺癌多模态MRI数据转换工具")
    print("=" * 70)
    
    # -------------------------------------------------------------------------
    # 步骤1: 创建输出目录
    # -------------------------------------------------------------------------
    print("\n[步骤1] 创建输出目录...")
    os.makedirs(TARGET_IMG_DIR, exist_ok=True)
    os.makedirs(TARGET_LBL_DIR, exist_ok=True)
    os.makedirs(TARGET_TEST_DIR, exist_ok=True)
    print(f"  - 训练图像目录: {TARGET_IMG_DIR}")
    print(f"  - 训练标签目录: {TARGET_LBL_DIR}")
    print(f"  - 测试图像目录: {TARGET_TEST_DIR}")
    
    # -------------------------------------------------------------------------
    # 步骤2: 配置模态和通道映射
    # -------------------------------------------------------------------------
    print("\n[步骤2] 配置模态映射...")
    
    # 定义使用的模态及其对应的通道编号
    # ⚠️ 根据数据健康体检报告，ADC和DWI损坏率13.5%，已启用自动过滤
    modality_config = {
        "T2 not fs": 0,  # [✅ 0%损坏] T2非脂肪抑制序列 -> 通道0
        "ADC": 1,        # [⚠️ 13.5%损坏] 将会被自动过滤 -> 通道1
    }
    
    # ⚠️ 不添加 DWI，因为它损坏率也很高(13.7%)，且 ADC 才是临床金标准
    # ⚠️ 不添加其他T2变体，避免冗余
    
    # 是否包含ROI标签
    include_roi = True  # 设置为True以包含ROI标签
    
    # 参考模态（其他模态将被重采样到这个模态的空间）
    # 必须使用质量最好的T2 not fs (0%损坏率)
    reference_modality = "T2 not fs"
    
    print(f"  - 使用的模态: {list(modality_config.keys())}")
    print(f"  - 参考模态: {reference_modality}")
    print(f"  - 包含ROI标签: {'是' if include_roi else '否'}")
    print(f"  - 配准模式: {REGISTRATION_MODE}")
    if NUM_WORKERS > 0:
        print(f"  - 多进程: {NUM_WORKERS} 个工作进程")
    elif NUM_WORKERS == -1:
        import multiprocessing
        print(f"  - 多进程: 全部 {multiprocessing.cpu_count()} 个CPU核心")
    else:
        print(f"  - 多进程: 关闭（单进程模式）")
    print(f"  - 标签自动映射: {'开启' if AUTO_REMAP_LABELS else '关闭'}")

    
    # -------------------------------------------------------------------------
    # 步骤3: 获取所有病例ID
    # -------------------------------------------------------------------------
    print("\n[步骤3] 扫描数据集...")
    
    # 获取BPH（良性前列腺增生）病例
    bph_cases = get_all_case_ids("BPH", reference_modality)
    print(f"  - BPH病例数: {len(bph_cases)}")
    
    # 获取PCA（前列腺癌）病例
    pca_cases = get_all_case_ids("PCA", reference_modality)
    print(f"  - PCA病例数: {len(pca_cases)}")
    
    total_cases = len(bph_cases) + len(pca_cases)
    print(f"  - 总病例数: {total_cases}")
    
    # -------------------------------------------------------------------------
    # 步骤3.5: 划分训练集和测试集（可选）
    # -------------------------------------------------------------------------
    if TEST_SPLIT_RATIO > 0.0:
        print(f"\n[步骤3.5] 划分数据集 (测试集比例: {TEST_SPLIT_RATIO:.1%})...")
        
        # 分别划分BPH和PCA数据
        bph_train, bph_test = split_train_test(bph_cases, TEST_SPLIT_RATIO, RANDOM_SEED)
        pca_train, pca_test = split_train_test(pca_cases, TEST_SPLIT_RATIO, RANDOM_SEED)
        
        print(f"  - BPH: {len(bph_train)} 训练 + {len(bph_test)} 测试")
        print(f"  - PCA: {len(pca_train)} 训练 + {len(pca_test)} 测试")
        
        total_train = len(bph_train) + len(pca_train)
        total_test = len(bph_test) + len(pca_test)
        print(f"  - 总计: {total_train} 训练 + {total_test} 测试")
    else:
        print("\n[步骤3.5] 不划分测试集，所有数据用于训练")
        bph_train, bph_test = bph_cases, []
        pca_train, pca_test = pca_cases, []
        total_train = total_cases
        total_test = 0
    
    # -------------------------------------------------------------------------
    # 步骤4: 转换数据
    # -------------------------------------------------------------------------
    print("\n[步骤4] 开始转换数据...")
    
    case_counter = 1
    successful_conversions = 0
    failed_cases = []
    
    # 处理BPH训练集
    if bph_train:
        print(f"\n处理BPH训练集 ({len(bph_train)} 个病例):")
        succ, case_counter, fails = process_cases_batch(
            case_list=bph_train,
            data_category="BPH",
            start_counter=case_counter,
            modality_config=modality_config,
            reference_modality=reference_modality,
            include_roi=include_roi,
            is_training=True,
            num_workers=NUM_WORKERS,
            desc="BPH-Train"
        )
        successful_conversions += succ
        failed_cases.extend(fails)
    
    # 处理PCA训练集
    if pca_train:
        print(f"\n处理PCA训练集 ({len(pca_train)} 个病例):")
        succ, case_counter, fails = process_cases_batch(
            case_list=pca_train,
            data_category="PCA",
            start_counter=case_counter,
            modality_config=modality_config,
            reference_modality=reference_modality,
            include_roi=include_roi,
            is_training=True,
            num_workers=NUM_WORKERS,
            desc="PCA-Train"
        )
        successful_conversions += succ
        failed_cases.extend(fails)
    
    # 处理BPH测试集
    test_counter = 1
    if bph_test:
        print(f"\n处理BPH测试集 ({len(bph_test)} 个病例):")
        succ, test_counter, fails = process_cases_batch(
            case_list=bph_test,
            data_category="BPH",
            start_counter=test_counter,
            modality_config=modality_config,
            reference_modality=reference_modality,
            include_roi=False,  # 测试集不包含标签
            is_training=False,
            num_workers=NUM_WORKERS,
            desc="BPH-Test"
        )
        failed_cases.extend(fails)
    
    # 处理PCA测试集
    if pca_test:
        print(f"\n处理PCA测试集 ({len(pca_test)} 个病例):")
        succ, test_counter, fails = process_cases_batch(
            case_list=pca_test,
            data_category="PCA",
            start_counter=test_counter,
            modality_config=modality_config,
            reference_modality=reference_modality,
            include_roi=False,  # 测试集不包含标签
            is_training=False,
            num_workers=NUM_WORKERS,
            desc="PCA-Test"
        )
        failed_cases.extend(fails)
    
    # -------------------------------------------------------------------------
    # 步骤5: 数据验证
    # -------------------------------------------------------------------------
    print("\n[步骤5] 验证转换后的数据...")
    
    validation_failed = []
    num_channels = len(modality_config)
    
    # 验证训练集（仅检查前10个作为示例）
    sample_size = min(10, successful_conversions)
    print(f"  验证前 {sample_size} 个训练样本...")
    for i in range(1, sample_size + 1):
        case_name = f"Prostate_{i:04d}"
        validation_result = validate_converted_data(case_name, num_channels, is_training=True)
        if not validation_result["all_ok"]:
            validation_failed.append(case_name)
    
    if validation_failed:
        print(f"  ⚠️ 发现 {len(validation_failed)} 个样本验证失败")
    else:
        print(f"  ✓ 所有验证样本通过检查")
    
    # -------------------------------------------------------------------------
    # 步骤5.5: 保存病例类型映射（用于文本提示生成）
    # -------------------------------------------------------------------------
    print("\n[步骤5.5] 保存病例类型映射...")
    
    case_type_mapping = {}
    
    # 根据转换顺序生成映射
    # BPH病例在前（从1开始计数）
    current_idx = 1
    
    # 记录BPH训练集
    for case_id in bph_train:
        prostate_id = f"Prostate_{current_idx:04d}"
        # 检查是否转换成功（不在失败列表中）
        if f"BPH-Train/{case_id}" not in failed_cases:
            case_type_mapping[prostate_id] = {
                "category": "BPH",
                "original_id": case_id,
                "split": "train",
                "description": "良性前列腺增生"
            }
            current_idx += 1
    
    # 记录PCA训练集
    for case_id in pca_train:
        prostate_id = f"Prostate_{current_idx:04d}"
        # 检查是否转换成功
        if f"PCA-Train/{case_id}" not in failed_cases:
            case_type_mapping[prostate_id] = {
                "category": "PCA",
                "original_id": case_id,
                "split": "train",
                "description": "前列腺癌"
            }
            current_idx += 1
    
    # 如果有测试集，也记录
    test_idx = 1
    if bph_test:
        for case_id in bph_test:
            prostate_id = f"Prostate_{test_idx:04d}"
            if f"BPH-Test/{case_id}" not in failed_cases:
                case_type_mapping[prostate_id + "_test"] = {
                    "category": "BPH",
                    "original_id": case_id,
                    "split": "test",
                    "description": "良性前列腺增生"
                }
                test_idx += 1
    
    if pca_test:
        for case_id in pca_test:
            prostate_id = f"Prostate_{test_idx:04d}"
            if f"PCA-Test/{case_id}" not in failed_cases:
                case_type_mapping[prostate_id + "_test"] = {
                    "category": "PCA",
                    "original_id": case_id,
                    "split": "test",
                    "description": "前列腺癌"
                }
                test_idx += 1
    
    # 保存映射文件（JSON格式）
    mapping_path = os.path.join(NNUNET_RAW_DIR, "case_type_mapping.json")
    with open(mapping_path, 'w', encoding='utf-8') as f:
        json.dump(case_type_mapping, f, indent=4, ensure_ascii=False)
    
    print(f"  ✅ 已保存病例类型映射: {mapping_path}")
    print(f"  📊 映射统计:")
    
    # 统计各类别数量
    bph_count = sum(1 for v in case_type_mapping.values() if v['category'] == 'BPH' and v['split'] == 'train')
    pca_count = sum(1 for v in case_type_mapping.values() if v['category'] == 'PCA' and v['split'] == 'train')
    print(f"     - BPH训练集: {bph_count} 个")
    print(f"     - PCA训练集: {pca_count} 个")
    
    if total_test > 0:
        bph_test_count = sum(1 for v in case_type_mapping.values() if v['category'] == 'BPH' and v['split'] == 'test')
        pca_test_count = sum(1 for v in case_type_mapping.values() if v['category'] == 'PCA' and v['split'] == 'test')
        print(f"     - BPH测试集: {bph_test_count} 个")
        print(f"     - PCA测试集: {pca_test_count} 个")
    
    # -------------------------------------------------------------------------
    # 步骤6: 生成dataset.json配置文件
    # -------------------------------------------------------------------------
    print("\n[步骤6] 生成数据集配置文件...")
    
    # 通道名称配置
    channel_names = {
        0: "T2",   # T2加权图像
        1: "ADC",  # 表观扩散系数图
    }
    
    # 标签配置
    # 根据您的分割任务修改这些标签
    labels = {
        "background": 0,  # 背景
        "lesion": 1,    # 病变区域
    }
    
    create_dataset_json(
        dataset_name="Dataset001_Prostate",
        channel_names=channel_names,
        labels=labels,
        num_training=successful_conversions,
        file_ending=".nii.gz",
        description=f"前列腺多模态MRI分割数据集 (T2 + ADC) - {len(bph_train)} BPH + {len(pca_train)} PCA"
    )
    
    # -------------------------------------------------------------------------
    # 步骤7: 输出转换报告
    # -------------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("转换完成!")
    print("=" * 70)
    
    print(f"\n📊 数据统计:")
    print(f"  训练集: {successful_conversions}/{total_train} 个病例")
    if total_test > 0:
        print(f"  测试集: {test_counter - 1}/{total_test} 个病例")
    print(f"  通道数: {len(modality_config)}")
    print(f"  标签类别: {len(labels)}")
    
    if failed_cases:
        print(f"\n❌ 转换失败的病例 ({len(failed_cases)} 个):")
        for case in failed_cases[:10]:  # 只显示前10个
            print(f"  - {case}")
        if len(failed_cases) > 10:
            print(f"  ... 以及其他 {len(failed_cases) - 10} 个病例")
    
    if validation_failed:
        print(f"\n⚠️ 验证失败的病例:")
        for case in validation_failed:
            print(f"  - {case}")
    
    print(f"\n📁 输出目录: {os.path.abspath(NNUNET_RAW_DIR)}")
    
    # 显示第一个病例的统计信息作为示例
    if successful_conversions > 0:
        print(f"\n📈 示例数据统计 (Prostate_0001):")
        for modality_name, channel_id in modality_config.items():
            img_path = os.path.join(TARGET_IMG_DIR, f"Prostate_0001_{channel_id:04d}.nii.gz")
            if os.path.exists(img_path):
                stats = get_image_statistics(img_path)
                if "error" not in stats:
                    print(f"  {modality_name}:")
                    print(f"    - 形状: {stats['shape']}")
                    print(f"    - 间距: {[f'{s:.2f}' for s in stats['spacing']]}")
                    print(f"    - 值域: [{stats['min']:.1f}, {stats['max']:.1f}]")
    
    print(f"\n🚀 后续步骤:")
    print("1. 检查转换后的数据是否正确")
    print("2. 设置nnU-Net环境变量:")
    print("   - nnUNet_raw: " + os.path.abspath(os.path.dirname(NNUNET_RAW_DIR)))
    print("   - nnUNet_preprocessed: " + os.path.abspath("../nnUNet_frame/nnUNet_preprocessed"))
    print("   - nnUNet_results: " + os.path.abspath("../nnUNet_frame/nnUNet_results"))
    print("3. 运行预处理: nnUNetv2_plan_and_preprocess -d 001 --verify_dataset_integrity")
    print("4. 开始训练: nnUNetv2_train 001 3d_fullres 0")
    print("\n" + "=" * 70)


# ============================================================================
# 脚本入口
# ============================================================================

if __name__ == "__main__":
    main()