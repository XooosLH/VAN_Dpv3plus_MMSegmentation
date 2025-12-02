from PIL import Image
import numpy as np
import os


def batch_apply_mask(mask_dir, target_dir, output_dir):
    """
    批量将掩膜图的黑色区域应用到目标图的对应位置
    :param mask_dir:   掩膜图文件夹路径（包含灰度PNG）
    :param target_dir: 目标图文件夹路径（包含彩色PNG）
    :param output_dir: 输出结果文件夹路径
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取掩膜文件列表
    mask_files = [f for f in os.listdir(mask_dir) if f.lower().endswith('.png')]

    # 处理统计
    success = 0
    errors = []

    for mask_file in mask_files:
        try:
            # 构造完整路径
            mask_path = os.path.join(mask_dir, mask_file)
            target_path = os.path.join(target_dir, mask_file)
            output_path = os.path.join(output_dir, mask_file)

            # 处理单个文件
            process_single_pair(mask_path, target_path, output_path)
            success += 1
            print(f"✓ 处理成功: {mask_file}")

        except Exception as e:
            errors.append((mask_file, str(e)))
            print(f"✗ 处理失败: {mask_file} - {str(e)}")

    # 输出统计报告
    print("\n处理完成:")
    print(f"成功: {success} 文件")
    print(f"失败: {len(errors)} 文件")
    if errors:
        print("\n失败详情:")
        for filename, reason in errors:
            print(f"- {filename}: {reason}")


def process_single_pair(mask_path, target_path, output_path):
    """处理单个文件对"""
    # 打开图像文件
    mask = Image.open(mask_path).convert('L')
    target = Image.open(target_path).convert('RGBA')

    # 验证尺寸一致性
    if mask.size != target.size:
        raise ValueError("图像尺寸不一致")

    # 转换为NumPy数组
    mask_array = np.array(mask)
    target_array = np.array(target)

    # 应用掩膜（设置纯黑）
    black_pixels = (mask_array == 0)
    target_array[black_pixels, :3] = 0  # 仅修改RGB通道

    # 保存结果
    Image.fromarray(target_array).save(output_path)


# 固定路径配置
if __name__ == "__main__":
    MASK_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_tuilipng"
    TARGET_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_jpgtopng"
    OUTPUT_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_zeroyinshergb"

    print("=== 开始批量处理 ===")
    print(f"掩膜目录: {MASK_DIR}")
    print(f"目标目录: {TARGET_DIR}")
    print(f"输出目录: {OUTPUT_DIR}\n")

    batch_apply_mask(MASK_DIR, TARGET_DIR, OUTPUT_DIR)
# from PIL import Image
# import numpy as np  # 用于高性能像素操作
#
#
# def apply_grayscale_mask(mask_path, target_path, output_path):
#     """
#     将灰度PNG的黑色区域映射到目标PNG的相同位置，设为纯黑
#     :param mask_path:   灰度PNG路径（0值表示纯黑区域）
#     :param target_path: 目标PNG路径（彩色图像，支持透明度）
#     :param output_path: 输出PNG路径
#     """
#     try:
#         # 打开灰度图并强制转换为单通道模式（L）
#         mask = Image.open(mask_path).convert('L')
#
#         # 打开目标图并转换为RGBA模式（保留透明度）
#         target = Image.open(target_path).convert('RGBA')
#
#         # 检查图像尺寸是否一致
#         if mask.size != target.size:
#             raise ValueError("错误：灰度图与目标图尺寸不一致")
#
#         # 将图像转为NumPy数组加速处理
#         mask_array = np.array(mask)
#         target_array = np.array(target)
#
#         # 找到灰度图中所有值为0的坐标
#         black_pixels = (mask_array == 0)
#
#         # 将目标图中对应位置的RGB设为纯黑，保持Alpha通道不变
#         target_array[black_pixels, :3] = 0  # 仅修改R、G、B通道
#
#         # 将NumPy数组转回Pillow图像
#         result = Image.fromarray(target_array)
#
#         # 保存为PNG格式（保留透明度）
#         result.save(output_path)
#         print(f"处理完成：结果已保存至 {output_path}")
#
#     except Exception as e:
#         print(f"处理失败：{str(e)}")
#
#
# # 使用示例
# apply_grayscale_mask(
#     mask_path=r"C:\Users\JustinBieber\mmsegmentation\z_tuilipng\17.png",
#     target_path=r"C:\Users\JustinBieber\mmsegmentation\z_jpgtopng\17.png",
#     output_path=r"C:\Users\JustinBieber\mmsegmentation\z_zeroyinshergb\17.png"
# )