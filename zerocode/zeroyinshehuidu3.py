from PIL import Image
import numpy as np
import os


def batch_set_zero_by_mask(mask_dir, src_dir, output_dir):
    """
    批量将掩膜图中灰度0的区域对应到源图相同位置设为0

    参数：
    mask_dir : 掩膜图文件夹路径（包含需要应用的0值区域）
    src_dir  : 原始灰度图文件夹路径（将被修改的灰度图）
    output_dir : 输出文件夹路径
    """
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 获取掩膜文件列表（假设都是png格式）
    mask_files = [f for f in os.listdir(mask_dir) if f.lower().endswith('.png')]

    # 进度计数器
    processed = 0
    errors = 0

    for mask_file in mask_files:
        try:
            # 构造文件路径
            mask_path = os.path.join(mask_dir, mask_file)
            src_path = os.path.join(src_dir, mask_file)
            output_path = os.path.join(output_dir, mask_file)

            # 执行处理
            process_single_pair(mask_path, src_path, output_path)
            processed += 1
            print(f"处理成功: {mask_file}")

        except Exception as e:
            errors += 1
            print(f"处理失败 [{mask_file}]: {str(e)}")

    # 打印统计信息
    print("\n处理完成:")
    print(f"√ 成功处理: {processed} 文件")
    print(f"× 失败: {errors} 文件")
    print(f"输出目录: {os.path.abspath(output_dir)}")


def process_single_pair(mask_path, src_path, output_path):
    """处理单个文件对"""
    # 读取图像
    mask_img = Image.open(mask_path).convert("L")
    src_img = Image.open(src_path).convert("L")

    # 转换为NumPy数组
    mask_arr = np.array(mask_img)
    src_arr = np.array(src_img)

    # 验证尺寸
    if mask_arr.shape != src_arr.shape:
        raise ValueError(f"尺寸不匹配: {os.path.basename(mask_path)}")

    # 应用掩膜
    src_arr[mask_arr == 0] = 0

    # 保存结果
    Image.fromarray(src_arr).save(output_path)


# 固定路径示例
if __name__ == "__main__":
    # 输入路径（根据实际情况修改）
    MASK_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_biaozhupng"
    SRC_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_huiduhua"
    OUTPUT_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_biaozhuyinshehuidu"

    # 开始批量处理
    print("=== 开始批量处理 ===")
    batch_set_zero_by_mask(MASK_DIR, SRC_DIR, OUTPUT_DIR)
# # 测试
# # 0值映射
# from PIL import Image
# import numpy as np
#
#
# def set_zero_by_mask(img1_path, img2_path, output_path):
#     """
#     将图1中灰度0的区域对应图2的位置设为0
#
#     参数：
#     img1_path : 灰度掩膜图路径（用于定位0值区域）
#     img2_path : 待修改的灰度图路径
#     output_path : 输出路径
#     """
#     # 读取图像并转换为灰度数组
#     img1 = Image.open(img1_path).convert("L")
#     img2 = Image.open(img2_path).convert("L")
#
#     arr1 = np.array(img1)
#     arr2 = np.array(img2)
#
#     # 验证尺寸一致性
#     if arr1.shape != arr2.shape:
#         raise ValueError("两张图片尺寸必须相同")
#
#     # 直接修改arr2：将掩膜区域设为0
#     arr2[arr1 == 0] = 0  # 关键修改点
#
#     # 保存结果
#     Image.fromarray(arr2).save(output_path)
#
#
# # 示例调用
# set_zero_by_mask(r"C:\Users\JustinBieber\mmsegmentation\z_tuilipng\17.png", r"C:\Users\JustinBieber\mmsegmentation\z_huiduhua\17.png", r"C:\Users\JustinBieber\mmsegmentation\z_zeroyinshehuidu\17.png")
#
