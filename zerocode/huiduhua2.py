from PIL import Image
import os
import glob


def convert_to_grayscale(input_path, output_path, keep_alpha=True):
    """
    将PNG图像转换为灰度PNG
    :param input_path:  输入PNG路径
    :param output_path: 输出灰度PNG路径
    :param keep_alpha:  是否保留透明度（默认保留）
    """
    try:
        # 打开图像并确保包含Alpha通道
        img = Image.open(input_path).convert("RGBA")

        # 转换模式：保留透明度用"LA"，否则用"L"
        if keep_alpha:
            # 分离RGB和Alpha通道
            rgb = img.convert("RGB")
            alpha = img.getchannel("A")
            # 将RGB转为灰度，再合并Alpha通道
            grayscale = rgb.convert("L")
            grayscale.putalpha(alpha)
        else:
            # 直接转换为标准灰度（丢弃Alpha）
            grayscale = img.convert("L")

        # 保存灰度PNG
        grayscale.save(output_path)
        print(f"转换成功: {input_path} -> {output_path}")

    except Exception as e:
        print(f"转换失败: {str(e)}")


def convert_folder_to_grayscale(input_dir, output_dir, keep_alpha=True):
    """
    将输入文件夹中的所有PNG图像转换为灰度PNG，并保存到输出文件夹中
    :param input_dir: 输入文件夹路径
    :param output_dir: 输出文件夹路径
    :param keep_alpha: 是否保留透明度（默认保留）
    """
    # 确保输出文件夹存在
    os.makedirs(output_dir, exist_ok=True)

    # 遍历输入文件夹中的所有PNG文件
    for input_path in glob.glob(os.path.join(input_dir, '*.png')):
        # 构造输出路径
        filename = os.path.basename(input_path)
        output_path = os.path.join(output_dir, filename)
        # 调用转换函数处理每个文件
        convert_to_grayscale(input_path, output_path, keep_alpha)


# 使用示例（处理文件夹并保留透明度）
convert_folder_to_grayscale(
    input_dir=r"C:\Users\JustinBieber\Desktop\15percent",
    output_dir=r"C:\Users\JustinBieber\Desktop\15percent2",
    keep_alpha=False
)
# from PIL import Image
#
#
# def convert_to_grayscale(input_path, output_path, keep_alpha=True):
#     """
#     将PNG图像转换为灰度PNG
#     :param input_path:  输入PNG路径
#     :param output_path: 输出灰度PNG路径
#     :param keep_alpha:  是否保留透明度（默认保留）
#     """
#     try:
#         # 打开图像并确保包含Alpha通道
#         img = Image.open(input_path).convert("RGBA")
#
#         # 转换模式：保留透明度用"LA"，否则用"L"
#         if keep_alpha:
#             # 分离RGB和Alpha通道
#             rgb = img.convert("RGB")
#             alpha = img.getchannel("A")
#             # 将RGB转为灰度，再合并Alpha通道
#             grayscale = rgb.convert("L")
#             grayscale.putalpha(alpha)
#         else:
#             # 直接转换为标准灰度（丢弃Alpha）
#             grayscale = img.convert("L")
#
#         # 保存灰度PNG
#         grayscale.save(output_path)
#         print(f"转换成功: {input_path} -> {output_path}")
#
#     except Exception as e:
#         print(f"转换失败: {str(e)}")
#
#
# # 使用示例（保留透明度）
# convert_to_grayscale(r"C:\Users\JustinBieber\mmsegmentation\z_jpgtopng\17.png", r"C:\Users\JustinBieber\mmsegmentation\z_huiduhua\17.png",keep_alpha=False)
#
# # # 使用示例（不保留透明度）
# # convert_to_grayscale("color.png", "grayscale_simple.png", keep_alpha=False)