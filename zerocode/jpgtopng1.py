from PIL import Image
import os


def convert_jpg_to_png(input_path, output_path):
    """
    将JPG图片转换为PNG格式
    :param input_path: 输入的JPG文件路径
    :param output_path: 输出的PNG文件路径
    """
    try:
        # 打开JPG图片
        img = Image.open(input_path)

        # 转换为RGB模式（避免某些JPEG的兼容性问题）
        if img.mode in ('RGBA', 'LA'):
            img = img.convert('RGB')

        # 保存为PNG格式
        img.save(output_path, 'PNG')
        print(f"转换成功: {input_path} -> {output_path}")

    except Exception as e:
        print(f"转换失败 [{input_path}]: {str(e)}")


def convert_folder_jpg_to_png(input_folder, output_folder):
    """
    批量转换整个文件夹中的JPG/JPEG文件为PNG
    :param input_folder:  输入的JPG文件夹路径
    :param output_folder: 输出的PNG文件夹路径
    """
    # 创建输出目录
    os.makedirs(output_folder, exist_ok=True)

    # 遍历文件夹中的所有文件
    for filename in os.listdir(input_folder):
        # 检查文件扩展名
        if filename.lower().endswith(('.jpg', '.jpeg')):
            # 构造完整路径
            input_path = os.path.join(input_folder, filename)
            # 生成输出文件名（替换扩展名）
            output_filename = os.path.splitext(filename)[0] + ".png"
            output_path = os.path.join(output_folder, output_filename)

            # 执行转换
            convert_jpg_to_png(input_path, output_path)


# 使用示例
if __name__ == "__main__":
    # 批量转换整个文件夹
    convert_folder_jpg_to_png(
        input_folder=r"C:\Users\JustinBieber\Desktop\15percent",
        output_folder=r"C:\Users\JustinBieber\Desktop\15percent"
    )

    # 单个文件转换示例（保留以演示单个文件调用方式）
    # convert_jpg_to_png(
    #     r"C:\Users\JustinBieber\mmsegmentation\z_jpg\17.jpg",
    #     r"C:\Users\JustinBieber\mmsegmentation\z_jpgtopng\17.png"
    # )
# from PIL import Image
# import os
#
#
# # 安装Pillow库（如果未安装）
# # pip install Pillow
#
# def convert_jpg_to_png(input_path, output_path):
#     """
#     将JPG图片转换为PNG格式
#     :param input_path: 输入的JPG文件路径
#     :param output_path: 输出的PNG文件路径
#     """
#     try:
#         # 打开JPG图片
#         img = Image.open(input_path)
#
#         # 转换为RGB模式（避免某些JPEG的兼容性问题）
#         if img.mode in ('RGBA', 'LA'):
#             img = img.convert('RGB')
#
#         # 保存为PNG格式
#         img.save(output_path, 'PNG')
#         print(f"转换成功: {input_path} -> {output_path}")
#
#     except Exception as e:
#         print(f"转换失败: {str(e)}")
#
#
# # 单个文件转换示例
# convert_jpg_to_png(r"C:\Users\JustinBieber\mmsegmentation\z_jpg\17.jpg", r"C:\Users\JustinBieber\mmsegmentation\z_jpgtopng\17.png")
#
# # 批量转换整个文件夹中的JPG文件
# """
# input_folder = "jpg_images/"
# output_folder = "png_images/"
#
# # 创建输出目录
# os.makedirs(output_folder, exist_ok=True)
#
# # 遍历文件夹中的所有JPG文件
# for filename in os.listdir(input_folder):
#     if filename.lower().endswith(('.jpg', '.jpeg')):
#         input_path = os.path.join(input_folder, filename)
#         output_path = os.path.join(output_folder, os.path.splitext(filename)[0] + ".png")
#         convert_jpg_to_png(input_path, output_path)
# """