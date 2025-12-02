import cv2
import numpy as np
import os
import datetime


def process_single_image(input_path, output_path):
    """处理单个图像并返回测量结果"""
    try:
        # 读取图像并二值化
        image = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError("无法读取图像文件")

        _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)

        # 计算非零像素数量
        non_zero_pixels = np.count_nonzero(binary)

        # 连通域分析
        num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)

        max_diameter = 0.0
        best_circle = (0, 0, 0)

        # 处理每个连通域
        for label in range(1, num_labels):
            mask = np.uint8(labels == label) * 255
            dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
            _, max_radius, _, max_loc = cv2.minMaxLoc(dist_transform)

            if max_radius * 2 > max_diameter:
                max_diameter = max_radius * 2
                best_circle = (int(max_loc[0]), int(max_loc[1]), int(round(max_radius)))

        # 可视化结果
        result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

        # 绘制测量圆
        cv2.circle(result, (best_circle[0], best_circle[1]), best_circle[2],
                   (0, 0, 255), 2)  # 红色圆圈

        # 添加文字标注 (左下角，白色，大字号)
        text_scale = 1.2  # 字号
        thickness = 2  # 笔画粗细
        color = (0, 0, 255)  # 白色

        # 获取图像尺寸
        h, w = image.shape[:2]

        # 第一行文字位置
        text1 = f"Max Width: {max_diameter:.1f}px"
        (text_width, text_height), _ = cv2.getTextSize(text1, cv2.FONT_HERSHEY_SIMPLEX,
                                                       text_scale, thickness)
        org1 = (20, h - 60)  # 距离底部60像素

        # 第二行文字位置
        text2 = f"Crack Pixels: {non_zero_pixels}"
        org2 = (20, h - 20)  # 距离底部20像素

        # 绘制文字
        cv2.putText(result, text1, org1,
                    cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, thickness)
        cv2.putText(result, text2, org2,
                    cv2.FONT_HERSHEY_SIMPLEX, text_scale, color, thickness)

        # 保存结果图像
        cv2.imwrite(output_path, result)

        return max_diameter, non_zero_pixels

    except Exception as e:
        print(f"处理失败 [{os.path.basename(input_path)}]: {str(e)}")
        return None, None


def batch_process(input_dir, output_dir, report_path):
    """批量处理整个文件夹"""
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 准备报告文件
    report = []
    header = f"Created at: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    header += "Filename\tMaxWidth(px)\tCrackPixels\n"
    report.append(header)

    # 统计处理结果
    processed_count = 0
    error_count = 0

    # 遍历输入目录
    for filename in os.listdir(input_dir):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            # 处理单个文件
            width, pixels = process_single_image(input_path, output_path)

            if width is not None and pixels is not None:
                # 记录到报告
                report_line = f"{filename}\t{width:.2f}\t{pixels}\n"
                report.append(report_line)
                processed_count += 1
                print(f"成功处理: {filename}")
            else:
                error_count += 1

    # 保存报告文件
    with open(report_path, 'w') as f:
        f.writelines(report)

    # 打印汇总统计
    print("\n处理完成:")
    print(f"√ 成功处理: {processed_count} 文件")
    print(f"× 处理失败: {error_count} 文件")
    print(f"结果目录: {os.path.abspath(output_dir)}")
    print(f"报告文件: {os.path.abspath(report_path)}")


# 配置固定路径
INPUT_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_tuilipng"
OUTPUT_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_zuidayuan\tuili"
REPORT_PATH = r"C:\Users\JustinBieber\mmsegmentation\tuili_report.txt"

if __name__ == "__main__":
    print("=== 开始批量裂缝测量 ===")
    print(f"输入目录: {INPUT_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")

    batch_process(INPUT_DIR, OUTPUT_DIR, REPORT_PATH)

# 其他函数保持不变...

# import cv2
# import numpy as np
#
#
# def variable_circle_algorithm(input_path, output_path):
#     # 读取图像并二值化
#     image = cv2.imread(input_path, cv2.IMREAD_GRAYSCALE)
#     _, binary = cv2.threshold(image, 127, 255, cv2.THRESH_BINARY)
#
#     # 连通域分析
#     num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary, connectivity=8)
#
#     max_diameter = 0
#     best_circle = (0, 0, 0)  # (x, y, radius)
#
#     # 处理每个连通域（跳过背景）
#     for label in range(1, num_labels):
#         # 创建当前连通域的掩膜
#         mask = np.uint8(labels == label) * 255
#
#         # 计算距离变换
#         dist_transform = cv2.distanceTransform(mask, cv2.DIST_L2, 3)
#
#         # 找到最大内切圆
#         _, max_radius, _, max_loc = cv2.minMaxLoc(dist_transform)
#         current_diameter = max_radius * 2
#
#         # 更新最大宽度（添加类型转换）
#         if current_diameter > max_diameter:
#             max_diameter = current_diameter
#             best_circle = (
#                 int(max_loc[0]),  # X坐标转整型
#                 int(max_loc[1]),  # Y坐标转整型
#                 int(round(max_radius))  # 半径四舍五入取整
#             )
#
#     # 可视化结果
#     result = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
#     cv2.circle(result,
#                (best_circle[0], best_circle[1]),
#                best_circle[2],  # 使用整数半径
#                (0, 0, 255), 2)
#
#     # 添加文字标注
#     cv2.putText(result, f"Max Width: {max_diameter:.1f}px",
#                 (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
#                 0.8, (0, 255, 0), 2)
#
#     # 保存结果
#     cv2.imwrite(output_path, result)
#     return max_diameter
#
#
# # 使用示例
# input_image = r"C:\Users\JustinBieber\mmsegmentation\z_erzhihua\17.png"
# output_image = r"C:\Users\JustinBieber\mmsegmentation\z_zuidayuan\xihua17.png"
# max_width = variable_circle_algorithm(input_image, output_image)
#
# print(f"最大裂缝宽度为：{max_width} 像素")
# print(f"结果已保存至：{output_image}")