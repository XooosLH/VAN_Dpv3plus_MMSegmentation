import os
import cv2
import numpy as np
import pandas as pd
from datetime import datetime
from openpyxl import Workbook
from openpyxl.utils import get_column_letter
from openpyxl.styles import Font, PatternFill


def calculate_and_export_pixel_stats(folder_path, threshold, output_file=None):
    """
    统计灰度图低像素占比并导出到Excel
    :param folder_path: 图像文件夹路径
    :param threshold: 像素阈值(0-255)
    :param output_file: Excel输出路径 (默认: 自动生成文件名)
    :return: 包含统计结果的DataFrame
    """
    # 验证阈值有效性
    if not 0 <= threshold <= 255:
        raise ValueError("阈值必须在0-255范围内")

    # 支持的图像格式
    valid_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff']

    # 收集结果
    results = []
    for filename in os.listdir(folder_path):
        if any(filename.lower().endswith(ext) for ext in valid_exts):
            path = os.path.join(folder_path, filename)
            img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

            if img is None:
                print(f"警告: 跳过无法读取的图像: {filename}")
                continue

            # 计算统计值
            total = img.size
            low_count = np.sum(img < threshold)
            ratio = low_count / total

            results.append({
                "文件名": filename,
                "图像尺寸": f"{img.shape[1]}×{img.shape[0]}",
                "总像素": total,
                "低像素数": low_count,
                "占比": ratio,
                "低像素占比 (%)": round(ratio * 100, 2)
            })

    # 创建DataFrame
    df = pd.DataFrame(results)
    if df.empty:
        print("未找到有效图像文件")
        return pd.DataFrame()

    # 按文件名排序
    df.sort_values(by="文件名", inplace=True)

    # 添加汇总行
    total_imgs = len(df)
    avg_percentage = df["低像素占比 (%)"].mean()
    summary_row = pd.DataFrame({
        "文件名": ["汇总统计"],
        "图像尺寸": [f"{total_imgs}张图像"],
        "总像素": [df["总像素"].sum()],
        "低像素数": [df["低像素数"].sum()],
        "占比": [df["低像素数"].sum() / df["总像素"].sum()],
        "低像素占比 (%)": [avg_percentage]
    })
    df = pd.concat([df, summary_row], ignore_index=True)

    # 自动生成输出文件名
    if output_file is None:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_file = os.path.join(folder_path, f"PixelStats_T{threshold}_{timestamp}.xlsx")

    # 导出到Excel (使用openpyxl引擎)
    with pd.ExcelWriter(output_file, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name="像素统计", index=False)

        # 获取工作表对象进行样式设置
        workbook = writer.book
        worksheet = writer.sheets["像素统计"]

        # 设置列宽和格式
        col_settings = [
            ("文件名", 40),
            ("图像尺寸", 15),
            ("总像素", 15),
            ("低像素数", 15),
            ("占比", 15),
            ("低像素占比 (%)", 20)
        ]

        for i, (header, width) in enumerate(col_settings, 1):
            col_letter = get_column_letter(i)
            worksheet.column_dimensions[col_letter].width = width

            # 设置标题格式
            cell = worksheet[f"{col_letter}1"]
            cell.font = Font(bold=True)
            cell.fill = PatternFill(start_color="DDEBF7", end_color="DDEBF7", fill_type="solid")

        # 设置百分比格式
        for i in range(2, len(df) + 2):
            worksheet[f"E{i}"].number_format = '0.0000'
            worksheet[f"F{i}"].number_format = '0.00'

        # 设置汇总行格式
        if not df.empty:
            last_row = len(df)
            for cell in worksheet[f"A{last_row}:F{last_row}"][0]:
                cell.font = Font(bold=True, color="FFFFFF")
                cell.fill = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")

    print(f"统计完成! 结果已导出到: {output_file}")
    return df


# 使用示例
if __name__ == "__main__":
    # 用户配置
    FOLDER = r"C:\Users\JustinBieber\Desktop\15percent2"  # 替换为你的图片文件夹路径
    THRESHOLD = 50  # 像素阈值
    OUTPUT_FILE = "custom_name.xlsx"  # 可选自定义输出文件名

    # 执行统计并导出
    results_df = calculate_and_export_pixel_stats(
        folder_path=FOLDER,
        threshold=THRESHOLD,
        output_file=OUTPUT_FILE
    )

    # 在控制台展示样本结果
    if not results_df.empty:
        print("\n预览数据:")
        print(results_df.head())