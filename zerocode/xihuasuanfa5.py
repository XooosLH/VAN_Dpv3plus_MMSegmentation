import cv2
import numpy as np
import sys
import os

# 固定参数设置
INPUT_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_zeroyinshehuidu"  # 输入文件夹路径
OUTPUT_DIR = r"C:\Users\JustinBieber\mmsegmentation\z_xihuasuanfa"  # 输出文件夹路径
THRESHOLD = 170  # 亮度阈值
MAX_ITER = 1  # 最大迭代次数


def process_image(input_path: str, output_path: str) -> bool:
    """处理单个图像并保存结果"""
    try:
        img = cv2.imread(input_path, cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError("无法读取图像文件")

        # 通道分离处理
        if img.ndim == 2:
            gray = img
            alpha = None
        elif img.ndim == 3 and img.shape[2] == 4:
            b, g, r, a = cv2.split(img)
            gray = b
            alpha = a
        else:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            alpha = None

        # 图像处理流程
        processed = remove_outline(gray, THRESHOLD, MAX_ITER)
        # processed = keep_largest_component(processed)

        # 重建输出图像
        output = cv2.merge([processed, processed, processed, alpha]) if alpha else processed

        if not cv2.imwrite(output_path, output):
            raise ValueError("无法写入输出文件")

        return True

    except Exception as e:
        print(f"处理失败 [{os.path.basename(input_path)}]: {str(e)}", file=sys.stderr)
        return False


def batch_process():
    """批量处理整个文件夹"""
    # 创建输出目录
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # 统计处理结果
    success_count = 0
    fail_count = 0

    # 遍历所有PNG文件
    for filename in os.listdir(INPUT_DIR):
        if filename.lower().endswith('.png'):
            input_path = os.path.join(INPUT_DIR, filename)
            output_path = os.path.join(OUTPUT_DIR, filename)

            if process_image(input_path, output_path):
                success_count += 1
                print(f"成功处理: {filename}")
            else:
                fail_count += 1

    # 输出最终报告
    print("\n处理完成报告:")
    print(f"√ 成功处理: {success_count} 文件")
    print(f"× 处理失败: {fail_count} 文件")
    print(f"输入目录: {os.path.abspath(INPUT_DIR)}")
    print(f"输出目录: {os.path.abspath(OUTPUT_DIR)}")


# 以下核心算法保持不变
def remove_outline(gray: np.ndarray, threshold: int, max_iter: int) -> np.ndarray:
    result = gray.copy()
    kernel = np.ones((3, 3), np.uint8)

    for _ in range(max_iter):
        mask = result > 0
        eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
        border = mask & (~eroded.astype(bool))
        high_border = border & (result > threshold)

        if not high_border.any():
            break

        result[high_border] = 0

    return result


def keep_largest_component(gray: np.ndarray) -> np.ndarray:
    mask = (gray > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)

    if num <= 1:
        return gray

    largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return np.where(labels == largest, gray, 0)


if __name__ == "__main__":
    # 直接开始处理流程
    print("=== 开始自动处理 ===")
    print(f"配置参数:")
    print(f"亮度阈值: {THRESHOLD}")
    print(f"最大迭代: {MAX_ITER}")

    batch_process()
# import cv2
# import numpy as np
# import argparse
# import sys
# import os
#
#
# def remove_outline(gray: np.ndarray, threshold: int = 200, max_iter: int = 10) -> np.ndarray:
#     """Iteratively set bright border pixels (value > threshold) to 0."""
#     result = gray.copy()
#     kernel = np.ones((3, 3), np.uint8)
#
#     for _ in range(max_iter):
#         # Binary mask of current object
#         mask = result > 0
#         # Erode to get interior pixels
#         eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
#         # Border pixels are mask minus eroded mask
#         border = mask & (~eroded.astype(bool))
#         # High‑value border pixels to remove
#         high_border = border & (result > threshold)
#
#         if not high_border.any():
#             break  # No more bright outline pixels
#
#         result[high_border] = 0  # Peel one pixel layer
#
#     return result
#
#
# def keep_largest_component(gray: np.ndarray) -> np.ndarray:
#     """Keep only the largest connected component (object) and remove small fragments."""
#     mask = (gray > 0).astype(np.uint8)
#     num, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
#
#     if num <= 1:  # No foreground found or only background
#         return gray
#
#     # stats rows: [label 0 (background), label 1, ...]
#     largest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
#     keep = labels == largest
#
#     output = np.zeros_like(gray)
#     output[keep] = gray[keep]
#     return output
#
#
# def main():
#     parser = argparse.ArgumentParser(
#         description="Remove bright outline pixels from a grayscale PNG image.")
#     parser.add_argument("input", help="Input PNG file path")
#     parser.add_argument("output", help="Output PNG file path")
#     parser.add_argument("--threshold", type=int, default=170,
#                         help="Grayscale threshold above which pixels are considered bright (default: 200)")
#     parser.add_argument("--max_iter", type=int, default=3,
#                         help="Maximum iterations of outline peeling (default: 10)")
#     args = parser.parse_args()
#
#     # Load image (unchanged to keep channels)
#     img = cv2.imread(args.input, cv2.IMREAD_UNCHANGED)
#     if img is None:
#         print("Error: unable to load input image.", file=sys.stderr)
#         sys.exit(1)
#
#     # Separate grayscale and alpha if needed
#     if img.ndim == 2:  # Grayscale only
#         gray = img
#         alpha = None
#     elif img.ndim == 3 and img.shape[2] == 4:  # BGRA
#         b, g, r, a = cv2.split(img)
#         gray = b  # Assume grayscale stored in B channel (all channels identical)
#         alpha = a
#     else:  # Color image – convert to grayscale
#         gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
#         alpha = None
#
#     # Remove bright outline and keep main object
#     processed = remove_outline(gray, threshold=args.threshold, max_iter=args.max_iter)
#     # processed = keep_largest_component(processed)
#
#     # Re‑assemble output image
#     if alpha is not None:
#         output = cv2.merge([processed, processed, processed, alpha])
#     else:
#         output = processed
#
#     # Save
#     if not cv2.imwrite(args.output, output):
#         print("Error: failed to save output image.", file=sys.stderr)
#         sys.exit(1)
#
#     print(f"Saved cleaned image to {args.output}")
#
#
# if __name__ == "__main__":
#     main()
#
# # python zerocode/xihuasuanfa.py C:\Users\JustinBieber\mmsegmentation\z_zeroyinshehuidu\274.png C:\Users\JustinBieber\mmsegmentation\z_xihuasuanfa\274.png
#
