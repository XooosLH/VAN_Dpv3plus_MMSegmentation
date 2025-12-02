import cv2
import numpy as np
import matplotlib.pyplot as plt


def variable_circle_algorithm(segmentation_result):
    """
    变圆算法：计算裂缝的最大宽度
    参数:
        segmentation_result: 二值图像，包含裂缝区域
    返回:
        最大裂缝宽度
    """
    # 获取裂缝区域的连通域
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(segmentation_result)

    max_crack_width = 0

    # 遍历每一个连通域
    for i in range(1, num_labels):  # 0 是背景，不需要处理
        # 获取连通域的边界矩形
        x, y, w, h, area = stats[i]

        # 提取该连通域区域
        crack_region = (labels == i).astype(np.uint8)

        # 获取连通域的所有点坐标
        points = np.column_stack(np.where(crack_region > 0))

        # 对该区域进行网格划分
        rect_points = np.array([[x, y], [x + w, y], [x, y + h], [x + w, y + h]])  # 获取矩形四角坐标

        # 逐点计算内切圆的半径，直到与裂缝边界相切
        for point in points:
            center = point
            radius = 1  # 初始半径
            max_radius = 0

            while True:
                # 绘制一个内切圆
                circle = np.zeros_like(crack_region)
                cv2.circle(circle, tuple(center), radius, 1, -1)

                # 判断圆是否与裂缝区域相交
                intersection = np.logical_and(circle, crack_region)

                if np.sum(intersection) == 0:  # 没有交集，说明圆超出了裂缝区域
                    break
                else:
                    max_radius = radius
                    radius += 1  # 增大圆的半径

            # 记录最大半径
            if max_radius > max_crack_width:
                max_crack_width = max_radius

    # 最大宽度是最大半径的两倍
    return max_crack_width * 2


# 加载二值化裂缝图像
image = cv2.imread('../z_tuilipng/37.png', cv2.IMREAD_GRAYSCALE)

# 假设输入图像已经是二值图像（裂缝为 1，背景为 0）
segmentation_result = image

# 调用变圆算法计算裂缝最大宽度
max_width = variable_circle_algorithm(segmentation_result)
print(f"裂缝的最大宽度: {max_width} 像素")

# 可视化结果
plt.imshow(segmentation_result, cmap='gray')
plt.title(f"最大裂缝宽度: {max_width} 像素")
plt.show()
