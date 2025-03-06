import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.signal import convolve2d

def binary_to_gray(binary_image):
    """将二值图像转换为灰度图像（基于欧氏距离）"""
    distance = distance_transform_edt(binary_image)
    gray_image = (distance / np.max(distance) * 255).astype(np.uint8)
    return gray_image

def compute_gradients(gray_image):
    """使用Sobel算子计算梯度和方向"""
    sobel_x = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
    sobel_y = np.array([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=np.float32)
    grad_x = convolve2d(gray_image, sobel_x, mode='same')
    grad_y = convolve2d(gray_image, sobel_y, mode='same')
    magnitude = np.sqrt(grad_x**2 + grad_y**2)
    direction = np.arctan2(grad_y, grad_x)  # 弧度值
    return magnitude, direction