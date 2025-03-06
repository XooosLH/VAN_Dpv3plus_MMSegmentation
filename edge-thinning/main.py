import cv2
import numpy as np
from preprocess import binary_to_gray
from thinning import EdgeThinner

# 示例：处理二值图像
binary_image = cv2.imread('input.png', 0)
gray_image = binary_to_gray(binary_image)

# 运行细化算法
thinner = EdgeThinner()
thinned = thinner.thin(gray_image)

# 保存结果
cv2.imwrite('output.png', thinned)