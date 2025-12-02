# 灰度png图片二值化
import cv2
import os

# 输入和输出文件夹路径
input_folder = r"F:\dp3plus"
output_folder = r"F:\dp3plus"

# 创建输出文件夹（如果不存在）
os.makedirs(output_folder, exist_ok=True)

# 遍历输入文件夹中的所有PNG文件
for filename in os.listdir(input_folder):
    if filename.endswith(".png"):
        # 读取灰度图像（直接以灰度模式加载）
        img_path = os.path.join(input_folder, filename)
        gray_img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

        # 二值化处理：非零像素设为255，0值保留
        _, binary_img = cv2.threshold(gray_img, 0, 255, cv2.THRESH_BINARY)

        # 保存结果
        output_path = os.path.join(output_folder, filename)
        cv2.imwrite(output_path, binary_img)