import os
import mmcv
import numpy as np
from mmseg.apis import init_model, inference_model

# ------------------- 配置区域 -------------------
config_path = r'C:\Users\JustinBieber\mmsegmentation\configs\deeplabv3plus\deeplabv3plus_r50-d8_4xb4-80k_crack-512x512_3_12.py'  # 模型配置文件路径
checkpoint_path = r'C:\Users\JustinBieber\mmsegmentation\work_dirs\deeplabv3plus_r50-d8_4xb4-80k_crack-512x512_3_12\best_mIoU_iter_32000.pth'  # 模型权重路径
input_dir = r'C:\Users\JustinBieber\mmsegmentation\data\my_dataset\images\test'  # 输入图片目录
output_dir = r'F:\dp3plus'  # 输出掩膜目录
device = 'cuda:0'  # 推理设备（'cpu' 或 'cuda:0'）


# ----------------------------------------------

def main():
    # 初始化模型
    model = init_model(config_path, checkpoint_path, device=device)

    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)

    # 遍历输入目录中的所有图片
    img_list = os.listdir(input_dir)
    for idx, img_name in enumerate(img_list):
        img_path = os.path.join(input_dir, img_name)
        print(f'Processing [{idx + 1}/{len(img_list)}]: {img_name}')

        # 读取图片
        img = mmcv.imread(img_path, channel_order='rgb')  # 确保通道顺序为 RGB

        # 推理
        result = inference_model(model, img)

        # 提取掩膜数据（形状 HxW，值为类别ID）
        mask = result.pred_sem_seg.data[0].cpu().numpy().astype(np.uint8)

        # 保存掩膜（文件名与输入一致，格式为PNG）
        output_path = os.path.join(output_dir, os.path.splitext(img_name)[0] + '.png')
        mmcv.imwrite(mask, output_path)


if __name__ == '__main__':
    main()