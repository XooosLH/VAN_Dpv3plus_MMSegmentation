import numpy as np

# 定义24种单像素连接模式（示例部分）
PATTERNS = {
    # 水平方向（左到右）
    "horizontal_lr": np.array([
        [0, 0, 0],
        [1, 1, 1],  # P1, P2, P3
        [0, 0, 0]
    ], dtype=np.uint8),

    # 垂直方向（上到下）
    "vertical_ud": np.array([
        [0, 1, 0],
        [0, 1, 0],
        [0, 1, 0]
    ], dtype=np.uint8),

    # 其他模式（需补充完整24种）
    # ...
}


def get_patterns():
    """返回所有预定义模式"""
    return PATTERNS