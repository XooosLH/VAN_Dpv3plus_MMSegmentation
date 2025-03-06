import numpy as np

def find_p2(gray_image, P1, visited):
    """根据灰度值找到P2"""
    i, j = P1
    neighbors = [(i+di, j+dj) for di in [-1,0,1] for dj in [-1,0,1] if (di,dj) != (0,0)]
    max_gray = -1
    P2 = None
    for ni, nj in neighbors:
        if 0 <= ni < gray_image.shape[0] and 0 <= nj < gray_image.shape[1]:
            if gray_image[ni, nj] > max_gray and not visited[ni, nj]:
                max_gray = gray_image[ni, nj]
                P2 = (ni, nj)
    if P2:
        visited[P2] = True
    return P2

def apply_mask(image, edge_points, mask_size):
    """掩膜操作：将已处理区域置零"""
    for (i, j) in edge_points:
        i_min = max(0, i - mask_size // 2)
        i_max = min(image.shape[0], i + mask_size // 2 + 1)
        j_min = max(0, j - mask_size // 2)
        j_max = min(image.shape[1], j + mask_size // 2 + 1)
        image[i_min:i_max, j_min:j_max] = 0