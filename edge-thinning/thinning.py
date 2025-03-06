import numpy as np
from .preprocess import compute_gradients
from .patterns import get_patterns
from .utils import find_p2, apply_mask


class EdgeThinner:
    def __init__(self):
        self.patterns = get_patterns()

    def thin(self, gray_image):
        M, N = gray_image.shape
        thinned = np.zeros_like(gray_image)
        visited = np.zeros_like(gray_image, dtype=bool)
        magnitude, direction = compute_gradients(gray_image)

        for i in range(M):
            for j in range(N):
                if gray_image[i, j] > 0 and not visited[i, j]:
                    edge_points = self._track_edge((i, j), gray_image, visited, direction)
                    if edge_points:
                        thinned[edge_points] = 255
                        mask_size = self._calculate_mask_size(edge_points)
                        apply_mask(gray_image, edge_points, mask_size)
        return thinned

    def _track_edge(self, P1, gray_image, visited, direction):
        """追踪单条边缘"""
        edge_points = [P1]
        visited[P1] = True
        P2 = find_p2(gray_image, P1, visited)
        if not P2:
            return []
        edge_points.append(P2)
        # 后续逻辑（需补充P3及连接模式判断）
        return edge_points

    def _calculate_mask_size(self, edge_points):
        """根据边缘最大宽度计算掩膜大小"""
        return 3  # 示例值，需根据实际计算