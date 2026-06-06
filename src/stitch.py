"""
图像拼接引擎模块
- 透视变换与画布计算
- 三种图像融合策略：
  1. 直接拼接（无融合）
  2. 线性渐变融合
  3. 多频段融合（Laplacian Pyramid Blending）
- 多图顺序拼接流水线
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from feature_match import FeatureMatcher


class ImageStitcher:
    """全景图像拼接器"""

    def __init__(self, blend_method: str = "multi_band"):
        """
        Args:
            blend_method: 融合方式
                - "none": 直接覆盖
                - "linear": 线性渐变融合
                - "multi_band": 多频段融合（金字塔融合）
        """
        self.blend_method = blend_method
        self.matcher = FeatureMatcher()

    def stitch_pair(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        H: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        拼接两张图像

        Args:
            img1: 待拼接的源图像
            img2: 基准目标图像
            H: 单应性矩阵 (img1 → img2)，为 None 则自动计算

        Returns:
            (拼接结果, 单应性矩阵)
        """
        if H is None:
            H, _, _, _, _ = self.matcher.match(img1, img2)

        h1, w1 = img1.shape[:2]
        h2, w2 = img2.shape[:2]

        # 计算 img1 四个角在 img2 坐标系中的位置
        corners = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
        transformed = cv2.perspectiveTransform(corners, H).reshape(-1, 2)

        # 计算拼接画布范围
        all_corners = np.concatenate([
            transformed,
            np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]])
        ])

        x_min, y_min = np.int32(all_corners.min(axis=0))
        x_max, y_max = np.int32(all_corners.max(axis=0))
        canvas_w = x_max - x_min
        canvas_h = y_max - y_min

        # 平移矩阵（将负坐标移到画布内）
        T = np.array([[1, 0, -x_min], [0, 1, -y_min], [0, 0, 1]], dtype=np.float64)
        H_translated = T @ H

        # 透视变换 img1
        warped = cv2.warpPerspective(
            img1, H_translated, (canvas_w, canvas_h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(0, 0, 0)
        )

        # 创建 img2 在画布中的掩码
        mask_warped = (warped.sum(axis=2) > 0).astype(np.uint8) * 255

        # img2 直接放入画布对应位置
        canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
        y2_start = -y_min
        x2_start = -x_min
        canvas[y2_start:y2_start + h2, x2_start:x2_start + w2] = img2

        # 创建 img2 区域的掩码
        mask_base = np.zeros((canvas_h, canvas_w), dtype=np.uint8)
        mask_base[y2_start:y2_start + h2, x2_start:x2_start + w2] = 255

        # 根据融合策略混合
        if self.blend_method == "none":
            result = canvas.copy()
            # 只在 warped 非零区域覆盖
            result[mask_warped > 0] = warped[mask_warped > 0]

        elif self.blend_method == "linear":
            result = self._linear_blend(canvas, warped, mask_base, mask_warped)

        elif self.blend_method == "multi_band":
            result = self._multi_band_blend(canvas, warped, mask_base, mask_warped)

        else:
            raise ValueError(f"不支持的融合方式: {self.blend_method}")

        return result, H

    def _linear_blend(
        self,
        img_base: np.ndarray,
        img_warped: np.ndarray,
        mask_base: np.ndarray,
        mask_warped: np.ndarray
    ) -> np.ndarray:
        """线性渐变融合：在重叠区域计算距离权重"""
        overlap = (mask_base > 0) & (mask_warped > 0)

        # 计算重叠区域中每个像素到各自边界的距离
        dist_base = cv2.distanceTransform(
            (mask_base > 0).astype(np.uint8), cv2.DIST_L2, 5
        )
        dist_warped = cv2.distanceTransform(
            (mask_warped > 0).astype(np.uint8), cv2.DIST_L2, 5
        )

        # 归一化权重
        total_dist = dist_base + dist_warped + 1e-6
        weight_base = dist_base / total_dist
        weight_warped = dist_warped / total_dist

        # 加权融合
        result = img_base.copy().astype(np.float32)
        result[overlap] = (
            img_base[overlap].astype(np.float32) * weight_base[overlap, np.newaxis] +
            img_warped[overlap].astype(np.float32) * weight_warped[overlap, np.newaxis]
        )

        # 非重叠区域
        only_warped = (mask_warped > 0) & (mask_base == 0)
        result[only_warped] = img_warped[only_warped].astype(np.float32)

        return np.clip(result, 0, 255).astype(np.uint8)

    def _multi_band_blend(
        self,
        img_base: np.ndarray,
        img_warped: np.ndarray,
        mask_base: np.ndarray,
        mask_warped: np.ndarray,
        levels: int = 4
    ) -> np.ndarray:
        """
        多频段融合（Laplacian Pyramid Blending）
        在不同频率层级上分别融合，避免拼接缝和重影
        """
        # 确保尺寸是 2^levels 的倍数
        h, w = img_base.shape[:2]
        new_h = (h // (2 ** levels)) * (2 ** levels)
        new_w = (w // (2 ** levels)) * (2 ** levels)

        if new_h != h or new_w != w:
            img_base = cv2.resize(img_base, (new_w, new_h))
            img_warped = cv2.resize(img_warped, (new_w, new_h))
            mask_base = cv2.resize(mask_base, (new_w, new_h))
            mask_warped = cv2.resize(mask_warped, (new_w, new_h))

        # 对每个通道分别处理
        result_channels = []
        for c in range(3):
            # 构建 Laplacian 金字塔
            gp_a = self._gaussian_pyramid(img_base[:, :, c], levels)
            gp_b = self._gaussian_pyramid(img_warped[:, :, c], levels)
            lp_a = self._laplacian_from_gaussian(gp_a)
            lp_b = self._laplacian_from_gaussian(gp_b)

            # 掩码高斯金字塔
            gp_mask = self._gaussian_pyramid(
                (mask_warped > 0).astype(np.float32), levels
            )

            # 每层融合（la, lb 都是 2D 单通道，gm 也是 2D）
            blended_pyramid = []
            for la, lb, gm in zip(lp_a, lp_b, gp_mask):
                # 确保尺寸匹配
                if la.shape != lb.shape:
                    h = min(la.shape[0], lb.shape[0])
                    w = min(la.shape[1], lb.shape[1])
                    la = la[:h, :w]
                    lb = lb[:h, :w]
                if gm.shape != la.shape:
                    gm = gm[:la.shape[0], :la.shape[1]]
                blended = la * (1 - gm) + lb * gm
                blended_pyramid.append(blended)

            # 重建
            result_c = self._reconstruct_from_laplacian(blended_pyramid)
            result_channels.append(result_c)

        result = np.stack(result_channels, axis=2)
        result = np.clip(result, 0, 255).astype(np.uint8)

        # 如果尺寸被修改，恢复原尺寸
        if new_h != h or new_w != w:
            result = cv2.resize(result, (w, h))

        return result

    def _gaussian_pyramid(self, img: np.ndarray, levels: int) -> List[np.ndarray]:
        """构建高斯金字塔"""
        pyramid = [img.astype(np.float32)]
        for _ in range(levels - 1):
            img = cv2.pyrDown(img)
            pyramid.append(img.astype(np.float32))
        return pyramid

    def _laplacian_from_gaussian(self, gaussian_pyr: List[np.ndarray]) -> List[np.ndarray]:
        """从高斯金字塔构建拉普拉斯金字塔"""
        laplacian = []
        for i in range(len(gaussian_pyr) - 1):
            expanded = cv2.pyrUp(gaussian_pyr[i + 1])
            # 确保尺寸匹配
            h, w = gaussian_pyr[i].shape[:2]
            expanded = expanded[:h, :w]
            laplacian.append(gaussian_pyr[i] - expanded)
        laplacian.append(gaussian_pyr[-1])  # 最顶层直接保留
        return laplacian

    def _reconstruct_from_laplacian(self, laplacian_pyr: List[np.ndarray]) -> np.ndarray:
        """从拉普拉斯金字塔重建图像"""
        result = laplacian_pyr[-1]
        for i in range(len(laplacian_pyr) - 2, -1, -1):
            result = cv2.pyrUp(result)
            h, w = laplacian_pyr[i].shape[:2]
            result = result[:h, :w] + laplacian_pyr[i]
        return result

    def stitch_sequence(self, images: List[np.ndarray]) -> np.ndarray:
        """
        顺序拼接多张图像

        策略：从左到右依次拼接，每步选择下一张与当前全景图重叠最大的图像

        Args:
            images: 按顺序排列的图像列表

        Returns:
            最终全景图
        """
        if len(images) < 2:
            raise ValueError("至少需要 2 张图像")

        print(f"\n{'='*50}")
        print(f"开始拼接 {len(images)} 张图像 | 融合方式: {self.blend_method}")
        print(f"{'='*50}")

        result = images[0]
        for i in range(1, len(images)):
            print(f"\n--- 拼接第 {i}/{len(images)-1} 对 ---")
            result, H = self.stitch_pair(images[i], result)
            print(f"  当前全景尺寸: {result.shape[1]}×{result.shape[0]}")

        print(f"\n{'='*50}")
        print(f"拼接完成! 最终尺寸: {result.shape[1]}×{result.shape[0]}")
        print(f"{'='*50}")

        return result
