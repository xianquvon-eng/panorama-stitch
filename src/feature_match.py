"""
特征提取与图像配准模块
- SIFT 特征点检测
- FLANN 快速最近邻匹配
- Lowe's ratio test 过滤误匹配
- RANSAC 鲁棒单应性矩阵估计
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional


class FeatureMatcher:
    """图像特征提取与匹配器"""

    def __init__(self, feature_type: str = "SIFT", max_features: int = 2000):
        """
        初始化特征提取器

        Args:
            feature_type: 特征类型 ("SIFT" | "ORB")
            max_features: 最大特征点数量
        """
        self.feature_type = feature_type
        self.max_features = max_features

        if feature_type == "SIFT":
            self.detector = cv2.SIFT_create(nfeatures=max_features)
        elif feature_type == "ORB":
            self.detector = cv2.ORB_create(nfeatures=max_features)
        else:
            raise ValueError(f"不支持的特征类型: {feature_type}")

        # FLANN 参数
        if feature_type == "SIFT":
            FLANN_INDEX_KDTREE = 1
            self.flann_index = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
        else:  # ORB 用 LSH
            FLANN_INDEX_LSH = 6
            self.flann_index = dict(
                algorithm=FLANN_INDEX_LSH,
                table_number=6,
                key_size=12,
                multi_probe_level=1
            )
        self.flann_search = dict(checks=50)
        self.matcher = cv2.FlannBasedMatcher(self.flann_index, self.flann_search)

    def detect_and_compute(self, img: np.ndarray) -> Tuple[List, np.ndarray]:
        """
        检测关键点并计算描述子

        Returns:
            (keypoints, descriptors)
        """
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img
        return self.detector.detectAndCompute(gray, None)

    def match(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        ratio_thresh: float = 0.75
    ) -> Tuple[np.ndarray, List, float]:
        """
        对两张图像进行特征匹配，估计单应性矩阵

        Args:
            img1: 源图像
            img2: 目标图像
            ratio_thresh: Lowe's ratio test 阈值（越小越严格）

        Returns:
            (单应性矩阵 H, 优质匹配列表, 匹配精度)
        """
        kp1, des1 = self.detect_and_compute(img1)
        kp2, des2 = self.detect_and_compute(img2)

        if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
            raise ValueError(f"特征点不足: img1={len(des1) if des1 is not None else 0}, "
                           f"img2={len(des2) if des2 is not None else 0}")

        # KNN 匹配
        raw_matches = self.matcher.knnMatch(des1, des2, k=2)

        # Lowe's ratio test
        good_matches = []
        for match_pair in raw_matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < ratio_thresh * n.distance:
                    good_matches.append(m)

        match_accuracy = len(good_matches) / len(raw_matches) if raw_matches else 0

        if len(good_matches) < 4:
            raise ValueError(f"有效匹配点不足: {len(good_matches)} (需要 ≥4)")

        # 提取匹配点坐标
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches])
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches])

        # RANSAC 估计单应性矩阵
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        if H is None:
            raise ValueError("单应性矩阵估计失败")

        # 统计内点率
        inlier_ratio = mask.sum() / len(mask) if len(mask) > 0 else 0

        print(f"  [特征匹配] 特征点数: {len(kp1)}/{len(kp2)}, "
              f"Ratio test 过滤后: {len(good_matches)}, "
              f"RANSAC 内点率: {inlier_ratio:.1%}")

        return H, good_matches, match_accuracy, kp1, kp2

    def draw_matches(
        self,
        img1: np.ndarray,
        img2: np.ndarray,
        matches: List,
        max_draw: int = 50,
        output_path: Optional[str] = None
    ) -> np.ndarray:
        """绘制匹配可视化"""
        kp1, _ = self.detect_and_compute(img1)
        kp2, _ = self.detect_and_compute(img2)

        display = cv2.drawMatches(
            img1, kp1, img2, kp2,
            matches[:max_draw], None,
            matchColor=(0, 255, 0),
            singlePointColor=(255, 0, 0),
            flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
        )

        if output_path:
            cv2.imwrite(output_path, display)
            print(f"  [可视化] 匹配结果已保存至 {output_path}")

        return display


def compute_homography_and_inliers(
    img1: np.ndarray,
    img2: np.ndarray,
    ratio_thresh: float = 0.75
) -> Tuple[np.ndarray, float]:
    """
    便捷函数：计算两张图像之间的单应性矩阵

    Returns:
        (H 矩阵, 匹配精度)
    """
    matcher = FeatureMatcher()
    H, _, accuracy, _, _ = matcher.match(img1, img2, ratio_thresh)
    return H, accuracy
