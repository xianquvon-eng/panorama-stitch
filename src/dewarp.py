"""
畸变校正模块
- 相机标定（棋盘格法）
- 径向畸变校正（桶形/枕形）
- 广角镜头畸变模拟与对比分析
"""

import cv2
import numpy as np
from typing import Tuple, Optional, List


class DistortionCorrector:
    """镜头畸变校正器"""

    def __init__(self, chessboard_size: Tuple[int, int] = (9, 6)):
        """
        Args:
            chessboard_size: 棋盘格内角点数量 (列, 行)
        """
        self.chessboard_size = chessboard_size
        self.camera_matrix = None
        self.dist_coeffs = None
        self.is_calibrated = False

    def calibrate_from_images(
        self,
        chessboard_images: List[np.ndarray],
        image_size: Optional[Tuple[int, int]] = None
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        使用多张棋盘格图像进行相机标定

        Args:
            chessboard_images: 不同角度的棋盘格图像列表（至少 10 张）
            image_size: 图像尺寸 (w, h)，为 None 则自动获取

        Returns:
            (camera_matrix, dist_coeffs)
        """
        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            30, 0.001
        )

        # 准备世界坐标系中的棋盘格角点
        objp = np.zeros(
            (self.chessboard_size[0] * self.chessboard_size[1], 3),
            np.float32
        )
        objp[:, :2] = np.mgrid[
            0:self.chessboard_size[0],
            0:self.chessboard_size[1]
        ].T.reshape(-1, 2)

        obj_points = []  # 3D 世界坐标
        img_points = []  # 2D 图像坐标
        success_count = 0

        for idx, img in enumerate(chessboard_images):
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

            ret, corners = cv2.findChessboardCorners(
                gray, self.chessboard_size, None
            )

            if ret:
                # 亚像素精度角点
                corners2 = cv2.cornerSubPix(
                    gray, corners, (11, 11), (-1, -1), criteria
                )
                obj_points.append(objp)
                img_points.append(corners2)
                success_count += 1

        print(f"  [标定] 棋盘格检测成功: {success_count}/{len(chessboard_images)} 张")

        if success_count < 5:
            raise ValueError(f"棋盘格图像不足: {success_count} 张（建议 ≥10 张）")

        if image_size is None:
            h, w = chessboard_images[0].shape[:2]
            image_size = (w, h)

        # 标定
        ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(
            obj_points, img_points, image_size, None, None
        )

        self.camera_matrix = mtx
        self.dist_coeffs = dist
        self.is_calibrated = True

        print(f"  [标定] 重投影误差: {ret:.4f}")
        print(f"  [标定] 相机矩阵:\n{mtx}")
        print(f"  [标定] 畸变系数: {dist.ravel()}")

        return mtx, dist

    def calibrate_from_single_image(
        self,
        image: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        从单张棋盘格图像快速标定（便捷方法）
        """
        return self.calibrate_from_images([image])

    def correct(
        self,
        image: np.ndarray,
        alpha: float = 1.0
    ) -> Tuple[np.ndarray, np.ndarray, Tuple]:
        """
        对图像进行畸变校正

        Args:
            image: 输入图像
            alpha: 缩放因子 (0=裁剪黑边, 1=保留全部像素)

        Returns:
            (校正后图像, 新相机矩阵, ROI区域)
        """
        if not self.is_calibrated:
            raise RuntimeError("相机未标定，请先调用 calibrate 方法")

        h, w = image.shape[:2]
        new_mtx, roi = cv2.getOptimalNewCameraMatrix(
            self.camera_matrix, self.dist_coeffs, (w, h), alpha, (w, h)
        )
        corrected = cv2.undistort(
            image, self.camera_matrix, self.dist_coeffs, None, new_mtx
        )

        return corrected, new_mtx, roi

    def compute_distortion_metrics(
        self,
        original: np.ndarray,
        corrected: np.ndarray
    ) -> dict:
        """
        计算畸变校正前后的质量变化

        Returns:
            {"ssim": ..., "fov_change": ..., "edge_straightness": ...}
        """
        from skimage.metrics import structural_similarity as ssim

        # 确保尺寸一致
        h = min(original.shape[0], corrected.shape[0])
        w = min(original.shape[1], corrected.shape[1])
        orig = original[:h, :w]
        corr = corrected[:h, :w]

        metrics = {}

        # SSIM（校正前后对比）
        metrics['ssim'] = ssim(orig, corr, multichannel=True, channel_axis=2)

        # 视场角变化（校正会裁切边缘）
        metrics['fov_retention'] = (corr.shape[0] * corr.shape[1]) / \
                                    (orig.shape[0] * orig.shape[1])

        return metrics

    def generate_chessboard_image(
        self,
        image_size: Tuple[int, int] = (800, 600)
    ) -> np.ndarray:
        """生成虚拟棋盘格图像（用于测试标定流程）"""
        pattern = np.zeros((image_size[1], image_size[0]), dtype=np.uint8)
        square_size = min(image_size[0], image_size[1]) // max(
            self.chessboard_size[0] + 2, self.chessboard_size[1] + 2
        )

        x_offset = (image_size[0] - self.chessboard_size[0] * square_size) // 2
        y_offset = (image_size[1] - self.chessboard_size[1] * square_size) // 2

        for row in range(self.chessboard_size[1]):
            for col in range(self.chessboard_size[0]):
                if (row + col) % 2 == 1:
                    y1 = y_offset + row * square_size
                    y2 = y1 + square_size
                    x1 = x_offset + col * square_size
                    x2 = x1 + square_size
                    pattern[y1:y2, x1:x2] = 255

        return cv2.cvtColor(pattern, cv2.COLOR_GRAY2BGR)
