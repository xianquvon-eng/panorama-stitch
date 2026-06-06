"""
质量评估模块
- PSNR (峰值信噪比)
- SSIM (结构相似性)
- 拼接缝平滑度
- 多策略对比实验框架
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
import json
import time

try:
    from skimage.metrics import structural_similarity as ssim
    HAS_SKIMAGE = True
except ImportError:
    HAS_SKIMAGE = False


@dataclass
class StitchMetrics:
    """拼接质量指标"""
    psnr: float = 0.0
    ssim: float = 0.0
    seam_smoothness: float = 0.0
    time_ms: float = 0.0
    method: str = ""

    def to_dict(self) -> dict:
        return {
            "psnr": round(self.psnr, 2),
            "ssim": round(self.ssim, 4),
            "seam_smoothness": round(self.seam_smoothness, 2),
            "time_ms": round(self.time_ms, 1),
            "method": self.method
        }


class StitchEvaluator:
    """全景拼接质量评估器"""

    @staticmethod
    def compute_psnr(img: np.ndarray, reference: np.ndarray) -> float:
        """计算峰值信噪比 (PSNR)"""
        if img.shape != reference.shape:
            h = min(img.shape[0], reference.shape[0])
            w = min(img.shape[1], reference.shape[1])
            img = img[:h, :w]
            reference = reference[:h, :w]

        mse = np.mean((img.astype(np.float32) - reference.astype(np.float32)) ** 2)
        if mse < 1e-10:
            return float('inf')
        return float(20 * np.log10(255.0 / np.sqrt(mse)))

    @staticmethod
    def compute_ssim(img: np.ndarray, reference: np.ndarray) -> float:
        """计算结构相似性 (SSIM)"""
        if not HAS_SKIMAGE:
            print("  [警告] scikit-image 未安装，SSIM 不可用")
            return -1.0

        if img.shape != reference.shape:
            h = min(img.shape[0], reference.shape[0])
            w = min(img.shape[1], reference.shape[1])
            img = img[:h, :w]
            reference = reference[:h, :w]

        return float(ssim(img, reference, multichannel=True, channel_axis=2))

    @staticmethod
    def compute_seam_smoothness(
        img: np.ndarray,
        seam_region_width: int = 20
    ) -> float:
        """
        计算拼接缝区域梯度平滑度

        原理：在拼接缝附近计算梯度，梯度越大说明过渡越不自然

        Returns:
            平均梯度幅值（越小越好）
        """
        if len(img.shape) == 3:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        else:
            gray = img

        # Sobel 梯度
        grad_x = cv2.Sobel(gray, cv2.CV_64F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(gray, cv2.CV_64F, 0, 1, ksize=3)
        gradient_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

        # 取中间 seam 区域（通常拼接缝在图像中间）
        h, w = gradient_mag.shape
        x_start = max(0, w // 2 - seam_region_width // 2)
        x_end = min(w, w // 2 + seam_region_width // 2)
        seam_gradient = gradient_mag[:, x_start:x_end]

        return float(np.mean(seam_gradient))

    @staticmethod
    def compute_edge_preservation(
        img: np.ndarray,
        reference: np.ndarray
    ) -> float:
        """
        计算边缘保持度

        边缘保持越好，图像细节保留越完整
        """
        if len(img.shape) == 3:
            img_gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            ref_gray = cv2.cvtColor(reference, cv2.COLOR_BGR2GRAY)
        else:
            img_gray = img
            ref_gray = reference

        img_edges = cv2.Canny(img_gray, 50, 150)
        ref_edges = cv2.Canny(ref_gray, 50, 150)

        if img_edges.shape != ref_edges.shape:
            h = min(img_edges.shape[0], ref_edges.shape[0])
            w = min(img_edges.shape[1], ref_edges.shape[1])
            img_edges = img_edges[:h, :w]
            ref_edges = ref_edges[:h, :w]

        intersection = np.sum((img_edges > 0) & (ref_edges > 0))
        union = np.sum((img_edges > 0) | (ref_edges > 0))

        return float(intersection / union) if union > 0 else 0.0

    def evaluate(
        self,
        result: np.ndarray,
        reference: Optional[np.ndarray] = None,
        method: str = "unknown"
    ) -> StitchMetrics:
        """综合评估拼接结果"""
        metrics = StitchMetrics(method=method)

        if reference is not None:
            metrics.psnr = self.compute_psnr(result, reference)
            metrics.ssim = self.compute_ssim(result, reference)

        metrics.seam_smoothness = self.compute_seam_smoothness(result)
        return metrics


class BlendComparison:
    """融合策略对比实验"""

    def __init__(self, evaluator: Optional[StitchEvaluator] = None):
        self.evaluator = evaluator or StitchEvaluator()
        self.results: Dict[str, StitchMetrics] = {}

    def run_comparison(
        self,
        stitch_methods: Dict[str, Callable],
        images: List[np.ndarray],
        reference: Optional[np.ndarray] = None
    ) -> Dict[str, StitchMetrics]:
        """
        运行融合策略对比实验

        Args:
            stitch_methods: {"方法名": 拼接函数}
            images: 输入图像列表
            reference: 真值全景图（可选）

        Returns:
            {"方法名": StitchMetrics}
        """
        print(f"\n{'='*60}")
        print(f"融合策略对比实验")
        print(f"  图像数量: {len(images)}")
        print(f"  参考真值: {'有' if reference is not None else '无'}")
        print(f"{'='*60}")

        for method_name, stitch_fn in stitch_methods.items():
            print(f"\n  [{method_name}] 运行中...")
            start = time.time()
            result = stitch_fn(images)
            elapsed = (time.time() - start) * 1000

            metrics = self.evaluator.evaluate(result, reference, method_name)
            metrics.time_ms = elapsed
            self.results[method_name] = metrics

            print(f"    耗时: {elapsed:.0f} ms")
            if reference is not None:
                print(f"    PSNR: {metrics.psnr:.2f} dB")
                print(f"    SSIM: {metrics.ssim:.4f}")
            print(f"    拼接缝平滑度: {metrics.seam_smoothness:.2f}")

        self._print_comparison_table()
        return self.results

    def _print_comparison_table(self):
        """打印对比表格"""
        print(f"\n{'─'*70}")
        print(f"  {'方法':<15} {'PSNR(dB)':<12} {'SSIM':<10} {'缝平滑度':<12} {'耗时(ms)':<10}")
        print(f"  {'─'*15} {'─'*12} {'─'*10} {'─'*12} {'─'*10}")

        for method, m in self.results.items():
            print(f"  {method:<15} {m.psnr:<12.2f} {m.ssim:<10.4f} "
                  f"{m.seam_smoothness:<12.2f} {m.time_ms:<10.1f}")
        print(f"{'─'*70}")

    def export_results(self, path: str):
        """导出结果为 JSON"""
        data = {k: v.to_dict() for k, v in self.results.items()}
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        print(f"\n结果已导出至: {path}")
