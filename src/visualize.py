"""
可视化模块
- 特征匹配可视化
- 拼接过程可视化
- 融合策略对比图表
- 畸变校正前后对比
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional, Dict
import matplotlib
matplotlib.use('Agg')  # 无 GUI 后端
import matplotlib.pyplot as plt


# 全局 matplotlib 中文字体设置
plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'STHeiti', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False


def draw_feature_matches(
    img1: np.ndarray,
    img2: np.ndarray,
    kp1: List,
    kp2: List,
    matches: List,
    output_path: str,
    max_draw: int = 40
):
    """绘制特征匹配连线图"""
    display = cv2.drawMatches(
        img1, kp1, img2, kp2,
        matches[:max_draw], None,
        matchColor=(0, 255, 0),
        singlePointColor=(255, 0, 0),
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    )
    cv2.imwrite(output_path, display)
    print(f"  [可视化] 特征匹配图 → {output_path}")


def draw_stitching_process(
    images: List[np.ndarray],
    intermediate_results: List[np.ndarray],
    output_path: str
):
    """绘制拼接过程（原始图 → 中间结果 → 最终全景）"""
    n = len(intermediate_results)
    fig, axes = plt.subplots(2, max(n, len(images)), figsize=(16, 8))
    fig.suptitle('全景图像拼接过程', fontsize=14, fontweight='bold')

    # 第一行：原始图像
    for i in range(len(images)):
        ax = axes[0, i] if n > 1 else axes[0]
        if len(images) > 1:
            ax = axes[0, i]
        ax.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
        ax.set_title(f'输入图像 {i+1}', fontsize=10)
        ax.axis('off')

    # 隐藏多余的子图
    if n > 1:
        for i in range(len(images), axes.shape[1]):
            axes[0, i].axis('off')

    # 第二行：中间结果
    for i in range(n):
        ax = axes[1, i] if n > 1 else axes[1]
        if n > 1:
            ax = axes[1, i]
        ax.imshow(cv2.cvtColor(intermediate_results[i], cv2.COLOR_BGR2RGB))
        ax.set_title(f'步骤 {i+1}', fontsize=10)
        ax.axis('off')

    for i in range(n, axes.shape[1] if n > 1 else 1):
        if n > 1:
            axes[1, i].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [可视化] 拼接过程图 → {output_path}")


def draw_blend_comparison(
    results: Dict[str, np.ndarray],
    output_path: str,
    metrics: Optional[Dict] = None
):
    """
    绘制融合策略对比图

    Args:
        results: {"方法名": 拼接结果图像}
        metrics: {"方法名": {"psnr": ..., "ssim": ..., "seam": ...}}
    """
    n = len(results)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.suptitle('融合策略对比', fontsize=14, fontweight='bold')

    if n == 1:
        axes = [axes]

    for ax, (method, img) in zip(axes, results.items()):
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        title = method
        if metrics and method in metrics:
            m = metrics[method]
            title += f"\nPSNR: {m['psnr']} dB | SSIM: {m['ssim']} | 缝: {m['seam_smoothness']}"
        ax.set_title(title, fontsize=9)
        ax.axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [可视化] 融合对比图 → {output_path}")


def draw_distortion_comparison(
    original: np.ndarray,
    corrected: np.ndarray,
    output_path: str,
    metrics: Optional[Dict] = None
):
    """绘制畸变校正前后对比"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('镜头畸变校正效果对比', fontsize=14, fontweight='bold')

    # 在原始图上画辅助线以便观察畸变
    orig_with_grid = original.copy()
    h, w = orig_with_grid.shape[:2]
    for y in np.linspace(0, h, 11):
        cv2.line(orig_with_grid, (0, int(y)), (w, int(y)), (0, 255, 0), 1)
    for x in np.linspace(0, w, 11):
        cv2.line(orig_with_grid, (int(x), 0), (int(x), h), (0, 255, 0), 1)

    corr_with_grid = corrected.copy()
    h, w = corr_with_grid.shape[:2]
    for y in np.linspace(0, h, 11):
        cv2.line(corr_with_grid, (0, int(y)), (w, int(y)), (0, 255, 0), 1)
    for x in np.linspace(0, w, 11):
        cv2.line(corr_with_grid, (int(x), 0), (int(x), h), (0, 255, 0), 1)

    axes[0].imshow(cv2.cvtColor(orig_with_grid, cv2.COLOR_BGR2RGB))
    title0 = '校正前（注意网格线弯曲）'
    if metrics:
        title0 += f"\nSSIM 提升: {metrics.get('ssim', 0):.4f}"
    axes[0].set_title(title0, fontsize=10)
    axes[0].axis('off')

    axes[1].imshow(cv2.cvtColor(corr_with_grid, cv2.COLOR_BGR2RGB))
    title1 = '校正后（网格线平直）'
    if metrics and 'fov_retention' in metrics:
        title1 += f"\nFOV 保留: {metrics['fov_retention']:.1%}"
    axes[1].set_title(title1, fontsize=10)
    axes[1].axis('off')

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [可视化] 畸变校正对比图 → {output_path}")


def draw_metrics_bar_chart(
    comparison_data: Dict[str, Dict],
    output_path: str
):
    """绘制融合策略指标柱状图"""
    methods = list(comparison_data.keys())
    metrics_names = ['psnr', 'ssim', 'seam_smoothness', 'time_ms']

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('融合策略多指标对比', fontsize=14, fontweight='bold')

    colors = ['#2196F3', '#4CAF50', '#FF9800']

    for ax, metric in zip(axes.flat, metrics_names):
        values = [comparison_data[m].get(metric, 0) for m in methods]
        bars = ax.bar(range(len(methods)), values, color=colors[:len(methods)])
        ax.set_title(metric.upper(), fontsize=11)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, fontsize=9)

        # 数值标签
        for bar, val in zip(bars, values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (max(values) * 0.02),
                f'{val:.1f}' if metric == 'time_ms' else f'{val:.2f}',
                ha='center', fontsize=8
            )

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [可视化] 指标柱状图 → {output_path}")


def resize_for_display(img: np.ndarray, max_width: int = 1200) -> np.ndarray:
    """缩放图像以便显示和保存"""
    h, w = img.shape[:2]
    if w > max_width:
        scale = max_width / w
        new_w = max_width
        new_h = int(h * scale)
        return cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    return img
