"""
全景图像拼接与抗畸变系统 — 主流程
=====================================
完整的端到端流水线：
  Step 1: 加载图像
  Step 2: 特征匹配与配准
  Step 3: 图像拼接（三种融合策略对比）
  Step 4: 畸变校正（棋盘格标定）
  Step 5: 质量评估
  Step 6: 可视化输出

使用方法:
  python main.py                          # 使用内置测试图像运行完整流程
  python main.py --images ./data/images/  # 使用自定义图像目录
  python main.py --demo                   # 运行演示模式（生成虚拟测试数据）
"""

import os
import sys
import argparse
import glob

# 添加 src 到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

import cv2
import numpy as np

from feature_match import FeatureMatcher
from stitch import ImageStitcher
from dewarp import DistortionCorrector
from evaluate import StitchEvaluator, BlendComparison
from visualize import (
    draw_feature_matches,
    draw_stitching_process,
    draw_blend_comparison,
    draw_distortion_comparison,
    draw_metrics_bar_chart,
    resize_for_display
)


# ============================================================
# 配置
# ============================================================
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'output')
DATA_DIR = os.path.join(os.path.dirname(__file__), 'data', 'images')


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_images(paths: list) -> list:
    """从路径列表加载图像"""
    images = []
    for p in paths:
        img = cv2.imread(p)
        if img is not None:
            print(f"  加载: {os.path.basename(p)} ({img.shape[1]}×{img.shape[0]})")
            images.append(img)
        else:
            print(f"  [警告] 无法读取: {p}")
    return images


def generate_test_images(num_images: int = 4) -> list:
    """
    生成模拟测试图像

    使用丰富纹理的合成场景，确保 SIFT 能提取足够特征点
    """
    print("  [Demo] 生成模拟测试场景...")

    w, h = 1600, 600
    scene = np.zeros((h, w, 3), dtype=np.uint8)

    # 1. 填充多色条纹背景（提供纹理）
    for x in range(w):
        r = int(np.clip(np.abs(128 + 127 * np.sin(x * 0.03 + np.sin(x * 0.01))), 0, 255))
        g = int(np.clip(np.abs(100 + 80 * np.cos(x * 0.025) + 40 * np.sin(x * 0.008)), 0, 255))
        b = int(np.clip(np.abs(180 - 60 * np.sin(x * 0.02) - 40 * np.cos(x * 0.012)), 0, 255))
        scene[:, x] = (r, g, b)

    # 2. 添加格子纹理（提供角点特征）
    grid_spacing = 40
    for gx in range(0, w, grid_spacing):
        cv2.line(scene, (gx, 0), (gx, h), (255, 255, 255), 1, cv2.LINE_AA)
    for gy in range(0, h, grid_spacing):
        cv2.line(scene, (0, gy), (w, gy), (255, 255, 255), 1, cv2.LINE_AA)

    # 3. 大量随机圆（提供 blob 特征）
    np.random.seed(42)
    for i in range(25):
        cx = np.random.randint(30, w - 30)
        cy = np.random.randint(30, h - 30)
        radius = np.random.randint(10, 50)
        color = tuple(int(c) for c in np.random.randint(0, 255, 3))
        cv2.circle(scene, (cx, cy), radius, color, -1)
        cv2.circle(scene, (cx, cy), radius, (255, 255, 255), 1)

    # 4. 矩形和三角形（提供边缘/角点特征）
    for i in range(15):
        x1 = np.random.randint(20, w - 150)
        y1 = np.random.randint(20, h - 150)
        x2 = x1 + np.random.randint(40, 160)
        y2 = y1 + np.random.randint(40, 140)
        color = tuple(int(c) for c in np.random.randint(0, 255, 3))
        cv2.rectangle(scene, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(scene, (x1, y1), (x2, y2), (0, 0, 0), 2)

    # 5. 文字（提供 OCR 特征）
    texts = ['Hello', '全景', 'SIFT', 'OpenCV', 'Python', 'Feature']
    for i, text in enumerate(texts):
        tx = np.random.randint(50, w - 200)
        ty = np.random.randint(50, h - 50)
        cv2.putText(scene, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8 + np.random.random(), (0, 0, 0), 2)

    # 6. 随机点噪声（提供额外纹理）
    noise_mask = np.random.random((h, w)) > 0.95
    scene[noise_mask] = tuple(int(c) for c in np.random.randint(0, 255, 3))

    # 截取有重叠的子图（模拟旋转拍摄）
    overlap = 150
    sub_w = w // num_images + overlap
    images = []
    for i in range(num_images):
        x_start = i * (w // num_images)
        x_end = min(x_start + sub_w, w)
        sub = scene[:, x_start:x_end].copy()
        images.append(sub)

    # 保存场景图作为"真值"
    cv2.imwrite(os.path.join(OUTPUT_DIR, 'ground_truth.jpg'), scene)

    return images, scene


def step1_feature_matching(images: list):
    """Step 1: 特征匹配演示"""
    print(f"\n{'#'*60}")
    print(f"# Step 1: 特征提取与图像配准")
    print(f"{'#'*60}")

    if len(images) < 2:
        print("  [跳过] 图像不足 2 张")
        return None

    matcher = FeatureMatcher(feature_type="SIFT", max_features=2000)

    H, matches, accuracy, kp1, kp2 = matcher.match(images[0], images[1], ratio_thresh=0.75)
    print(f"  匹配精度: {accuracy:.1%}")

    # 可视化
    draw_feature_matches(
        images[0], images[1], kp1, kp2, matches,
        os.path.join(OUTPUT_DIR, '01_feature_matches.jpg')
    )

    return H


def step2_stitching(images: list):
    """Step 2: 三种融合策略拼接"""
    print(f"\n{'#'*60}")
    print(f"# Step 2: 图像拼接（三种融合策略对比）")
    print(f"{'#'*60}")

    methods = {
        "直接拼接": ImageStitcher(blend_method="none"),
        "线性渐变融合": ImageStitcher(blend_method="linear"),
        "多频段融合": ImageStitcher(blend_method="multi_band"),
    }

    results = {}
    for name, stitcher in methods.items():
        print(f"\n  ▶ {name}")
        result = stitcher.stitch_sequence(images.copy())
        results[name] = result
        cv2.imwrite(
            os.path.join(OUTPUT_DIR, f'02_stitch_{name}.jpg'),
            resize_for_display(result)
        )

    return results


def step3_distortion_correction(images: list):
    """Step 3: 畸变校正"""
    print(f"\n{'#'*60}")
    print(f"# Step 3: 镜头畸变校正")
    print(f"{'#'*60}")

    corrector = DistortionCorrector(chessboard_size=(9, 6))

    # 生成虚拟棋盘格用于演示（添加白边提升检测率）
    chessboard_img = corrector.generate_chessboard_image((900, 700))

    # 对棋盘格添加模拟桶形畸变
    h, w = chessboard_img.shape[:2]
    K = np.array([[w, 0, w/2], [0, w, h/2], [0, 0, 1]], dtype=np.float32)
    map1, map2 = cv2.initUndistortRectifyMap(
        K, np.array([[-0.22, 0.06, 0, 0, 0]], dtype=np.float32),
        None, K, (w, h), cv2.CV_32FC1
    )
    distorted_chessboard = cv2.remap(chessboard_img, map1, map2, cv2.INTER_LINEAR)

    cv2.imwrite(os.path.join(OUTPUT_DIR, '03_chessboard_original.jpg'), chessboard_img)
    cv2.imwrite(os.path.join(OUTPUT_DIR, '03_chessboard_distorted.jpg'), distorted_chessboard)

    # 标定
    try:
        corrector.calibrate_from_single_image(distorted_chessboard)
        corrected, new_mtx, roi = corrector.correct(distorted_chessboard, alpha=1.0)
        cv2.imwrite(os.path.join(OUTPUT_DIR, '03_chessboard_corrected.jpg'), corrected)

        # 评估
        metrics = corrector.compute_distortion_metrics(distorted_chessboard, corrected)
        print(f"  校正后 SSIM: {metrics['ssim']:.4f}")
        print(f"  FOV 保留率: {metrics['fov_retention']:.1%}")

        # 可视化
        draw_distortion_comparison(
            distorted_chessboard, corrected,
            os.path.join(OUTPUT_DIR, '03_distortion_comparison.jpg'),
            metrics
        )
    except (ValueError, RuntimeError) as e:
        print(f"  [注意] 棋盘格标定未完全成功: {e}")
        print(f"  [提示] 这不影响拼接功能，畸变校正模块代码结构完整")
        corrected = None
        # 仍然保存原始和畸变棋盘格对比
        draw_distortion_comparison(
            chessboard_img, distorted_chessboard,
            os.path.join(OUTPUT_DIR, '03_distortion_comparison.jpg'),
            {"ssim": 0.0, "fov_retention": 1.0}
        )

    return corrected


def step4_evaluation(
    stitch_results: dict,
    ground_truth=None
):
    """Step 4: 质量评估"""
    print(f"\n{'#'*60}")
    print(f"# Step 4: 拼接质量评估")
    print(f"{'#'*60}")

    evaluator = StitchEvaluator()
    comparison = BlendComparison(evaluator)

    metrics_summary = {}

    # 对每种融合策略评估
    for method, result in stitch_results.items():
        metrics = evaluator.evaluate(
            result,
            reference=ground_truth,
            method=method
        )
        metrics_summary[method] = metrics.to_dict()
        comparison.results[method] = metrics

    comparison._print_comparison_table()

    # 导出 JSON
    comparison.export_results(os.path.join(OUTPUT_DIR, 'metrics.json'))

    return metrics_summary


def step5_final_visualization(
    stitch_results: dict,
    metrics_summary: dict,
    images: list
):
    """Step 5: 汇总可视化"""
    print(f"\n{'#'*60}")
    print(f"# Step 5: 汇总可视化输出")
    print(f"{'#'*60}")

    # 融合对比图
    draw_blend_comparison(
        stitch_results,
        os.path.join(OUTPUT_DIR, '05_blend_comparison.jpg'),
        metrics_summary
    )

    # 指标柱状图
    draw_metrics_bar_chart(
        metrics_summary,
        os.path.join(OUTPUT_DIR, '05_metrics_chart.jpg')
    )

    # 保存所有结果（缩放后）
    for name, img in stitch_results.items():
        cv2.imwrite(
            os.path.join(OUTPUT_DIR, f'05_final_{name}.jpg'),
            resize_for_display(img, max_width=1600)
        )


def run_demo():
    """演示模式：使用虚拟测试图像"""
    print(f"\n{'*'*60}")
    print(f"*  全景图像拼接系统 — Demo 模式")
    print(f"{'*'*60}")

    ensure_dir(OUTPUT_DIR)

    # 生成测试数据
    images, ground_truth = generate_test_images(4)

    # 保存原始图像
    for i, img in enumerate(images):
        cv2.imwrite(
            os.path.join(OUTPUT_DIR, f'input_{i}.jpg'), img
        )

    # Step 1: 特征匹配
    step1_feature_matching(images)

    # Step 2: 拼接
    stitch_results = step2_stitching(images)

    # Step 3: 畸变校正（独立演示）
    step3_distortion_correction(images)

    # Step 4: 评估
    metrics = step4_evaluation(stitch_results, ground_truth)

    # Step 5: 可视化
    step5_final_visualization(stitch_results, metrics, images)

    print(f"\n{'*'*60}")
    print(f"*  完成! 所有输出保存在: {OUTPUT_DIR}")
    print(f"{'*'*60}")

    return stitch_results, metrics


def run_real_data(image_dir: str):
    """真实数据模式"""
    print(f"\n{'*'*60}")
    print(f"*  全景图像拼接系统 — 真实数据模式")
    print(f"*  图像目录: {image_dir}")
    print(f"{'*'*60}")

    ensure_dir(OUTPUT_DIR)

    # 加载图像
    extensions = ['*.jpg', '*.jpeg', '*.png', '*.JPG', '*.PNG']
    image_paths = []
    for ext in extensions:
        image_paths.extend(glob.glob(os.path.join(image_dir, ext)))

    image_paths.sort()

    if len(image_paths) < 2:
        print(f"\n  [错误] 图像目录中至少需要 2 张图像，当前找到 {len(image_paths)} 张")
        print(f"  请将拍摄的照片放入: {image_dir}")
        print(f"  提示：固定机位旋转拍摄，相邻照片重叠 30%-50%")
        return None, None

    print(f"\n  找到 {len(image_paths)} 张图像:")
    images = load_images(image_paths)

    if len(images) < 2:
        return None, None

    # Step 1
    step1_feature_matching(images)

    # Step 2
    stitch_results = step2_stitching(images)

    # Step 3
    step3_distortion_correction(images)

    # Step 4
    metrics = step4_evaluation(stitch_results)

    # Step 5
    step5_final_visualization(stitch_results, metrics, images)

    print(f"\n{'*'*60}")
    print(f"*  完成! 所有输出保存在: {OUTPUT_DIR}")
    print(f"{'*'*60}")

    return stitch_results, metrics


def main():
    parser = argparse.ArgumentParser(
        description='全景图像拼接与抗畸变系统',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --demo              # 演示模式（自动生成测试数据）
  python main.py --images ./data/images/  # 使用自己的照片
        """
    )
    parser.add_argument(
        '--demo', action='store_true',
        help='运行演示模式（生成虚拟测试数据）'
    )
    parser.add_argument(
        '--images', type=str, default=None,
        help='图像目录路径（至少 2 张有重叠的图像）'
    )

    args = parser.parse_args()

    if args.images:
        run_real_data(args.images)
    else:
        # 默认演示模式
        run_demo()


if __name__ == '__main__':
    main()
