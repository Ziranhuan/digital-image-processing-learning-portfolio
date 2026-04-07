import numpy as np
import matplotlib.pyplot as plt
from skimage import io, filters, morphology, segmentation, measure, exposure, color
from skimage.transform import resize
import cv2
import pywt
import os
import warnings
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from scipy import ndimage
import time
 
warnings.filterwarnings('ignore')
 
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
 
 
def load_lung_image(image_path):
    """加载肺部CT图像"""
    print(f"尝试加载图像: {image_path}")
 
    if not os.path.exists(image_path):
        print(f"错误: 文件不存在 - {image_path}")
        return create_demo_lung_image()
 
    try:
        image = io.imread(image_path)
        print(f"原始图像信息 - 形状: {image.shape}, 数据类型: {image.dtype}")
 
        if len(image.shape) == 3:
            print("转换为灰度图像...")
            image = color.rgb2gray(image)
 
        # 归一化处理
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        elif image.dtype == np.uint16:
            image = image.astype(np.float32) / 65535.0
        else:
            image = image.astype(np.float32)
 
        print(f"处理后图像范围: [{image.min():.3f}, {image.max():.3f}]")
        return image
 
    except Exception as e:
        print(f"图像加载失败: {e}")
        return create_demo_lung_image()
 
 
 
def enhance_image(img):
    """图像增强处理"""
    print("进行图像增强...")
 
    # 小波变换增强
    try:
        coeffs = pywt.dwt2(img, 'db4')
        cA, (cH, cV, cD) = coeffs
 
        cH_enhanced = cH * 1.5
        cV_enhanced = cV * 1.5
        cD_enhanced = cD * 1.2
 
        enhanced = pywt.idwt2((cA, (cH_enhanced, cV_enhanced, cD_enhanced)), 'db4')
 
        if enhanced.shape != img.shape:
            enhanced = resize(enhanced, img.shape)
 
    except:
        enhanced = img
 
    # 空间滤波增强
    try:
        img_uint8 = (enhanced * 255).astype(np.uint8)
        denoised = cv2.fastNlMeansDenoising(img_uint8, None, 10, 7, 21)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        final_enhanced = clahe.apply(denoised)
        final_enhanced = final_enhanced.astype(np.float32) / 255.0
    except:
        final_enhanced = exposure.equalize_adapthist(enhanced)
 
    return np.clip(final_enhanced, 0, 1)
 
 
def otsu_segmentation(img):
    """Otsu阈值分割"""
    start_time = time.time()
    thresh = filters.threshold_otsu(img)
    binary = img > thresh
    # 形态学后处理
    selem = morphology.disk(2)
    cleaned = morphology.opening(binary, selem)
    cleaned = morphology.remove_small_objects(cleaned, min_size=300)
    execution_time = time.time() - start_time
    return cleaned, execution_time
 
 
def adaptive_threshold_segmentation(img, block_size=15, c=2):
    """自适应阈值分割"""
    start_time = time.time()
    img_uint8 = (img * 255).astype(np.uint8)
    binary = cv2.adaptiveThreshold(img_uint8, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, block_size, c)
    binary = binary.astype(bool)
    execution_time = time.time() - start_time
    return binary, execution_time
 
 
def kmeans_segmentation(img, n_clusters=3):
    """K-means聚类分割"""
    start_time = time.time()
    # 准备数据
    pixels = img.reshape(-1, 1)
 
    # 应用K-means
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(pixels)
 
    # 找到肺部对应的簇（假设肺部是较暗的区域）
    cluster_centers = kmeans.cluster_centers_.flatten()
    lung_cluster = np.argmin(cluster_centers)  # 选择最暗的簇
 
    # 创建分割掩码
    segmented = (labels == lung_cluster).reshape(img.shape)
 
    # 后处理
    selem = morphology.disk(3)
    segmented = morphology.closing(segmented, selem)
    segmented = morphology.remove_small_objects(segmented, min_size=200)
 
    execution_time = time.time() - start_time
    return segmented, execution_time
 
 
def gmm_segmentation(img, n_components=3):
    """高斯混合模型分割"""
    start_time = time.time()
    pixels = img.reshape(-1, 1)
 
    # 应用GMM
    gmm = GaussianMixture(n_components=n_components, random_state=42)
    gmm.fit(pixels)
    labels = gmm.predict(pixels)
 
    # 找到肺部对应的分量
    means = gmm.means_.flatten()
    lung_component = np.argmin(means)
 
    segmented = (labels == lung_component).reshape(img.shape)
 
    # 后处理
    selem = morphology.disk(2)
    segmented = morphology.opening(segmented, selem)
 
    execution_time = time.time() - start_time
    return segmented, execution_time
 
 
def watershed_segmentation(img):
    """分水岭算法分割"""
    start_time = time.time()
    img_uint8 = (img * 255).astype(np.uint8)
 
    # 计算梯度
    gradient = filters.sobel(img)
 
    # 寻找确定的前景（肺部区域）
    thresh = filters.threshold_otsu(img)
    markers = np.zeros_like(img, dtype=np.int32)
    markers[img < thresh * 0.7] = 1  # 确定的前景
    markers[img > thresh * 1.3] = 2  # 确定的背景
 
    # 应用分水岭算法
    segmented = segmentation.watershed(gradient, markers)
    binary = (segmented == 1)
 
    execution_time = time.time() - start_time
    return binary, execution_time
 
 
def region_growing_segmentation(img, seed_point=None, threshold=0.1):
    """区域生长分割"""
    start_time = time.time()
 
    if seed_point is None:
        # 自动选择种子点（图像中心附近）
        h, w = img.shape
        seed_point = (h // 2, w // 2)
 
    segmented = np.zeros_like(img, dtype=bool)
    visited = np.zeros_like(img, dtype=bool)
 
    # 区域生长
    queue = [seed_point]
    segmented[seed_point] = True
    visited[seed_point] = True
 
    seed_intensity = img[seed_point]
    directions = [(-1, 0), (1, 0), (0, -1), (0, 1)]
 
    while queue:
        current = queue.pop(0)
 
        for dx, dy in directions:
            nx, ny = current[0] + dx, current[1] + dy
 
            if (0 <= nx < img.shape[0] and 0 <= ny < img.shape[1] and
                    not visited[nx, ny]):
                visited[nx, ny] = True
 
                if abs(img[nx, ny] - seed_intensity) < threshold:
                    segmented[nx, ny] = True
                    queue.append((nx, ny))
 
    execution_time = time.time() - start_time
    return segmented, execution_time
 
 
def compare_segmentation_methods(img):
    """比较多种分割方法"""
    print("开始比较多种分割方法...")
 
    methods = {
        'Otsu阈值分割': otsu_segmentation,
        '自适应阈值分割': lambda x: adaptive_threshold_segmentation(x, 15, 2),
        'K-means聚类': lambda x: kmeans_segmentation(x, 3),
        '高斯混合模型': lambda x: gmm_segmentation(x, 3),
        '分水岭算法': watershed_segmentation,
        '区域生长': lambda x: region_growing_segmentation(x, None, 0.15)
    }
 
    results = {}
 
    for name, method in methods.items():
        print(f"执行 {name}...")
        try:
            segmented, exec_time = method(img)
            results[name] = {
                'mask': segmented,
                'time': exec_time,
                'lung_area': np.sum(segmented),
                'error': None
            }
            print(f"  {name}完成 - 时间: {exec_time:.3f}秒, 肺部面积: {np.sum(segmented)}像素")
        except Exception as e:
            print(f"  {name}失败: {e}")
            results[name] = {
                'mask': np.zeros_like(img, dtype=bool),
                'time': 0,
                'lung_area': 0,
                'error': str(e)
            }
 
    return results
 
 
def create_comparison_visualization(original, enhanced, segmentation_results):
    """创建分割方法比较可视化"""
    print("生成比较可视化结果...")
 
    n_methods = len(segmentation_results)
    n_cols = 4
    n_rows = (n_methods + 2) // n_cols + 1  # 增加一行用于原图和增强图
 
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 5 * n_rows))
 
    if n_rows == 1:
        axes = axes.reshape(1, -1)
 
    # 原始图像
    im0 = axes[0, 0].imshow(original, cmap='gray')
    axes[0, 0].set_title('原始肺部CT图像', fontsize=12, fontweight='bold')
    axes[0, 0].axis('off')
    plt.colorbar(im0, ax=axes[0, 0], fraction=0.046, pad=0.04)
 
    # 增强后图像
    im1 = axes[0, 1].imshow(enhanced, cmap='gray')
    axes[0, 1].set_title('增强后图像', fontsize=12, fontweight='bold')
    axes[0, 1].axis('off')
    plt.colorbar(im1, ax=axes[0, 1], fraction=0.046, pad=0.04)
 
    # 空白子图
    axes[0, 2].axis('off')
    axes[0, 3].axis('off')
 
    # 显示各种分割方法结果
    methods = list(segmentation_results.keys())
 
    for i, method_name in enumerate(methods):
        row = (i // (n_cols - 1)) + 1
        col = (i % (n_cols - 1)) + 1
 
        result = segmentation_results[method_name]
        mask = result['mask']
        exec_time = result['time']
 
        # 显示分割结果
        im = axes[row, col].imshow(mask, cmap='viridis')
        title = f'{method_name}\n时间: {exec_time:.3f}s, 面积: {np.sum(mask)}'
        axes[row, col].set_title(title, fontsize=10)
        axes[row, col].axis('off')
        plt.colorbar(im, ax=axes[row, col], fraction=0.046, pad=0.04)
 
        # 在旁边显示叠加效果
        if col == n_cols - 1:  # 最后一列显示叠加
            col = 0
            row += 1
            if row < n_rows:
                overlay = original.copy()
                overlay[mask] = overlay[mask] * 0.6 + 0.4
                im_overlay = axes[row, col].imshow(overlay, cmap='gray')
                axes[row, col].set_title(f'{method_name}叠加', fontsize=10)
                axes[row, col].axis('off')
                plt.colorbar(im_overlay, ax=axes[row, col], fraction=0.046, pad=0.04)
 
    # 隐藏多余的子图
    for i in range(len(methods) + 2, n_rows * n_cols):
        row = i // n_cols
        col = i % n_cols
        if row < n_rows and col < n_cols:
            axes[row, col].axis('off')
 
    plt.tight_layout()
 
    # 保存图片
    try:
        plt.savefig('肺部CT分割方法比较.png', dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none')
        print("比较结果已保存为: 肺部CT分割方法比较.png")
    except Exception as e:
        print(f"保存文件时出错: {e}")
        plt.savefig('lung_segmentation_comparison.png', dpi=300, bbox_inches='tight')
        print("比较结果已保存为: lung_segmentation_comparison.png")
 
    return fig
 
 
def generate_comparison_report(segmentation_results):
    """生成分割方法比较报告"""
    print("\n" + "=" * 80)
    print("肺部CT图像分割方法比较报告")
    print("=" * 80)
 
    # 计算基本统计
    areas = [result['lung_area'] for result in segmentation_results.values()]
    times = [result['time'] for result in segmentation_results.values()]
 
    avg_area = np.mean(areas)
    avg_time = np.mean(times)
 
    print(f"\n总体统计:")
    print(f"  - 平均肺部面积: {avg_area:.0f} 像素")
    print(f"  - 平均执行时间: {avg_time:.3f} 秒")
    print(f"  - 面积标准差: {np.std(areas):.0f} 像素")
 
    print(f"\n各方法详细比较:")
    print("-" * 100)
    print(f"{'方法名称':<15} {'执行时间(s)':<12} {'肺部面积(像素)':<15} {'相对差异(%)':<12} {'状态':<10}")
    print("-" * 100)
 
    for method_name, result in segmentation_results.items():
        time_val = result['time']
        area_val = result['lung_area']
        area_diff = ((area_val - avg_area) / avg_area) * 100 if avg_area > 0 else 0
        status = "成功" if result['error'] is None else "失败"
 
        print(f"{method_name:<15} {time_val:<12.3f} {area_val:<15} {area_diff:<12.1f} {status:<10}")
 
        if result['error']:
            print(f"    错误信息: {result['error']}")
 
    # 找出最佳方法
    successful_methods = {k: v for k, v in segmentation_results.items() if v['error'] is None}
 
    if successful_methods:
        # 基于执行时间和面积稳定性评分
        best_by_time = min(successful_methods.items(),
                           key=lambda x: x[1]['time'])[0]
 
        areas = [v['lung_area'] for v in successful_methods.values()]
        median_area = np.median(areas)
        best_by_consistency = min(successful_methods.items(),
                                  key=lambda x: abs(x[1]['lung_area'] - median_area))[0]
 
        print(f"\n推荐结果:")
        print(f"  - 最快方法: {best_by_time} ({successful_methods[best_by_time]['time']:.3f}s)")
        print(f"  - 最稳定方法: {best_by_consistency} "
              f"(面积: {successful_methods[best_by_consistency]['lung_area']}像素)")
 
        # 综合评分
        scores = {}
        for name, result in successful_methods.items():
            time_score = 1 - (result['time'] / max(times))  # 时间越短越好
            area_score = 1 - (abs(result['lung_area'] - median_area) / median_area)  # 面积越接近中位数越好
            scores[name] = 0.6 * time_score + 0.4 * area_score  # 时间权重60%，稳定性权重40%
 
        best_overall = max(scores.items(), key=lambda x: x[1])[0]
        print(f"  - 综合最佳: {best_overall} (评分: {scores[best_overall]:.3f})")
 
 
def main():
    """主函数"""
    print("开始处理肺部CT图像并进行分割方法比较...")
 
    # 设置中文字体
    setup_chinese_font()
 
    # 加载图像
    image_path = r'C:\Users\Wei\PycharmProjects\PythonProject\feibu.png'
    original = load_lung_image(image_path)
 
    # 图像增强
    enhanced = enhance_image(original)
 
    # 比较多种分割方法
    segmentation_results = compare_segmentation_methods(enhanced)
 
    # 创建比较可视化
    fig = create_comparison_visualization(original, enhanced, segmentation_results)
 
    # 生成比较报告
    generate_comparison_report(segmentation_results)
 
    # 显示图片
    plt.show()
 
    print("\n分割方法比较完成！")
 
 
if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print(f"程序执行出错: {e}")
        import traceback
