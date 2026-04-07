import cv2
import numpy as np
import matplotlib.pyplot as plt
from skimage import util
import os
  
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
  
  
def add_salt_pepper_noise(image, salt_prob=0.01, pepper_prob=0.01):
    """添加椒盐噪声"""
    noisy = image.copy()
    # 盐噪声（白点）
    salt_mask = np.random.random(image.shape) < salt_prob
    noisy[salt_mask] = 255
    # 椒噪声（黑点）
    pepper_mask = np.random.random(image.shape) < pepper_prob
    noisy[pepper_mask] = 0
    return noisy
  
  
def add_gaussian_noise(image, mean=0, sigma=25):
    """添加高斯噪声"""
    row, col = image.shape
    gauss = np.random.normal(mean, sigma, (row, col))
    noisy = image + gauss
    noisy = np.clip(noisy, 0, 255)
    return noisy.astype(np.uint8)
  
  
def apply_filters(image, filter_name):
    """应用不同的空间滤波器"""
    if filter_name == 'mean':
        # 均值滤波
        return cv2.blur(image, (5, 5))
  
    elif filter_name == 'median':
        # 中值滤波
        return cv2.medianBlur(image, 5)
  
    elif filter_name == 'gaussian':
        # 高斯滤波
        return cv2.GaussianBlur(image, (5, 5), 0)
  
    elif filter_name == 'bilateral':
        # 双边滤波（保边滤波）
        return cv2.bilateralFilter(image, 9, 75, 75)
  
    elif filter_name == 'laplacian':
        # 拉普拉斯锐化
        kernel = np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]])
        return cv2.filter2D(image, -1, kernel)
  
    elif filter_name == 'sobel':
        # Sobel边缘检测
        sobelx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        sobely = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        return cv2.convertScaleAbs(np.sqrt(sobelx ** 2 + sobely ** 2))
  
  
def evaluate_filter_performance(original, noisy, filtered, filter_name):
    """评估滤波器性能"""
    # 计算PSNR
    mse = np.mean((original.astype(float) - filtered.astype(float)) ** 2)
    if mse == 0:
        psnr = 100
    else:
        psnr = 20 * np.log10(255.0 / np.sqrt(mse))
  
    # 计算SSIM（简化版）
    from skimage.metrics import structural_similarity as ssim
    ssim_val = ssim(original, filtered, data_range=255)
  
    print(f"{filter_name}滤波器 - PSNR: {psnr:.2f} dB, SSIM: {ssim_val:.4f}")
    return psnr, ssim_val
  
  
def cascade_filters(image, filter_sequence):
    """级联多个滤波器"""
    result = image.copy()
    for filter_name in filter_sequence:
        result = apply_filters(result, filter_name)
    return result
  
  
def main():
    # 读取图像
    image_path = r'C:\Users\Wei\PycharmProjects\PythonProject\test1.png'
  
    if not os.path.exists(image_path):
        print(f"错误：找不到图像文件 {image_path}")
        return
  
    # 读取并灰度化
    original = cv2.imread(image_path)
    if original is None:
        print("错误：无法读取图像文件")
        return
  
    gray = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
  
    # 添加噪声
    sp_noisy = add_salt_pepper_noise(gray, 0.05, 0.05)
    gaussian_noisy = add_gaussian_noise(gray, 0, 25)
  
    # 定义滤波器列表
    filters = ['mean', 'median', 'gaussian', 'bilateral', 'laplacian', 'sobel']
    filter_names = ['均值滤波', '中值滤波', '高斯滤波', '双边滤波', '拉普拉斯锐化', 'Sobel边缘检测']
  
    # 处理椒盐噪声图像
    print("=== 椒盐噪声图像处理结果 ===")
    sp_results = {}
    for i, filter_name in enumerate(filters):
        filtered = apply_filters(sp_noisy, filter_name)
        sp_results[filter_name] = filtered
        evaluate_filter_performance(gray, sp_noisy, filtered, filter_names[i])
  
    # 处理高斯噪声图像
    print("\n=== 高斯噪声图像处理结果 ===")
    gaussian_results = {}
    for i, filter_name in enumerate(filters):
        filtered = apply_filters(gaussian_noisy, filter_name)
        gaussian_results[filter_name] = filtered
        evaluate_filter_performance(gray, gaussian_noisy, filtered, filter_names[i])
  
    # 级联滤波器示例
    print("\n=== 级联滤波器处理 ===")
    # 去噪 + 锐化
    cascade1 = cascade_filters(gaussian_noisy, ['gaussian', 'laplacian'])
    # 去噪 + 边缘增强
    cascade2 = cascade_filters(sp_noisy, ['median', 'sobel'])
  
    cascade3 = cascade_filters(sp_noisy, ['median', 'laplacian'])  # 中值去噪后锐化
  
    evaluate_filter_performance(gray, gaussian_noisy, cascade1, "高斯去噪+拉普拉斯锐化")
    evaluate_filter_performance(gray, sp_noisy, cascade3, "中值去噪+拉普拉斯锐化")
  
    # 可视化结果
    plt.figure(figsize=(20, 15))
  
    # 显示原图和噪声图像
    images = [
        (gray, '原图 (灰度)'),
        (sp_noisy, '椒盐噪声'),
        (gaussian_noisy, '高斯噪声')
    ]
  
    for i, (img, title) in enumerate(images):
        plt.subplot(4, 4, i + 1)
        plt.imshow(img, cmap='gray')
        plt.title(title)
        plt.axis('off')
  
    # 显示椒盐噪声的滤波结果
    for i, filter_name in enumerate(filters[:4]):
        plt.subplot(4, 4, i + 5)
        plt.imshow(sp_results[filter_name], cmap='gray')
        plt.title(f'椒盐图像+{filter_names[i]}')
        plt.axis('off')
  
    # 显示高斯噪声的滤波结果
    for i, filter_name in enumerate(filters[:4]):
        plt.subplot(4, 4, i + 9)
        plt.imshow(gaussian_results[filter_name], cmap='gray')
        plt.title(f'高斯图像+{filter_names[i]}')
        plt.axis('off')
  
    # 显示级联滤波结果
    plt.subplot(4, 4, 13)
    plt.imshow(cascade1, cmap='gray')
    plt.title('级联处理高斯图像: 高斯+拉普拉斯')
    plt.axis('off')
  
    plt.subplot(4, 4, 14)
    plt.imshow(cascade3, cmap='gray')
    plt.title('级联处理椒盐图像: 中值去噪+拉普拉斯锐化')
    plt.axis('off')
  
    plt.tight_layout()
    plt.savefig('filter_comparison.png', dpi=300, bbox_inches='tight')
    plt.show()
  
    # 保存所有处理结果
    output_dir = 'filter_results'
    os.makedirs(output_dir, exist_ok=True)
  
    cv2.imwrite(os.path.join(output_dir, 'original_gray.png'), gray)
    cv2.imwrite(os.path.join(output_dir, 'salt_pepper_noisy.png'), sp_noisy)
    cv2.imwrite(os.path.join(output_dir, 'gaussian_noisy.png'), gaussian_noisy)
  
    for filter_name in filters:
        cv2.imwrite(os.path.join(output_dir, f'sp_{filter_name}.png'), sp_results[filter_name])
        cv2.imwrite(os.path.join(output_dir, f'gaussian_{filter_name}.png'), gaussian_results[filter_name])
  
    cv2.imwrite(os.path.join(output_dir, 'cascade1.png'), cascade1)
    cv2.imwrite(os.path.join(output_dir, 'cascade2.png'), cascade2)
  
    print(f"\n所有结果已保存到 {output_dir} 目录")
