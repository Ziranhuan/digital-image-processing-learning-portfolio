import numpy as np
import matplotlib.pyplot as plt
import pywt
import cv2
from skimage import metrics, util
import pandas as pd
 
plt.rcParams['font.sans-serif'] = ['SimHei'] 
plt.rcParams['axes.unicode_minus'] = False 
 
 
def wavelet_decomposition_analysis(img, wavelet_name='db2', levels=3):
    """
    对图像进行多层次小波分解并可视化分析
    """
    img_float = img.astype(np.float64) / 255.0
    coeffs = pywt.wavedec2(img_float, wavelet_name, level=levels)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f'{wavelet_name}小波{levels}层分解可视化分析', fontsize=16)
     
    axes[0, 0].imshow(img, cmap='gray')
    axes[0, 0].set_title('原始图像')
    axes[0, 0].axis('off')
 
    for i in range(levels):
        coeffs_current = [coeffs[0].copy()] + [None] * levels
        for j in range(1, levels + 1):
            if j <= i:
                coeffs_current[j] = tuple(np.zeros_like(c) for c in coeffs[j])
            else:
                coeffs_current[j] = coeffs[j]
 
        approx_img = pywt.waverec2(coeffs_current, wavelet_name)
        if approx_img.shape != img.shape:
            approx_img = cv2.resize(approx_img, img.shape[::-1])
 
        axes[(i + 1) // 2, (i + 1) % 2].imshow(approx_img, cmap='gray')
        axes[(i + 1) // 2, (i + 1) % 2].set_title(f'第{i + 1}层近似系数重构')
        axes[(i + 1) // 2, (i + 1) % 2].axis('off')
 
    plt.tight_layout()
    plt.show()
    return coeffs
 
 
def plot_wavelet_coefficients_adjusted(coeffs, wavelet_name):
    levels = len(coeffs) - 1
    fig_width = 15
    fig_height = 12
    fig, axes = plt.subplots(levels + 1, 4, figsize=(fig_width, fig_height))
    fig.suptitle(f'{wavelet_name}小波{levels}层分解系数分布（调整比例后）', fontsize=16)
 
    # 近似系数 (LL)
    axes[0, 0].imshow(coeffs[0], cmap='gray', aspect='equal')
    axes[0, 0].set_title(f'近似系数 (LL)\n尺寸: {coeffs[0].shape}')
    axes[0, 0].axis('off')
 
    # 各层细节系数
    for i in range(1, levels + 1):
        row = i
        # 水平细节 (LH)
        ax_lh = axes[row, 0]
        ax_lh.imshow(coeffs[i][0], cmap='gray',aspect='equal',interpolation='nearest')
        ax_lh.set_title(f'第{i}层水平细节 (LH)\n尺寸: {coeffs[i][0].shape}')
        ax_lh.axis('off')
 
        # 垂直细节 (HL)
        ax_hl = axes[row, 1]
        ax_hl.imshow(coeffs[i][1], cmap='gray', aspect='equal')
        ax_hl.set_title(f'第{i}层垂直细节 (HL)\n尺寸: {coeffs[i][1].shape}')
        ax_hl.axis('off')
 
        # 对角细节 (HH)
        ax_hh = axes[row, 2]
        ax_hh.imshow(coeffs[i][2], cmap='gray', aspect='equal')
        ax_hh.set_title(f'第{i}层对角细节 (HH)\n尺寸: {coeffs[i][2].shape}')
        ax_hh.axis('off')
 
        # 系数值分布直方图
        ax_hist = axes[row, 3]
        all_details = np.concatenate([coeffs[i][0].flatten(),coeffs[i][1].flatten(),coeffs[i][2].flatten()])
        ax_hist.hist(all_details, bins=50, alpha=0.7, color='blue')
        ax_hist.set_title(f'第{i}层细节系数分布')
        ax_hist.set_xlabel('系数值')
        ax_hist.set_ylabel('频数')
 
    plt.tight_layout()
    plt.show()
 
 
def add_noise_and_analyze(img, noise_types=['gaussian', 'salt_pepper', 'speckle']):
    """
    添加不同噪声并分析对小波分解的影响
    """
    results = {}
    for noise_type in noise_types:
        print(f"\n分析{noise_type}噪声的影响...")
        if noise_type == 'gaussian':
            noisy_img = util.random_noise(img, mode='gaussian', var=0.01)
        elif noise_type == 'salt_pepper':
            noisy_img = util.random_noise(img, mode='s&p', amount=0.05)
        elif noise_type == 'speckle':
            noisy_img = util.random_noise(img, mode='speckle', var=0.01)
 
        noisy_img = (noisy_img * 255).astype(np.uint8)
        results[noise_type] = {'noisy_img': noisy_img}
        psnr = metrics.peak_signal_noise_ratio(img, noisy_img)
        ssim = metrics.structural_similarity(img, noisy_img)
        results[noise_type]['psnr'] = psnr
        results[noise_type]['ssim'] = ssim
 
        wavelets = ['haar', 'db2', 'sym2']
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'{noise_type}噪声对小波分解的影响分析\nPSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}', fontsize=16)
 
        for j, wavelet in enumerate(wavelets):
            try:
                coeffs = pywt.wavedec2(noisy_img.astype(np.float64) / 255.0, wavelet, level=2)
                original_coeffs = pywt.wavedec2(img.astype(np.float64) / 255.0, wavelet, level=2)
                noise_impact = []
                for k in range(len(coeffs)):
                    if k == 0:
                        impact = np.std(coeffs[k] - original_coeffs[k])
                    else:
                        impact = np.mean([np.std(coeffs[k][d] - original_coeffs[k][d]) for d in range(3)])
                    noise_impact.append(impact)
 
                axes[0, j].imshow(noisy_img, cmap='gray')
                axes[0, j].set_title(f'{wavelet} - 噪声图像')
                axes[0, j].axis('off')
 
                axes[1, j].bar(range(len(noise_impact)), noise_impact)
                axes[1, j].set_title(f'{wavelet} - 噪声影响程度')
                axes[1, j].set_xlabel('分解层数')
                axes[1, j].set_ylabel('噪声影响')
 
                results[noise_type][wavelet] = {'noise_impact': noise_impact,'coeffs': coeffs}
            except Exception as e:
                print(f"小波{wavelet}处理失败: {e}")
 
        plt.tight_layout()
        plt.show()
    return results
 
 
def wavelet_denoise(img, wavelet='db2', threshold_type='soft', method='universal'):
    """
    小波去噪函数
    """
    img_float = img.astype(np.float64) / 255.0
    coeffs = pywt.wavedec2(img_float, wavelet, level=3)
     
    sigma = np.median(np.abs(coeffs[-1][0] - np.median(coeffs[-1][0]))) / 0.6745 if method == 'universal' else pywt.thresholding.estimate_sigma(coeffs[-1][0])
    threshold = sigma * np.sqrt(2 * np.log(img.size))
 
    coeffs_thresh = [coeffs[0]]
    for i in range(1, len(coeffs)):
        detail_coeffs = [pywt.threshold(detail, threshold, mode=threshold_type) for detail in coeffs[i]]
        coeffs_thresh.append(tuple(detail_coeffs))
 
    denoised_img = pywt.waverec2(coeffs_thresh, wavelet)
    if denoised_img.shape != img.shape:
        denoised_img = cv2.resize(denoised_img, img.shape[::-1])
    denoised_img = np.clip(denoised_img, 0, 1)
    return (denoised_img * 255).astype(np.uint8)
 
 
def visualize_psnr_ssim(results, title="去噪算法性能比较"):
    """
    可视化PSNR和SSIM结果的函数
    """
    methods = list(results.keys())
    psnr_values = [results[method]['psnr'] for method in methods]
    ssim_values = [results[method]['ssim'] for method in methods]
 
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(title, fontsize=16)
 
    bars1 = ax1.bar(methods, psnr_values, color='skyblue', alpha=0.7)
    ax1.set_title('各方法PSNR比较')
    ax1.set_ylabel('PSNR (dB)')
    ax1.set_xlabel('去噪方法')
    ax1.tick_params(axis='x', rotation=45)
    for bar, value in zip(bars1, psnr_values):
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.1,f'{value:.2f}', ha='center', va='bottom')
 
    bars2 = ax2.bar(methods, ssim_values, color='lightgreen', alpha=0.7)
    ax2.set_title('各方法SSIM比较')
    ax2.set_ylabel('SSIM')
    ax2.set_xlabel('去噪方法')
    ax2.tick_params(axis='x', rotation=45)
    for bar, value in zip(bars2, ssim_values):
        ax2.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,f'{value:.4f}', ha='center', va='bottom')
 
    plt.tight_layout()
    plt.show()
 
    # 标准化综合比较图
    fig, ax = plt.subplots(figsize=(12, 8))
    psnr_normalized = (psnr_values - min(psnr_values)) / (max(psnr_values) - min(psnr_values))
    ssim_normalized = (ssim_values - min(ssim_values)) / (max(ssim_values) - min(ssim_values))
    x = np.arange(len(methods))
    width = 0.35
 
    bars1 = ax.bar(x - width / 2, psnr_normalized, width, label='PSNR(标准化)', color='skyblue')
    bars2 = ax.bar(x + width / 2, ssim_normalized, width, label='SSIM(标准化)', color='lightgreen')
    ax.set_xlabel('去噪方法')
    ax.set_title('PSNR和SSIM标准化比较')
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=45)
    ax.legend()
 
    for i, (psnr, ssim) in enumerate(zip(psnr_values, ssim_values)):
        ax.text(i - width / 2, psnr_normalized[i] + 0.02, f'{psnr:.2f}',ha='center', va='bottom', fontsize=8)
        ax.text(i + width / 2, ssim_normalized[i] + 0.02, f'{ssim:.4f}',ha='center', va='bottom', fontsize=8)
 
    plt.tight_layout()
    plt.show()
 
    data = {'方法': methods,'PSNR(dB)': psnr_values,'SSIM': ssim_values}
    df = pd.DataFrame(data)
    print("\n去噪算法性能数据表:")
    print(df.to_string(index=False))
    return df
 
 
def compare_denoising_methods(original_img, noisy_img):
    """
    比较不同去噪算法的性能
    """
    methods = {
        '小波去噪(db2)': lambda x: wavelet_denoise(x, 'db2'),
        '小波去噪(haar)': lambda x: wavelet_denoise(x, 'haar'),
        '小波去噪(sym2)': lambda x: wavelet_denoise(x, 'sym2'),
        '高斯滤波': lambda x: cv2.GaussianBlur(x, (5, 5), 1),
        '中值滤波': lambda x: cv2.medianBlur(x, 5),
        '双边滤波': lambda x: cv2.bilateralFilter(x, 9, 75, 75)
    }
    results = {}
    noisy_psnr = metrics.peak_signal_noise_ratio(original_img, noisy_img)
    noisy_ssim = metrics.structural_similarity(original_img, noisy_img)
    results['噪声图像'] = {'image': noisy_img,'psnr': noisy_psnr,'ssim': noisy_ssim}
 
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.suptitle('不同去噪算法性能比较', fontsize=16)
    axes = axes.ravel()
 
    axes[0].imshow(original_img, cmap='gray')
    axes[0].set_title('原始图像')
    axes[0].axis('off')
 
    axes[1].imshow(noisy_img, cmap='gray')
    axes[1].set_title(f'噪声图像\nPSNR: {noisy_psnr:.2f} dB\nSSIM: {noisy_ssim:.4f}')
    axes[1].axis('off')
 
    print(f"噪声图像 - PSNR: {noisy_psnr:.2f} dB, SSIM: {noisy_ssim:.4f}")
    for i, (name, method) in enumerate(methods.items()):
        try:
            denoised_img = method(noisy_img)
            psnr = metrics.peak_signal_noise_ratio(original_img, denoised_img)
            ssim = metrics.structural_similarity(original_img, denoised_img)
            results[name] = {'image': denoised_img,'psnr': psnr,'ssim': ssim}
 
            axes[i + 2].imshow(denoised_img, cmap='gray')
            axes[i + 2].set_title(f'{name}\nPSNR: {psnr:.2f} dB\nSSIM: {ssim:.4f}')
            axes[i + 2].axis('off')
            print(f"{name} - PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}")
        except Exception as e:
            print(f"{name}处理失败: {e}")
 
    for i in range(len(methods) + 2, 8):
        axes[i].axis('off')
 
    plt.tight_layout()
    plt.show()
    df = visualize_psnr_ssim(results, "不同去噪算法PSNR和SSIM性能比较")
    return results, df
 
 
def analyze_noise_impact_metrics(original_img, noise_types=['gaussian', 'salt_pepper', 'speckle']):
    """
    分析不同噪声对图像质量指标的影响
    """
    metrics_data = []
    for noise_type in noise_types:
        if noise_type == 'gaussian':
            noisy_img = util.random_noise(original_img, mode='gaussian', var=0.01)
        elif noise_type == 'salt_pepper':
            noisy_img = util.random_noise(original_img, mode='s&p', amount=0.05)
        elif noise_type == 'speckle':
            noisy_img = util.random_noise(original_img, mode='speckle', var=0.01)
 
        noisy_img = (noisy_img * 255).astype(np.uint8)
        psnr = metrics.peak_signal_noise_ratio(original_img, noisy_img)
        ssim = metrics.structural_similarity(original_img, noisy_img)
        mse = metrics.mean_squared_error(original_img, noisy_img)
        metrics_data.append({'噪声类型': noise_type,'PSNR': psnr,'SSIM': ssim,'MSE': mse})
 
    df = pd.DataFrame(metrics_data)
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle('不同噪声类型对图像质量指标的影响', fontsize=16)
 
    axes[0, 0].bar(df['噪声类型'], df['PSNR'], color=['red', 'blue', 'green'])
    axes[0, 0].set_title('不同噪声的PSNR比较')
    axes[0, 0].set_ylabel('PSNR (dB)')
 
    axes[0, 1].bar(df['噪声类型'], df['SSIM'], color=['red', 'blue', 'green'])
    axes[0, 1].set_title('不同噪声的SSIM比较')
    axes[0, 1].set_ylabel('SSIM')
 
    axes[1, 0].bar(df['噪声类型'], df['MSE'], color=['red', 'blue', 'green'])
    axes[1, 0].set_title('不同噪声的MSE比较')
    axes[1, 0].set_ylabel('MSE')
 
    # 综合雷达图
    from math import pi
    categories = list(df.columns[1:])
    N = len(categories)
    angles = [n / float(N) * 2 * pi for n in range(N)]
    angles += angles[:1]
    ax = plt.subplot(2, 2, 4, polar=True)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories)
 
    for i, row in df.iterrows():
        values = row[['PSNR', 'SSIM', 'MSE']].values.tolist()
        values[2] = 1 / (values[2] + 1)
        values += values[:1]
        ax.plot(angles, values, linewidth=2, label=row['噪声类型'])
        ax.fill(angles, values, alpha=0.1)
 
    ax.set_title('噪声影响雷达图\n(PSNR和SSIM越大越好，MSE标准化)')
    ax.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1))
    plt.tight_layout()
    plt.show()
 
    print("\n不同噪声对图像质量指标的影响:")
    print(df.to_string(index=False))
    return df
 
 
def main():
    """
    主函数
    """
    img_path = r"C:\Users\Wei\PycharmProjects\PythonProject\test1.png"
    try:
        img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print("无法读取图像文件，创建示例图像...")
            x = np.linspace(0, 4 * np.pi, 256)
            y = np.linspace(0, 4 * np.pi, 256)
            X, Y = np.meshgrid(x, y)
            img = (127 + 127 * np.sin(X) * np.cos(Y)).astype(np.uint8)
 
        print(f"图像加载成功，尺寸: {img.shape}")
 
        # 1. 多层次小波分解分析
        print("\n=== 多层次小波分解分析 ===")
        wavelets = ['haar', 'db2']
        for wavelet in wavelets:
            print(f"\n使用{wavelet}小波进行分析...")
            coeffs = wavelet_decomposition_analysis(img, wavelet, levels=3)
            plot_wavelet_coefficients_adjusted(coeffs, wavelet)
 
        # 2. 噪声影响分析（包含质量指标）
        print("\n=== 噪声影响分析（含质量指标）===")
        noise_metrics_df = analyze_noise_impact_metrics(img)
 
        # 3. 去噪性能比较（使用高斯噪声图像）
        print("\n=== 去噪性能比较 ===")
        noisy_img_gaussian = util.random_noise(img, mode='gaussian', var=0.01)
        noisy_img_gaussian = (noisy_img_gaussian * 255).astype(np.uint8)
        denoising_results, performance_df = compare_denoising_methods(img, noisy_img_gaussian)
 
        # 4. 小波去噪参数影响分析
        print("\n=== 小波去噪参数影响分析 ===")
        wavelets_denoise = ['haar', 'db2', 'sym2']
        param_results = {}
        fig, axes = plt.subplots(2, 4, figsize=(16, 8))
        fig.suptitle('小波去噪参数影响分析', fontsize=16)
        axes = axes.ravel()
 
        axes[0].imshow(img, cmap='gray')
        axes[0].set_title('原始图像')
        axes[0].axis('off')
 
        axes[1].imshow(noisy_img_gaussian, cmap='gray')
        noisy_psnr = metrics.peak_signal_noise_ratio(img, noisy_img_gaussian)
        axes[1].set_title(f'噪声图像\nPSNR: {noisy_psnr:.2f} dB')
        axes[1].axis('off')
 
        for i, wavelet in enumerate(wavelets_denoise):
            denoised = wavelet_denoise(noisy_img_gaussian, wavelet, 'soft')
            psnr = metrics.peak_signal_noise_ratio(img, denoised)
            ssim = metrics.structural_similarity(img, denoised)
            param_results[f'{wavelet}(soft)'] = {'psnr': psnr,'ssim': ssim}
            axes[i + 2].imshow(denoised, cmap='gray')
            axes[i + 2].set_title(f'{wavelet}小波去噪\nPSNR: {psnr:.2f} dB\nSSIM: {ssim:.4f}')
            axes[i + 2].axis('off')
            print(f"{wavelet}小波去噪(soft) - PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}")
 
        for i in range(len(wavelets_denoise) + 2, 8):
            axes[i].axis('off')
 
        plt.tight_layout()
        plt.show()
        visualize_psnr_ssim(param_results, "不同小波基对去噪性能的影响")
 
        # 5. 阈值类型影响分析
        print("\n=== 阈值类型影响分析 ===")
        threshold_results = {}
        thresholds = ['soft', 'hard']
        for threshold in thresholds:
            denoised = wavelet_denoise(noisy_img_gaussian, 'db2', threshold)
            psnr = metrics.peak_signal_noise_ratio(img, denoised)
            ssim = metrics.structural_similarity(img, denoised)
            threshold_results[f'db2({threshold})'] = {'psnr': psnr,'ssim': ssim}
            print(f"db2小波({threshold}阈值) - PSNR: {psnr:.2f} dB, SSIM: {ssim:.4f}")
 
        visualize_psnr_ssim(threshold_results, "不同阈值类型对去噪性能的影响")
 
    except Exception as e:
        print(f"程序执行错误: {e}")
        import traceback
        traceback.print_exc()
