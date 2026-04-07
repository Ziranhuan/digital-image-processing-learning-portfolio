import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy import fft
from skimage import metrics
from itertools import product
 
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
 
class OptimizedImageFrequencyAnalyzer:
    def __init__(self, image_path):
        self.image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if self.image is None: raise ValueError(f"无法读取图像: {image_path}")
        self.rows, self.cols = self.image.shape
        self.center_row, self.center_col = self.rows // 2, self.cols // 2
         
        # 预计算原始图像频域数据
        self.fft_original = fft.fft2(self.image)
        self.fft_shift_original = fft.fftshift(self.fft_original)
        self.best_params = {}
        self.optimization_results = {}
 
    def add_gaussian_noise(self, mean=0, var=0.05):
        sigma = var ** 0.5
        gaussian_noise = np.random.normal(mean, sigma, self.image.shape) * 255
        noisy_image = np.clip(self.image + gaussian_noise, 0, 255).astype(np.uint8)
        fft_noisy = fft.fft2(noisy_image)
        return noisy_image, fft.fftshift(fft_noisy)
 
    def create_filter(self, filter_type, d0, n=2):
        x, y = np.meshgrid(np.arange(self.cols), np.arange(self.rows))
        d = np.sqrt((y - self.center_row) ** 2 + (x - self.center_col) ** 2)
        filter_mask = np.zeros_like(d)
         
        if filter_type == 'ideal_lowpass':
            filter_mask = np.where(d <= d0, 1, 0)
        elif filter_type == 'gaussian_lowpass':
            filter_mask = np.exp(-(d ** 2) / (2 * d0 ** 2))
        elif filter_type == 'butterworth_lowpass':
            filter_mask = 1 / (1 + (d / d0) ** (2 * n))
        elif filter_type == 'gaussian_highpass':
            filter_mask = 1 - np.exp(-(d ** 2) / (2 * d0 ** 2))
        elif filter_type == 'butterworth_highpass':
            filter_mask = 1 / (1 + (d0 / (d + 1e-6)) ** (2 * n))
        return filter_mask
 
    def apply_filter(self, fft_data, filter_mask):
        filtered_fft = fft_data * filter_mask
        filtered_image = np.abs(fft.ifft2(fft.ifftshift(filtered_fft)))
        return filtered_image.astype(np.uint8)
 
    def optimize_filter_parameters(self, filter_type, parameter_ranges, noisy_fft):
        print(f"\n正在优化 {filter_type} 滤波器参数...")
        best_psnr, best_ssim, best_params, best_image = -np.inf, -np.inf, None, None
        results, param_keys = [], list(parameter_ranges.keys())
        param_combinations = list(product(*parameter_ranges.values()))
 
        for params in param_combinations:
            param_dict = dict(zip(param_keys, params))
            try:
                # 创建滤波器+滤波
                f_mask = self.create_filter(filter_type, param_dict['d0'], param_dict.get('n',2)) if filter_type.startswith('butterworth') else self.create_filter(filter_type, param_dict['d0'])
                f_img = self.apply_filter(noisy_fft, f_mask)
                 
                # 计算指标
                psnr = metrics.peak_signal_noise_ratio(self.image, f_img)
                ssim = metrics.structural_similarity(self.image, f_img)
                results.append({'params': param_dict.copy(), 'psnr': psnr, 'ssim': ssim, 'image': f_img})
                 
                # 更新最优值
                if 0.7 * psnr + 0.3 * ssim * 100 > 0.7 * best_psnr + 0.3 * best_ssim * 100:
                    best_psnr, best_ssim, best_params, best_image = psnr, ssim, param_dict.copy(), f_img
            except: continue
 
        self.optimization_results[filter_type] = results
        return best_params, best_psnr, best_ssim, best_image
 
    def cascaded_filtering(self, noisy_fft, lowpass_params, highpass_params, alpha=0.5):
        lp_filter = self.create_filter('gaussian_lowpass', lowpass_params['d0'])
        hp_filter = self.create_filter('gaussian_highpass', highpass_params['d0'])
        enhanced_fft = noisy_fft * lp_filter * (1 + alpha * hp_filter)
        return self.apply_filter(enhanced_fft, np.ones_like(lp_filter))
 
    def analyze_results(self, original, processed, title):
        mse = metrics.mean_squared_error(original, processed)
        psnr = metrics.peak_signal_noise_ratio(original, processed)
        ssim = metrics.structural_similarity(original, processed)
        print(f"{title:25} - MSE: {mse:6.2f}, PSNR: {psnr:6.2f} dB, SSIM: {ssim:6.4f}")
        return {'mse': mse, 'psnr': psnr, 'ssim': ssim}
 
    def calculate_improvement_percentage(self, baseline, improved):
        p_imp = (improved['psnr'] - baseline['psnr']) / abs(baseline['psnr']) * 100
        s_imp = (improved['ssim'] - baseline['ssim']) / abs(baseline['ssim']) * 100
        return p_imp, s_imp
 
    def visualize_optimization_results(self, filter_type):
        if filter_type not in self.optimization_results: return
        res = self.optimization_results[filter_type]
        d0_vals, psnr_vals, ssim_vals = [r['params']['d0'] for r in res], [r['psnr'] for r in res], [r['ssim'] for r in res]
         
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        ax1.plot(d0_vals, psnr_vals, 'bo-', lw=2);ax1.set(xlabel='d0',ylabel='PSNR(dB)',title=f'{filter_type}-PSNR vs d0');ax1.grid(alpha=0.3)
        ax2.plot(d0_vals, ssim_vals, 'ro-', lw=2);ax2.set(xlabel='d0',ylabel='SSIM',title=f'{filter_type}-SSIM vs d0');ax2.grid(alpha=0.3)
        plt.tight_layout();plt.show()
 
    def visualize_comparison(self, images_dict, title, metrics_dict=None):
        n, cols = len(images_dict), min(4, len(images_dict))
        rows = (n + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols,5*rows))
        axes = np.array([axes]) if n == 1 else axes.flat
 
        for idx, (name, img) in enumerate(images_dict.items()):
            axes[idx].imshow(img, cmap='gray')
            t_text = name + (f"\nPSNR:{metrics_dict[name]['psnr']:.2f}dB, SSIM:{metrics_dict[name]['ssim']:.4f}" if metrics_dict and name in metrics_dict else "")
            axes[idx].set_title(t_text, fontsize=10);axes[idx].axis('off')
        for idx in range(n, len(axes)): axes[idx].set_visible(False)
        plt.suptitle(title, fontsize=16, y=0.98);plt.tight_layout();plt.show()
 
def main_optimized():
    image_path = r"C:\Users\Wei\PycharmProjects\PythonProject\shiyan3.jpg"
    analyzer = OptimizedImageFrequencyAnalyzer(image_path)
    print("=== 手部X光图像频域分析（优化版）===")
    print(f"图像尺寸: {analyzer.image.shape}")
 
    # 1. 添加噪声+基准指标
    noisy_image, fft_noisy = analyzer.add_gaussian_noise(0, 0.05)
    baseline_metrics = analyzer.analyze_results(analyzer.image, noisy_image, "加噪图像(基准)")
 
    # 2. 参数范围+遍历优化
    param_ranges = {
        'ideal_lowpass': {'d0': range(10,101,10)},
        'gaussian_lowpass': {'d0': range(10,101,10)},
        'butterworth_lowpass': {'d0': range(10,101,10), 'n': [1,2,3,4]},
        'gaussian_highpass': {'d0': range(5,51,5)}
    }
    optimized_results, optimization_metrics = {}, {}
    print("\n=== 滤波器参数优化 ===")
    for f_type in param_ranges.keys():
        b_params, b_psnr, b_ssim, b_img = analyzer.optimize_filter_parameters(f_type, param_ranges[f_type], fft_noisy)
        if b_params:
            analyzer.best_params[f_type] = b_params
            optimized_results[f_type], optimization_metrics[f_type] = b_img, {'psnr':b_psnr, 'ssim':b_ssim, 'params':b_params}
            p_imp, s_imp = analyzer.calculate_improvement_percentage(baseline_metrics, optimization_metrics[f_type])
            print(f"{f_type:20} - 最佳参数: {b_params} | PSNR: {b_psnr:6.2f}dB({p_imp:+.1f}%) | SSIM: {b_ssim:6.4f}({s_imp:+.1f}%)")
 
    # 3. 级联滤波
    print("\n=== 级联滤波优化 ===")
    if 'gaussian_lowpass' in analyzer.best_params and 'gaussian_highpass' in analyzer.best_params:
        cascaded_img = analyzer.cascaded_filtering(fft_noisy, analyzer.best_params['gaussian_lowpass'], analyzer.best_params['gaussian_highpass'], 0.3)
        cascaded_metrics = analyzer.analyze_results(analyzer.image, cascaded_img, "优化级联滤波")
        optimized_results['cascaded_optimized'], optimization_metrics['cascaded_optimized'] = cascaded_img, cascaded_metrics
        p_imp, s_imp = analyzer.calculate_improvement_percentage(baseline_metrics, cascaded_metrics)
        print(f"级联滤波改进 - PSNR: {p_imp:+.1f}%, SSIM: {s_imp:+.1f}%")
 
    # 4. 理想滤波对比
    print("\n=== 与原始图像直接比较（理想情况）===")
    for f_type in ['ideal_lowpass','gaussian_lowpass','butterworth_lowpass']:
        if f_type in analyzer.best_params:
            f_mask = analyzer.create_filter(f_type, analyzer.best_params[f_type]['d0'], analyzer.best_params[f_type].get('n',2)) if f_type.startswith('butterworth') else analyzer.create_filter(f_type, analyzer.best_params[f_type]['d0'])
            ideal_img = analyzer.apply_filter(analyzer.fft_shift_original, f_mask)
            analyzer.analyze_results(analyzer.image, ideal_img, f"理想{f_type}")
 
    # 5. 可视化全部结果
    print("\n=== 生成可视化结果 ===")
    analyzer.visualize_comparison({'原始图像':analyzer.image, '加噪图像':noisy_image}, "原始图像与加噪图像对比")
    filter_imgs = {k:v for k,v in optimized_results.items() if k!='cascaded_optimized'}
    analyzer.visualize_comparison(filter_imgs, "优化后的滤波器效果", optimization_metrics)
    if 'cascaded_optimized' in optimized_results:
        analyzer.visualize_comparison({'加噪图像':noisy_image, '优化级联滤波':optimized_results['cascaded_optimized']}, "级联滤波效果对比", {'加噪图像':baseline_metrics, '优化级联滤波':cascaded_metrics})
 
    # 6. 详细性能报告+最佳方案推荐
    print("\n" + "="*80 + "\n详细性能分析报告\n" + "="*80)
    print(f"\n基准性能（加噪图像）: PSNR: {baseline_metrics['psnr']:.2f} dB, SSIM: {baseline_metrics['ssim']:.4f}")
    print(f"\n各滤波器优化后性能对比:\n{'-'*80}\n{'滤波器':<20}{'PSNR(dB)':<12}{'改进(%)':<10}{'SSIM':<12}{'改进(%)':<10}{'最佳参数'}")
    print("-"*80)
    best_filter, best_score = None, -np.inf
    for f_type, metr in optimization_metrics.items():
        if f_type in analyzer.best_params:
            p_imp, s_imp = analyzer.calculate_improvement_percentage(baseline_metrics, metr)
            print(f"{f_type:<20}{metr['psnr']:<12.2f}{p_imp:<10.1f}{metr['ssim']:<12.4f}{s_imp:<10.1f}{str(analyzer.best_params[f_type])}")
            score = 0.7 * metr['psnr'] + 0.3 * metr['ssim'] * 100
            if score > best_score: best_score, best_filter = score, f_type
 
    # 7. 参数曲线可视化+保存最佳结果
    print(f"\n{'='*50}\n推荐方案总结\n{'='*50}")
    for f_type in ['gaussian_lowpass','butterworth_lowpass']: analyzer.visualize_optimization_results(f_type)
    if best_filter and best_filter in optimized_results:
        cv2.imwrite('best_denoised_image.jpg', optimized_results[best_filter])
        print(f"\n最佳滤波器: {best_filter} | 处理结果已保存为 'best_denoised_image.jpg'")
