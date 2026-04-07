import cv2
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
 
# 设置中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False
 
# ==================== 1. 图像读取与预处理 ====================
image_path = r"C:\Users\Wei\PycharmProjects\PythonProject\shiyan6--.png"
 
# 检查文件是否存在
if not Path(image_path).exists():
    raise FileNotFoundError(f"图像文件不存在: {image_path}")
 
# 读取图像（彩色模式）
image = cv2.imread(image_path)
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)  # 转换为RGB格式
 
# 转换为灰度图用于分割
gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
 
# 高斯模糊降噪
blurred = cv2.GaussianBlur(gray, (5, 5), 0)
 
# ==================== 2. 图像分割（OTSU阈值分割） ====================
# 应用OTSU自动阈值分割
ret, binary_seg = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
 
# 生成掩码（二值图像）
mask = binary_seg.astype(np.uint8)
 
# ==================== 3. 形态学操作 ====================
# 定义结构元素（内核）
kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
 
# 3.1 腐蚀操作 - 消除小物体，分离连接区域
erosion = cv2.erode(mask, kernel, iterations=2)
 
# 3.2 膨胀操作 - 填充孔洞，连接临近区域
dilation = cv2.dilate(mask, kernel, iterations=2)
 
# 3.3 开运算 - 先腐蚀后膨胀（去除小噪声）
opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
 
# 3.4 闭运算 - 先膨胀后腐蚀（填充内部孔洞）
closing = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
 
# ==================== 4. 结果可视化 ====================
fig, axes = plt.subplots(2, 4, figsize=(16, 10))
fig.suptitle('图像分割与形态学操作效果对比', fontsize=16, fontweight='bold')
 
# 第一行
axes[0, 0].imshow(image)
axes[0, 0].set_title('原始图像')
axes[0, 0].axis('off')
 
axes[0, 1].imshow(mask, cmap='gray')
axes[0, 1].set_title(f'OTSU分割结果\n(阈值={ret:.2f})')
axes[0, 1].axis('off')
 
axes[0, 2].imshow(erosion, cmap='gray')
axes[0, 2].set_title('腐蚀操作\n(消除小物体)')
axes[0, 2].axis('off')
 
axes[0, 3].imshow(dilation, cmap='gray')
axes[0, 3].set_title('膨胀操作\n(填充孔洞)')
axes[0, 3].axis('off')
 
# 第二行
axes[1, 0].imshow(opening, cmap='gray')
axes[1, 0].set_title('开运算\n(去噪+平滑)')
axes[1, 0].axis('off')
 
axes[1, 1].imshow(closing, cmap='gray')
axes[1, 1].set_title('闭运算\n(填充+连接)')
axes[1, 1].axis('off')
 
# 提取关键目标（使用闭运算后效果最好）
cleaned_result = cv2.bitwise_and(image, image, mask=closing)
axes[1, 2].imshow(cleaned_result)
axes[1, 2].set_title('最终提取结果\n(应用闭运算)')
axes[1, 2].axis('off')
 
# 差异对比图
diff = cv2.absdiff(mask, closing)
axes[1, 3].imshow(diff, cmap='hot')
axes[1, 3].set_title('分割与闭运算差异')
axes[1, 3].axis('off')
 
plt.tight_layout()
plt.show()
 
 
# ==================== 5. 量化分析 ====================
def calculate_metrics(binary_img):
    """计算二值图像的统计指标"""
    total_pixels = binary_img.size
    white_pixels = np.sum(binary_img == 255)
    black_pixels = np.sum(binary_img == 0)
    white_ratio = white_pixels / total_pixels * 100
 
    # 计算孔洞数量（黑色区域中的白色连通域）
    inverted = cv2.bitwise_not(binary_img)
    num_labels, _, _, _ = cv2.connectedComponentsWithStats(inverted, connectivity=8)
    holes = max(0, num_labels - 1)  # 减去背景
 
    return {
        '前景占比(%)': f"{white_ratio:.2f}",
        '孔洞数量': holes,
        '前景像素数': white_pixels,
        '背景像素数': black_pixels
    }
 
 
# 打印各阶段效果分析
print("=" * 60)
print("图像分割与形态学操作影响分析")
print("=" * 60)
 
methods = {
    '原始分割': mask,
    '腐蚀后': erosion,
    '膨胀后': dilation,
    '开运算': opening,
    '闭运算': closing
}
 
for name, img in methods.items():
    metrics = calculate_metrics(img)
    print(f"\n{name}:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")
