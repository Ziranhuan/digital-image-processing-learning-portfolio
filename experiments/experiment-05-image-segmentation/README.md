# 实验五 数字图像分割

## 实验主题

本实验聚焦医学图像分割，使用多种分割算法比较不同方法在肺部 CT 图像上的表现，并结合预处理与指标分析评估分割效果。

## 包含文件

- `report.docx`：统一封面后的实验报告
- `code.py`：实验对应的 Python 实现

## 实验要点

- Otsu 阈值分割
- 自适应阈值分割
- K-Means 聚类分割
- GMM 分割
- 分水岭分割
- 区域生长分割
- 预处理增强与结果可视化

## 运行说明

```bash
python code.py
```

主要依赖包括 `numpy`、`opencv-python`、`matplotlib`、`scikit-image`、`scikit-learn`、`scipy`、`PyWavelets`。脚本运行前请检查医学图像输入路径和输出目录设置。
