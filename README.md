# Digital Image Processing Learning Portfolio

本仓库整理了《数字图像处理》课程中的 6 个实验和 1 个综合设计项目，内容包括实验报告、Python 代码、综合设计报告、答辩展示文件，以及为拆分与整理材料产生的中间文件。

## 仓库内容

- `experiments/`：6 个课程实验，每个实验单独成目录，包含 `README.md`、`report.docx`、`code.py`
- `projects/comprehensive-design/`：综合设计项目，包含项目说明、设计报告与展示文件
- `archive/raw-materials/`：原始总实验报告
- `archive/intermediate-files/`：拆分实验报告和整理封面时产生的中间文件
- `tools/`：用于统一实验报告封面的辅助脚本

## 实验目录

| 目录 | 主题 | 主要内容 |
| --- | --- | --- |
| `experiments/experiment-01-grayscale-processing` | 实验一 数字图像灰度级处理 | 灰度化、直方图均衡化、伽马校正、CLAHE、对数变换 |
| `experiments/experiment-02-spatial-filtering` | 实验二 数字图像空域滤波 | 噪声叠加、均值/中值/高斯/双边滤波、锐化与边缘检测 |
| `experiments/experiment-03-frequency-domain-analysis` | 实验三 数字图像频域分析与处理 | 频谱分析、低通/高通滤波、参数寻优、指标评估 |
| `experiments/experiment-04-wavelet-analysis` | 实验四 数字图像小波分析与处理 | 多层小波分解、小波阈值去噪、传统滤波对比 |
| `experiments/experiment-05-image-segmentation` | 实验五 数字图像分割 | Otsu、自适应阈值、K-Means、GMM、分水岭、区域生长 |
| `experiments/experiment-06-morphological-processing` | 实验六 数字图像形态学处理 | 二值分割、腐蚀/膨胀、开闭运算、面积筛选 |

## 综合设计项目

`projects/comprehensive-design/` 对应课程综合设计项目《融合 Transformer 与 CNN 的深度学习人脸图像修复方法》，围绕全局-局部注意力网络（GLAN）展开，保留了完整报告和展示文件。

## 运行环境

大部分脚本基于 Python 图像处理生态，常见依赖包括：

- `numpy`
- `opencv-python`
- `matplotlib`
- `scikit-image`
- `scipy`
- `PyWavelets`
- `pandas`
- `scikit-learn`

## 使用说明

- 大多数实验代码来自原始课程材料拆分结果，已按实验目录整理保存。
- 部分脚本内仍保留原始数据路径或本地文件路径，运行前需要根据自己的数据集位置修改 `image_path` 一类变量。
- `archive/intermediate-files/` 主要用于保留整理过程，不建议作为最终提交材料直接使用。

## 说明

- `tools/unify_report_covers.py` 用于统一六份实验报告的封面格式。
- `archive/raw-materials/数字图像处理实验报告.docx` 是拆分六个实验报告时使用的原始总报告。
- 实验一目录中的 `code.py` 保留了原始附录拆分出的代码文件；该脚本内容与实验二的空域滤波主题较为接近，仓库当前按原始材料保留，便于后续继续校对。
