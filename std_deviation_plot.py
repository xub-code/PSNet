import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

# ----------------------------------------
# 全局绘图配置 (与雷达图一致)
# ----------------------------------------
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'axes.unicode_minus': True,
    'figure.dpi': 600,
    'lines.linewidth': 0.6,
    'xtick.labelsize': 9,
    'ytick.labelsize': 9,
    'legend.fontsize': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 9
})

# ----------------------------------------
# 标准差数据
# ----------------------------------------
MODULES = ['Conv', 'DSC', 'LSA', 'LPS', 'LPSA', 'ASPP', 'DRASPP']
METRICS = ['Accuracy', 'Precision', 'Recall', 'F1-score', 'Specificity']
COLOR_PALETTE = [
    '#2c3e50', '#3498db', '#2ecc71',
    '#e74c3c', '#9b59b6', '#f39c12', '#40E0D0'
]

std_data = np.array([
    [0.61, 0.85, 0.64, 0.30, 0.63],
    [0.60, 0.59, 0.39, 0.33, 0.49],
    [0.25, 0.89, 0.32, 0.44, 0.52],
    [0.14, 0.87, 0.34, 0.61, 0.29],
    [0.21, 0.58, 0.95, 0.41, 0.35],
    [0.13, 0.21, 0.20, 0.17, 0.13],
    [0.08, 0.10, 0.16, 0.12, 0.06]
])

def plot_std_barchart(data: np.ndarray, filename: str):
    """
    绘制标准差分组条形图
    - data: 二维数组 (n_modules, n_metrics)
    - filename: 输出文件名
    """
    n_modules = len(MODULES)
    n_metrics = len(METRICS)

    # 创建图形：宽度再宽一点，高度固定为 3
    fig, ax = plt.subplots(figsize=(4.5, 2))

    # 条形位置和宽度
    bar_width = 0.13
    index = np.arange(n_metrics)
    offsets = np.linspace(
        -(n_modules-1) * bar_width / 2,
        (n_modules-1) * bar_width / 2,
        n_modules
    )

    # 绘制条形
    for i, (module, color) in enumerate(zip(MODULES, COLOR_PALETTE)):
        ax.bar(
            index + offsets[i],
            data[i],
            width=bar_width,
            color=color,
            alpha=0.85,
            edgecolor='black',
            linewidth=0.5,
            label=module
        )

    # 设置坐标轴和标签
    ax.set_xticks(index)
    ax.set_xticklabels(METRICS, rotation=0, ha='center')
    # ax.tick_params(axis='x', pad=8)  # 增加 x 轴标签与图形的间距
    ax.set_ylabel('Standard Deviation (%)', fontsize=9)

    # 网格和刻度
    ax.grid(axis='y', linestyle=':', linewidth=0.5, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_ylim(0, 1)

    # 图例：放在右侧中央
    ax.legend(
        ncol=1,
        loc='center left',
        bbox_to_anchor=(1.0, 0.5),
        frameon=False
    )

    # # 调整右侧边距，为图例留足空间
    # fig.subplots_adjust(right=0.80, bottom=0.15, top=0.90)

    # 紧凑布局并保存
    plt.tight_layout()
    fig.savefig(filename, dpi=600, bbox_inches='tight')
    plt.close(fig)

# 调用
plot_std_barchart(std_data, 'std_deviation_plot.png')
