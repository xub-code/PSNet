import numpy as np
import matplotlib.pyplot as plt

# ----------------------------------------
# 全局绘图配置（SCI 论文：Times New Roman，无中文）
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
})

# ----------------------------------------
# 数据与常量
# ----------------------------------------
MODULES = ['Conv', 'DSC', 'LSA', 'LPS', 'LPSA', 'ASPP', 'DRASPP']
METRICS = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'Specificity']
COLOR_PALETTE = [
    '#2c3e50', '#3498db', '#2ecc71',
    '#e74c3c', '#9b59b6', '#f39c12', '#40E0D0'
]

mean_data = np.array([
    [98.19, 98.59, 97.76, 98.15, 99.24],
    [98.69, 98.98, 98.56, 98.76, 99.44],
    [98.33, 98.59, 98.44, 98.50, 99.31],
    [99.17, 98.74, 98.96, 98.82, 99.66],
    [99.12, 99.39, 98.57, 98.94, 99.64],
    [99.66, 99.75, 99.70, 99.72, 99.86],
    [99.81, 99.85, 99.81, 99.83, 99.92]
])

# 角度计算
n_metrics = len(METRICS)
angles = np.linspace(0, 2 * np.pi, n_metrics, endpoint=False)

def plot_radar_chart_for_paper(data: np.ndarray,
                               filename: str,
                               ylim: tuple = (97, 100)):
    # 闭合数据
    closed_angles = np.concatenate([angles, [angles[0]]])
    closed_data = np.hstack([data, data[:, [0]]])

    # 创建极坐标图
    fig, ax = plt.subplots(
        figsize=(3, 3),
        subplot_kw={'projection': 'polar'}
    )
    ax.set_facecolor('white')

    # 收缩并左移坐标区
    ax.set_position([0.05, 0.1, 0.55, 0.8])

    # 绘制各模块
    for idx, (name, color) in enumerate(zip(MODULES, COLOR_PALETTE)):
        vals = closed_data[idx]
        ax.plot(closed_angles, vals, color=color,
                marker='o', markersize=1.8, label=name)
        ax.fill(closed_angles, vals, color=color, alpha=0.2)

    # 关闭默认 x 轴标签
    ax.set_xticks([])

    # 手动绘制指标标签到雷达图外侧
    start, end = ylim
    r_label = end+1 # 标签半径：略大于最高数据值
    for angle, label in zip(angles, METRICS):
        ax.text(
            angle, r_label, label,
            fontsize=9,
            fontfamily='serif',
            horizontalalignment='center',
            verticalalignment='center'
        )

    # 径向刻度
    radial_ticks = np.arange(start, end+1, 1)
    ax.set_yticks(radial_ticks)
    ax.set_yticklabels([f'{int(v)}' for v in radial_ticks], fontsize=9)
    ax.set_ylim(start, end)

    # 网格与刻度位置
    ax.grid(color='#AAAAAA', linestyle='-.', linewidth=0.5, alpha=0.7)
    ax.set_rlabel_position(45)

    # 图例放右侧中央
    ax.legend(
        loc='center left',
        bbox_to_anchor=(1.3, 0.5),
        title_fontsize=10,
        frameon=False,
        handlelength=0,
        handletextpad=0.5,
        markerscale=1.8
    )

    # 保存并关闭
    fig.savefig(filename, dpi=600, bbox_inches='tight')
    plt.close(fig)


# 调用示例
plot_radar_chart_for_paper(mean_data, 'radar_plot.png', ylim=(97, 100))
