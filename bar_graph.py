import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from matplotlib import rcParams

# ======================
# 1. 高级样式配置
# ======================
plt.rcParams['font.family'] = 'times new roman'  # 国际期刊推荐字体
plt.rcParams['axes.unicode_minus'] = False

# Nature期刊推荐参数 (https://www.nature.com/nature/for-authors/formatting-guide)
rcParams['font.size'] = 8  # 加大基础字号
rcParams['axes.labelsize'] = 8  # X/Y轴标签加大
rcParams['axes.linewidth'] = 1  # 坐标轴线宽
rcParams['xtick.major.size'] = 2  # 刻度线长度
rcParams['xtick.major.width'] = 0.8  # 刻度线宽
rcParams['ytick.major.size'] = 4
rcParams['ytick.major.width'] = 0.8
rcParams['figure.figsize'] = (2.2, 1.8)  # 适合单栏的黄金比例尺寸

# ======================
# 2. 数据准备优化
# ======================
data = {
    'Method': ['S1', 'S2', 'S3', 'S4'],
    'Accuracy': [99.44,
98.91,
99.12,
99.81,
],
    'Error': [0.15
,0.24
,0.21
,0.08

]
}

df = pd.DataFrame(data)

# ======================
# 3. 高级可视化配置
# ======================
fig, ax = plt.subplots()
colors = [
    '#ffffff',
    '#ffffff',
    '#ffffff',
    '#ffffff',
]

# 使用柱状图+误差棒组合（更适合方法比较）
bars = ax.bar(
    df['Method'],
    df['Accuracy'],
    yerr=df['Error'],
    color=colors,
    edgecolor='black',
    linewidth=0.8,
    error_kw={
        'ecolor': 'black',
        'elinewidth': 0.8,
        'capsize': 8,
        'capthick': 1.2
    }
)

# 减小x轴标签与坐标轴的距离
ax.tick_params(axis='x', pad=-2)  # 负值表示更靠近坐标轴

# 减小y轴标签与坐标轴的距离
ax.tick_params(axis='y', pad=-2)  # 负值表示更靠近坐标轴

# 如果需要调整轴标题与坐标轴的距离
# ax.set_xlabel('Method', labelpad=-1)  # 负值表示更靠近坐标轴
ax.set_ylabel('Accuracy', labelpad=-1)  # 负值表示更靠近坐标轴

# ======================
# 4. 精调坐标轴与网格
# ======================
ax.set_ylim(98.0, 100.0)
ax.set_yticks(np.arange(98.0, 100.01, 0.5))  # 更密集的刻度
ax.tick_params(axis='both', which='major', pad=4)  # 刻度标签间距

# 专业网格配置
ax.grid(
    True,
    axis='y',
    linestyle=':',
    linewidth=0.8,
    alpha=0.5,
    color='gray'
)

# ======================
# 5. 高级注释与标签 - 修改为误差棒上下分别显示平均值和标准差
# ======================
ax.set_ylabel('Accuracy(%)', fontweight='semibold')

# 动态调整的数据标签 - 误差棒上方显示平均值，下方显示标准差
for bar, error in zip(bars, df['Error']):
    height = bar.get_height()

    # 在误差棒上方显示平均值
    ax.text(
        bar.get_x() + bar.get_width() / 2.,
        height + error + 0.05,  # 稍微抬高一点避免重叠
        f'{height:.2f}',
        ha='center',
        va='bottom',
        fontsize=8,
    )

    # 在误差棒下方显示标准差
    ax.text(
        bar.get_x() + bar.get_width() / 2.,
        height - error - 0.15,  # 稍微降低一点
        f'±{error:.2f}',
        ha='center',
        va='top',
        fontsize=8,
        color='black'  # 使用红色以便区分
    )

# ======================
# 6. 专业后期处理
# ======================
sns.despine(left=True)  # 移除左侧轴线
ax.spines['bottom'].set_linewidth(1)  # 加强底部轴线

ax.hlines(99.81, 0, 3, colors='blue', linestyles=':', linewidth=0.8)

# ======================
# 7. 输出与保存
# ======================
plt.tight_layout()
plt.savefig(
    '1Accuracy.png',  # TIFF格式更受期刊欢迎
    dpi=600,
    bbox_inches='tight',
    pad_inches=0.01
)
plt.show()