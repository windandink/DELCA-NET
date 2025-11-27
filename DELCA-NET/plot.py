# 更新颜色以使右侧柱状图的配色稍微淡一点
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 构造数据
data = {
    'Channels': [4, 8, 16],
    3: [76.83, 77.44, 77.75],
    6: [76.92, 77.57, 77.88],
    9: [76.99, 77.63, 77.95],
    15: [76.95, 77.59, 78.01],
    21: [76.89, 77.54, 77.81]
}

df = pd.DataFrame(data)

# 颜色
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd']
lighter_colors = ['#aec7e8', '#ffbb78', '#98df8a', '#ff9896', '#c5b0d5']  # 稍微淡一点的颜色

# 创建图形
plt.figure(figsize=(12,5))

# 左图：折线图
plt.subplot(1,2,1)
for k, color in zip([3,6,9,15,21], colors):
    plt.plot(df['Channels'], df[k], marker='o', label=f'K={k}', color=color)
plt.xlabel('Channel Numbers')
plt.ylabel('Dice')
plt.title('(a)')
plt.legend()
plt.grid(True)

# 右图：柱状图
plt.subplot(1,2,2)
x = np.arange(len(df['Channels']))  # x 坐标
bar_width = 0.15

for i, (k, color) in enumerate(zip([3,6,9,15,21], lighter_colors)):
    plt.bar(x + i*bar_width, df[k], width=bar_width, label=f'K={k}', color=color)

plt.xlabel('Channel Numbers')
plt.ylabel('Dice')
plt.title('(b)')
plt.xticks(x + bar_width*2, df['Channels'])  # 对齐 x 轴标签
plt.ylim(76.6, 78.2)  # 设置 Y 轴起始值
plt.legend()
plt.grid(True, axis='y', linestyle='--', alpha=0.7)

# 调整布局
plt.tight_layout()
plt.show()
