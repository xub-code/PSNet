import re
import pandas as pd

#

import pandas as pd


def extract_acc(line):
    """从行中提取Acc值"""
    parts = line.split(', ')
    for part in parts:
        if part.startswith('Acc='):
            return float(part.split('=')[1])
    return None


# 读取txt文件
with open(r"/Study/Ablation experiment\s51\fold_1_results.txt", 'r') as f:
    lines = f.readlines()

data = []
i = 0
while i < len(lines):
    line = lines[i].strip()

    # 检测Epoch行
    if line.startswith('Epoch'):
        try:
            epoch_num = int(line.split()[1])
        except (IndexError, ValueError):
            i += 1
            continue

        # 提取Train和Val行
        train_acc, val_acc = None, None
        if i + 1 < len(lines) and lines[i + 1].strip().startswith('Train:'):
            train_acc = extract_acc(lines[i + 1].strip())
        if i + 2 < len(lines) and lines[i + 2].strip().startswith('Val:'):
            val_acc = extract_acc(lines[i + 2].strip())

        if train_acc is not None and val_acc is not None:
            data.append([epoch_num, train_acc, val_acc])
            i += 3  # 跳过已处理的三行
        else:
            i += 1  # 格式错误时逐行处理
    # 检测到结束标记时停止
    elif line.startswith('=================================================='):
        break
    else:
        i += 1

# 保存到Excel
df = pd.DataFrame(data, columns=['Epoch', 'Train Acc', 'Val Acc'])
df.to_excel('training_metrics.xlsx', index=False)
print("数据已成功保存到 training_metrics.xlsx")