import os
import json
import torch
import numpy as np
import random
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from tqdm import tqdm
from torchvision import transforms

# 尝试导入依赖
try:
    from my_dataset import MyDataSet
    from cnn_vit import cnn_vit_tiny as create_model
except ImportError:
    print("Error: 'my_dataset.py' or 'cnn_vit.py' not found.")
    exit()


# ------------------------------------------------------
# 1. 基础配置
# ------------------------------------------------------
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed()

# 全局风格
plt.rcParams["font.family"] = "Times New Roman"
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['figure.dpi'] = 600


# ------------------------------------------------------
# 2. 绘图函数 (右上角图例版)
# ------------------------------------------------------
def plot_tsne_final(features, labels, class_names, fold_idx, save_dir, colors):
    print(f"Plotting Fold {fold_idx} (Top-Right Legend)...")

    # t-SNE 降维
    tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto')
    X_tsne = tsne.fit_transform(features)

    # 画布保持 1.6 x 1.6 英寸
    fig, ax = plt.subplots(figsize=(1.6, 1.6))

    # --- 绘制散点 ---
    for i, class_name in enumerate(class_names):
        indices = labels == i
        ax.scatter(X_tsne[indices, 0], X_tsne[indices, 1],
                   c=colors[i],
                   label=class_name,
                   alpha=0.9,
                   s=2.5,  # 散点大小
                   linewidths=0)

    # --- 坐标轴调整 (大字号) ---
    ax.set_xlabel('Dimension 1', fontsize=8, labelpad=0.5)
    ax.set_ylabel('Dimension 2', fontsize=8, labelpad=0.5)

    # 刻度文字
    ax.tick_params(axis='both', which='major', labelsize=7, pad=1, length=2, width=0.4)

    # 边框线
    for spine in ax.spines.values():
        spine.set_linewidth(0.5)

    # 去除顶部和右侧边框
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    # --- 图例优化 (紧贴右上角) ---
    legend = ax.legend(
        fontsize=6,  # 字号适中，太大会盖住数据
        loc='upper right',  # 【关键】锁定右上角
        bbox_to_anchor=(1.0, 1.0),  # 【关键】紧贴边框坐标 (1.0, 1.0)
        frameon=True,  # 显示背景框
        framealpha=0.5,  # 半透明背景
        edgecolor='none',  # 无边框
        handletextpad=0.1,  # 图标和字的间距
        borderpad=0.2,  # 边框内留白极小
        markerscale=2.0,  # 图标放大便于识别
        labelspacing=0.15,  # 行间距压缩
        handlelength=1.0  # 图标长度压缩
    )

    # 强制让图例文字不透明
    for text in legend.get_texts():
        text.set_alpha(1.0)

    # --- 布局锁定 ---
    # 留出左下角给大字号坐标轴
    plt.subplots_adjust(left=0.22, bottom=0.22, right=0.98, top=0.98)

    # 保存
    save_path = os.path.join(save_dir, f"tsne_fold_{fold_idx}.png")
    plt.savefig(save_path, dpi=600, bbox_inches='tight', pad_inches=0.01)
    plt.close()


# 提取特征的辅助函数
def get_features(model, loader, device):
    features_list = []
    labels_list = []

    def hook_fn(module, input, output):
        features_list.append(input[0].cpu().detach().numpy())

    try:
        handle = model.head.register_forward_hook(hook_fn)
    except AttributeError:
        try:
            handle = model.fc.register_forward_hook(hook_fn)
        except AttributeError:
            print("Error: Cannot find classification head.")
            exit()

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="Extracting"):
            images = images.to(device)
            _ = model(images)
            labels_list.append(labels.numpy())

    handle.remove()
    return np.concatenate(features_list, axis=0), np.concatenate(labels_list, axis=0)


# ------------------------------------------------------
# 3. 主程序
# ------------------------------------------------------
if __name__ == '__main__':
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    SAVE_DIR = "plots/tsne_topright_legend"
    os.makedirs(SAVE_DIR, exist_ok=True)

    # 加载标签
    json_path = './class_indices.json'
    with open(json_path, 'r') as f:
        class_indict = json.load(f)
    labels_map = [class_indict[str(i)] for i in range(len(class_indict))]
    num_classes = len(labels_map)

    # 颜色 (蓝, 橙, 绿, 红)
    COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 循环 5 折
    for fold in range(1, 6):
        print(f"\n--- Processing Fold {fold} ---")

        # 读数据
        val_set_path = os.path.join("data_splits", f"fold_{fold}_val_set.txt")
        if not os.path.exists(val_set_path): continue

        val_images, val_labels = [], []
        with open(val_set_path, 'r') as f:
            for line in f:
                if line.strip():
                    p, l = line.strip().split(',')
                    val_images.append(p)
                    val_labels.append(int(l))

        val_dataset = MyDataSet(val_images, val_labels, transform=val_transform)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=32, shuffle=False)

        # Load Model
        weight_path = f"./weights/best_fold{fold}.pth"
        if not os.path.exists(weight_path): continue

        model = create_model(num_classes=num_classes).to(device)
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.eval()

        # 绘图
        feats, labs = get_features(model, val_loader, device)
        plot_tsne_final(feats, labs, labels_map, fold, SAVE_DIR, COLORS)

    print(f"\n✅ 完成！图片已保存至 {SAVE_DIR}。")
    print("提示：图例现已紧贴右上角，且背景半透明。")