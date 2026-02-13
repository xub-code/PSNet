import os
import json
import torch
import torchvision
import numpy as np
import random
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from my_dataset import MyDataSet
from cnn_vit import cnn_vit_tiny as create_model
from sklearn.metrics import precision_recall_curve, average_precision_score
from sklearn.preprocessing import label_binarize



# 固定随机种子（与训练/混淆矩阵代码一致）
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed()


def load_class_names(json_path='class_indices.json'):
    """加载类别名称和索引"""
    with open(json_path, 'r') as f:
        class_indict = json.load(f)
    return list(class_indict.values()), class_indict  # 返回类别名称和索引字典


def load_fold_validation_data(fold):
    """加载第fold折的验证集数据"""
    val_set_path = os.path.join('data_splits', f'fold_{fold}_val_set.txt')
    with open(val_set_path, 'r') as f:
        lines = [line.strip().split(',') for line in f]
    val_images = [line[0] for line in lines]
    val_labels = [int(line[1]) for line in lines]
    return val_images, val_labels


def create_validation_loader(val_images, val_labels, batch_size=32):
    """创建验证集数据加载器（预处理与训练时一致）"""
    val_transform = transforms.Compose([transforms.Resize(256),
                                       transforms.CenterCrop(224),
                                       transforms.ToTensor(),
                                       transforms.Normalize([0.485, 0.456, 0.406],
                                                            [0.229, 0.224, 0.225])
    ])
    val_dataset = MyDataSet(
        images_path=val_images,
        images_class=val_labels,
        transform=val_transform
    )
    return torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,  # 根据系统调整（Windows设为0，Linux设为2）
        pin_memory=True
    )


def load_model(fold, num_classes, device):  # 显式传递 class_names
    """加载第fold折的最佳模型"""
    model = create_model(
        num_classes=num_classes,
    ).to(device)
    weight_path = os.path.join('weights', f'best_fold{fold}.pth')
    assert os.path.exists(weight_path), f"权重文件 {weight_path} 不存在"
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()
    return model


def plot_pr_curve_for_fold(fold, val_loader, model, class_names, num_classes, device, save_dir='plots/pr_curves'):
    """绘制单折PR曲线"""
    os.makedirs(save_dir, exist_ok=True)
    y_true = []
    y_scores = []

    with torch.no_grad():
        for batch in tqdm(val_loader, desc=f"Fold {fold} PR数据收集"):
            images, true_labels = batch
            images = images.to(device)
            true_labels = true_labels.to(device)

            # 获取原始logits并转换为概率
            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()

            y_true.extend(true_labels.cpu().numpy())
            y_scores.extend(probs)

    y_true = np.array(y_true)
    y_scores = np.array(y_scores)
    y_true_bin = label_binarize(y_true, classes=range(num_classes))  # 二值化标签

    plt.figure(figsize=(8, 6))
    plt.rcParams.update({
        'font.family': 'Times New Roman',
        'font.size': 12,
        'figure.facecolor': 'whitesmoke',
        'axes.facecolor': '#f0f0f0'
    })

    for i in range(num_classes):
        precision, recall, _ = precision_recall_curve(y_true_bin[:, i], y_scores[:, i])
        ap = average_precision_score(y_true_bin[:, i], y_scores[:, i])
        plt.plot(recall, precision, linewidth=1,
                 label=f"{class_names[i]} (AP = {ap:.4f})")
    plt.plot([1, 0], [0, 1], linestyle='--', color='gray', alpha=0.7, label='Random Guess')
    plt.xlabel('Recall', fontsize=14)
    plt.ylabel('Precision', fontsize=14)
    plt.title(f'Fold {fold} Precision-Recall Curve', fontsize=16)
    plt.legend(fontsize=12)
    plt.grid(linestyle='--', alpha=0.6)
    plt.xlim([-0.05, 1.05])
    plt.ylim([-0.05, 1.05])
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'fold_{fold}_pr_curve.png'), dpi=300)
    plt.close()


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 加载类别信息（提前加载 class_names）
    class_names, _ = load_class_names()  # 获取类别名称
    num_classes = len(class_names)

    for fold in range(1, 6):  # 五折交叉验证（fold 1-5）
        print(f"\nProcessing Fold {fold}...")

        # 1. 加载验证集数据
        val_images, val_labels = load_fold_validation_data(fold)

        # 2. 创建数据加载器
        val_loader = create_validation_loader(val_images, val_labels)

        model = load_model(fold, num_classes, device)

        # 4. 绘制PR曲线
        plot_pr_curve_for_fold(fold, val_loader, model, class_names, num_classes, device)

    print("所有折的PR曲线绘制完成！结果保存在 plots/pr_curves/ 目录")


if __name__ == '__main__':
    main()
