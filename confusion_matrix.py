# =========================
# 0) 必须最先设置环境变量（在 import torch/numpy 之前）
# =========================
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # 解决 OMP Error #15（workaround）
# 如仍有线程/性能问题，可酌情打开下面两行（会降低并行度）
# os.environ.setdefault("OMP_NUM_THREADS", "1")
# os.environ.setdefault("MKL_NUM_THREADS", "1")

import json
import torch
import numpy as np
import random
from tqdm import tqdm
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from prettytable import PrettyTable

from cnn_vit import cnn_vit_tiny as create_model


# ------------------------------------------------------
# 1. 设置随机种子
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


# ------------------------------------------------------
# 2. 自定义数据集（保持简单稳定）
# ------------------------------------------------------
class TestDataSet(Dataset):
    """
    读取格式：
    test_dir/
        classA/xxx.jpg
        classB/yyy.jpg
    classA/classB 必须能在 class_indices.json 的 value 里找到
    """

    def __init__(self, data_dir, transform, class_indict):
        self.images_path = []
        self.images_label = []
        self.transform = transform

        # class_name -> index
        class_folder_to_label = {v: int(k) for k, v in class_indict.items()}

        # 遍历类别文件夹
        for class_folder in os.listdir(data_dir):
            class_folder_path = os.path.join(data_dir, class_folder)
            if not os.path.isdir(class_folder_path):
                continue

            true_class = class_folder_to_label.get(class_folder, None)
            if true_class is None:
                # 文件夹名不在 json 里：直接跳过（也可以改成 raise）
                continue

            for img_file in os.listdir(class_folder_path):
                img_path = os.path.join(class_folder_path, img_file)
                # 可按需过滤后缀
                self.images_path.append(img_path)
                self.images_label.append(true_class)

        print(f"Loaded {len(self.images_path)} test images.")

    def __len__(self):
        return len(self.images_path)

    def __getitem__(self, idx):
        img = Image.open(self.images_path[idx]).convert("RGB")
        label = self.images_label[idx]
        if self.transform is not None:
            img = self.transform(img)
        return img, label


# ------------------------------------------------------
# 3. 混淆矩阵类（严格一致版：只显示计数）
# ------------------------------------------------------
class ConfusionMatrix(object):
    """
    matrix[pred, true]
    """

    def __init__(self, num_classes: int, labels: list):
        self.matrix = np.zeros((num_classes, num_classes), dtype=np.float64)
        self.num_classes = num_classes
        self.labels = labels

    def update(self, preds, labels):
        for p, t in zip(preds, labels):
            if 0 <= p < self.num_classes and 0 <= t < self.num_classes:
                self.matrix[p, t] += 1
            else:
                raise ValueError(f"Label out of range: pred={p}, true={t}, num_classes={self.num_classes}")

    def summary(self):
        total = np.sum(self.matrix)
        sum_TP = np.trace(self.matrix)
        acc = (sum_TP / total) if total != 0 else 0.0
        print(f"Overall Accuracy: {acc:.4f}")

        table = PrettyTable()
        table.field_names = ["Class", "Precision (%)", "Recall (%)", "Specificity (%)"]

        for i in range(self.num_classes):
            TP = self.matrix[i, i]
            FP = np.sum(self.matrix[i, :]) - TP
            FN = np.sum(self.matrix[:, i]) - TP
            TN = total - TP - FP - FN

            precision = TP / (TP + FP) * 100 if (TP + FP) != 0 else 0.0
            recall = TP / (TP + FN) * 100 if (TP + FN) != 0 else 0.0
            specificity = TN / (TN + FP) * 100 if (TN + FP) != 0 else 0.0

            table.add_row([self.labels[i], f"{precision:.3f}", f"{recall:.3f}", f"{specificity:.3f}"])

        print(table)

    def plot(self, title_suffix="test", save_dir="plots/confusion_matrices"):
        """
        仅显示计数（不显示百分比）
        """
        os.makedirs(save_dir, exist_ok=True)

        plt.rcParams["font.family"] = "Times New Roman"
        plt.rcParams["axes.unicode_minus"] = False
        plt.rcParams["figure.dpi"] = 600

        # Matplotlib 3.7+ 推荐写法
        try:
            from matplotlib import colormaps
            cmap = colormaps.get_cmap("Blues")
        except Exception:
            cmap = plt.get_cmap("Blues")

        matrix = self.matrix

        fig, ax = plt.subplots(figsize=(1.3, 1.3))
        ax.imshow(matrix, cmap=cmap, interpolation="nearest", aspect="equal")

        ax.set_xlabel("true label", fontsize=8, labelpad=0.02)
        ax.set_ylabel("prediction label", fontsize=8, labelpad=0.02)

        plt.subplots_adjust(left=0.1, bottom=0.1, right=0.9, top=0.9)

        tick_marks = np.arange(len(self.labels))
        ax.set_xticks(tick_marks)
        ax.set_yticks(tick_marks)

        ax.set_xticklabels(self.labels, rotation=0, ha="right", rotation_mode="anchor", fontsize=8)
        ax.set_yticklabels(self.labels, rotation=90, va="center", fontsize=8)

        # 网格线
        ax.set_xticks(np.arange(self.num_classes + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(self.num_classes + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.4, alpha=0.4)
        ax.tick_params(which="minor", bottom=False, left=False)

        # 填充计数
        thresh = matrix.max() / 2.0 if matrix.size > 0 else 0.0
        for i in range(self.num_classes):
            for j in range(self.num_classes):
                count = matrix[i, j]
                if abs(count - round(count)) < 1e-5:
                    text = str(int(round(count)))
                else:
                    text = f"{count:.1f}"

                ax.text(
                    j, i, text,
                    ha="center", va="center",
                    color="white" if count > thresh else "black",
                    fontsize=8
                )

        filename = f"confusion_matrix_{title_suffix}.png"
        save_path = os.path.join(save_dir, filename)
        plt.savefig(save_path, dpi=600, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved: {save_path}")
        plt.close(fig)


# ------------------------------------------------------
# 4. 主程序
# ------------------------------------------------------
def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1) 加载类别索引 JSON（按 key 整数排序，保证顺序稳定）
    json_path = "./class_indices.json"
    assert os.path.exists(json_path), f"File {json_path} does not exist."
    with open(json_path, "r", encoding="utf-8") as f:
        class_indict = json.load(f)

    keys_sorted = sorted(class_indict.keys(), key=lambda x: int(x))
    labels = [class_indict[k] for k in keys_sorted]
    num_classes = len(labels)
    print("数据集类别顺序:", labels)

    # 2) 数据预处理
    test_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 3) 加载测试数据集
    test_dir = r"../oasis/test"
    assert os.path.exists(test_dir), f"Directory {test_dir} does not exist."

    test_dataset = TestDataSet(
        data_dir=test_dir,
        transform=test_transform,
        class_indict=class_indict
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=32,
        shuffle=False,
        num_workers=0,  # Windows 更稳；Linux 可改大
        pin_memory=torch.cuda.is_available()
    )

    # 4) 加载模型（兼容 DataParallel 的 module. 前缀）
    model = create_model(num_classes=num_classes).to(device)
    weight_path = "./weights/best.pth"
    assert os.path.exists(weight_path), f"Weight file {weight_path} not found!"

    state_dict = torch.load(weight_path, map_location=device)
    if isinstance(state_dict, dict) and any(k.startswith("module.") for k in state_dict.keys()):
        state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict, strict=True)
    model.eval()

    # 5) 预测与更新 + 样本数校验
    confusion_matrix = ConfusionMatrix(num_classes=num_classes, labels=labels)

    processed_total = 0
    with torch.no_grad():
        for images, true_labels in tqdm(test_loader, desc="Testing"):
            images = images.to(device, non_blocking=True)
            true_labels = true_labels.to(device, non_blocking=True)

            outputs = model(images)
            preds = torch.argmax(outputs, dim=1).cpu().numpy()
            true_np = true_labels.cpu().numpy()

            confusion_matrix.update(preds, true_np)
            processed_total += len(true_np)

    # 6) 一致性检查
    expected_total = len(test_dataset)
    matrix_sum = int(confusion_matrix.matrix.sum())

    print("\n--- Sample Count Check ---")
    print(f"expected_total (len(dataset)): {expected_total}")
    print(f"processed_total (from batches): {processed_total}")
    print(f"matrix_sum (confusion.sum): {matrix_sum}")

    if processed_total != expected_total:
        print("Total check ⚠️  processed_total != len(dataset)（可能有样本读取失败/被过滤）")
    else:
        print("Total check ✅  processed_total 与 len(dataset) 一致")

    if matrix_sum != processed_total:
        print("Total check ⚠️  matrix_sum != processed_total（更新逻辑或标签范围可能异常）")
    else:
        print("Total check ✅  matrix_sum 与 processed_total 一致")

    # 7) 输出结果与绘图
    confusion_matrix.summary()
    confusion_matrix.plot(title_suffix="test")


if __name__ == "__main__":
    main()
