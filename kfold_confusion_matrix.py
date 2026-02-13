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
from torchvision import transforms
from tqdm import tqdm
import matplotlib.pyplot as plt
from prettytable import PrettyTable

from my_dataset import MyDataSet
from cnn_vit import cnn_vit_tiny as create_model


# ------------------------------------------------------
# 1. 固定随机种子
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
# 2. K-fold split 一致性检查（互斥/并集）
# ------------------------------------------------------
def _normalize_path(p: str) -> str:
    """用于检测重复样本：把不同写法的相对/绝对路径统一成一个规范形式。"""
    return os.path.normpath(os.path.abspath(p))


def check_kfold_val_splits(split_dir="data_splits", k=5):
    """
    检查：
    1) 各折 val 集合是否互斥（是否有重复样本）
    2) 并集大小是否等于各折大小之和（无重复、无丢失就会相等）
    返回：fold_sets(list[set]), union_set(set), sum_sizes(int)
    """
    fold_sets = []
    union_set = set()
    sum_sizes = 0

    print("\n--- Checking K-Fold val splits (disjointness / union) ---")
    for fold in range(1, k + 1):
        val_set_path = os.path.join(split_dir, f"fold_{fold}_val_set.txt")
        if not os.path.exists(val_set_path):
            print(f"[Fold {fold}] split file missing: {val_set_path}")
            fold_sets.append(set())
            continue

        s = set()
        with open(val_set_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) != 2:
                    raise ValueError(f"Bad line format in {val_set_path}: {line}")
                img_path = parts[0].strip()
                s.add(_normalize_path(img_path))

        overlap = s & union_set
        print(f"[Fold {fold}] val size={len(s)} | overlap_with_prev={len(overlap)}")

        fold_sets.append(s)
        union_set |= s
        sum_sizes += len(s)

    print(f"sum_of_fold_sizes={sum_sizes}")
    print(f"unique_union_size={len(union_set)}")

    if sum_sizes == len(union_set):
        print("Split check ✅  各折 val 互斥（无重复样本）")
    else:
        print("Split check ⚠️  存在重复样本（或路径写法不一致导致）")
        print("建议：检查 fold_*_val_set.txt 是否有重复图片；或统一路径写法。")

    return fold_sets, union_set, sum_sizes


# ------------------------------------------------------
# 3. 混淆矩阵类
# ------------------------------------------------------
class ConfusionMatrix(object):
    """
    混淆矩阵类，支持多分类任务评估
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

    def plot(self, title_suffix=None, save_dir="plots/confusion_matrices"):
        """
        仅显示计数（不显示百分比）
        """
        os.makedirs(save_dir, exist_ok=True)

        plt.rcParams["font.family"] = "Times New Roman"
        plt.rcParams["axes.unicode_minus"] = False
        plt.rcParams["figure.dpi"] = 600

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

        ax.set_xticks(np.arange(self.num_classes + 1) - 0.5, minor=True)
        ax.set_yticks(np.arange(self.num_classes + 1) - 0.5, minor=True)
        ax.grid(which="minor", color="gray", linestyle="-", linewidth=0.4, alpha=0.4)
        ax.tick_params(which="minor", bottom=False, left=False)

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

        filename = f"confusion_matrix_{title_suffix}.png" if title_suffix else "confusion_matrix_unknown.png"
        save_path = os.path.join(save_dir, filename)

        plt.savefig(save_path, dpi=600, bbox_inches="tight", pad_inches=0.02)
        print(f"Saved: {save_path}")
        plt.close(fig)


# ------------------------------------------------------
# 4. 主程序
# ------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 1) 类别索引
    json_path = "./class_indices.json"
    assert os.path.exists(json_path), f"File {json_path} does not exist."
    with open(json_path, "r", encoding="utf-8") as f:
        class_indict = json.load(f)

    keys_sorted = sorted(class_indict.keys(), key=lambda x: int(x))
    labels = [class_indict[k] for k in keys_sorted]
    num_classes = len(labels)
    print("数据集类别顺序:", labels)

    # 2) split 文件一致性检查（可留在返稿版本里，审稿也更放心）
    fold_sets, union_set, sum_sizes = check_kfold_val_splits(split_dir="data_splits", k=5)

    # 3) 数据预处理
    val_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # 初始化总混淆矩阵（用于 pooled）
    total_confusion = ConfusionMatrix(num_classes=num_classes, labels=labels)

    evaluated_folds = 0
    expected_total_from_evaluated_folds = 0  # 期望总样本数（来自 val_list）
    processed_total = 0  # 实际跑过的总样本数（来自 batch 累计）

    # 4) 遍历五折
    for fold in range(1, 6):
        val_set_path = os.path.join("data_splits", f"fold_{fold}_val_set.txt")
        if not os.path.exists(val_set_path):
            print(f"Skipping Fold {fold}: {val_set_path} not found.")
            continue

        val_images_fold, val_labels_fold = [], []
        with open(val_set_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                if len(parts) != 2:
                    raise ValueError(f"Bad line format in {val_set_path}: {line}")
                img_path, label = parts[0].strip(), parts[1].strip()
                val_images_fold.append(img_path)
                val_labels_fold.append(int(label))

        expected_fold = len(val_images_fold)

        val_dataset = MyDataSet(
            images_path=val_images_fold,
            images_class=val_labels_fold,
            transform=val_transform
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=0,
            pin_memory=torch.cuda.is_available()
        )

        model = create_model(num_classes=num_classes).to(device)
        weight_path = f"./weights/best_fold{fold}.pth"
        if not os.path.exists(weight_path):
            print(f"Weight {weight_path} not found. Skipping evaluation for this fold.")
            continue

        state_dict = torch.load(weight_path, map_location=device)
        if any(k.startswith("module.") for k in state_dict.keys()):
            state_dict = {k.replace("module.", "", 1): v for k, v in state_dict.items()}

        model.load_state_dict(state_dict, strict=True)
        model.eval()

        fold_confusion = ConfusionMatrix(num_classes=num_classes, labels=labels)

        processed_fold = 0
        with torch.no_grad():
            for images, true_labels in tqdm(val_loader, desc=f"Fold {fold} Evaluating"):
                images = images.to(device, non_blocking=True)
                true_labels = true_labels.to(device, non_blocking=True)

                outputs = model(images)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                true_np = true_labels.cpu().numpy()

                fold_confusion.update(preds, true_np)
                total_confusion.update(preds, true_np)

                processed_fold += len(true_np)

        evaluated_folds += 1
        expected_total_from_evaluated_folds += expected_fold
        processed_total += processed_fold

        # fold 内一致性检查：val_list_len 应等于实际 processed
        if processed_fold != expected_fold:
            print(f"[Fold {fold}] ⚠️ processed_fold({processed_fold}) != val_list_len({expected_fold})")
            print("  可能原因：Dataset 内跳过坏样本/读取失败；或自定义 collate 过滤等。")
        else:
            print(f"[Fold {fold}] sample count check ✅ ({processed_fold})")

        print(f"\n--- Fold {fold} Summary ---")
        fold_confusion.summary()
        fold_confusion.plot(title_suffix=f"fold_{fold}")

    # 5) 生成 pooled 混淆矩阵（论文建议用这个）
    print("\n--- Generating Pooled Confusion Matrix (5-Fold OOF Aggregation) ---")
    if evaluated_folds == 0:
        print("No folds were evaluated. Please check your data_splits and weights paths.")
    else:
        print(f"Evaluated folds: {evaluated_folds}")
        print(f"Expected total samples from evaluated folds (sum of val lists): {expected_total_from_evaluated_folds}")
        print(f"Processed total samples (counted from batches): {processed_total}")
        print(f"Total confusion sum (matrix.sum): {int(total_confusion.matrix.sum())}")

        # 总一致性检查（最关键）
        if int(total_confusion.matrix.sum()) != processed_total:
            print("Total check ⚠️  matrix.sum != processed_total（评估过程可能丢样本/跳样本）")
        else:
            print("Total check ✅  matrix.sum 与 processed_total 一致")

        if processed_total != expected_total_from_evaluated_folds:
            print("Total check ⚠️  processed_total != sum(val_list_len)（可能有样本读取失败/被过滤）")
        else:
            print("Total check ✅  processed_total 与 sum(val_list_len) 一致")

        # 输出 pooled 图（整数计数）
        total_confusion.summary()
        total_confusion.plot(title_suffix="Pooled_5Fold")

    print("Done!")
