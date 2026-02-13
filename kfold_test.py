# import os
# import json
# import torch
# import numpy as np
# from torchvision import transforms
# from tqdm import tqdm
# from prettytable import PrettyTable
# from my_dataset import MyDataSet
# from cnn_vit import cnn_vit_tiny as create_model
# from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
# import random
#
#
# # 固定随机种子
# def set_seed(seed=42):
#     random.seed(seed)
#     np.random.seed(seed)
#     torch.manual_seed(seed)
#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)
#         torch.backends.cudnn.deterministic = True
#         torch.backends.cudnn.benchmark = False
#
#
# set_seed()
#
#
# class MetricsCalculator:
#     def __init__(self, num_classes, labels):
#         self.num_classes = num_classes
#         self.labels = labels
#         self.all_fold_metrics = []  # 存储每折的指标
#
#     def calculate_metrics(self, fold, val_loader, model, device):
#         """计算单折的各项指标"""
#         y_true = []
#         y_pred = []
#
#         with torch.no_grad():
#             for batch in tqdm(val_loader, desc=f"Fold {fold} Predicting"):
#                 images, true_labels = batch
#                 images = images.to(device)
#                 true_labels = true_labels.to(device)
#
#                 outputs = model(images)
#                 preds = torch.argmax(outputs, dim=1).cpu().numpy()
#                 y_true.extend(true_labels.cpu().numpy())
#                 y_pred.extend(preds)
#
#         y_true = np.array(y_true)
#         y_pred = np.array(y_pred)
#
#         # 计算准确率
#         accuracy = np.sum(y_true == y_pred) / len(y_true)
#
#         # 计算每个类别的精确率、召回率、F1
#         precision = precision_score(y_true, y_pred, average=None)
#         recall = recall_score(y_true, y_pred, average=None)
#         f1 = f1_score(y_true, y_pred, average=None)
#
#         # 计算每个类别的特异性
#         specificity = []
#         cm = confusion_matrix(y_true, y_pred)
#         for i in range(self.num_classes):
#             tn = np.sum(np.delete(np.delete(cm, i, axis=0), i, axis=1))
#             fp = np.sum(np.delete(cm[:, i], i))
#             if tn + fp == 0:
#                 specificity.append(0)
#             else:
#                 specificity.append(tn / (tn + fp))
#         specificity = np.array(specificity)
#
#         # 计算每个类别的Accuracy
#         class_accuracies = []
#         for i in range(self.num_classes):
#             class_indices = np.where(y_true == i)[0]
#             if len(class_indices) == 0:
#                 class_accuracies.append(0)
#                 continue
#             class_correct = np.sum(y_pred[class_indices] == i)
#             class_accuracy = class_correct / len(class_indices)
#             class_accuracies.append(class_accuracy)
#         class_accuracies = np.array(class_accuracies)
#
#         return {
#             "fold": fold,
#             "accuracy": accuracy,
#             "precision": precision,
#             "recall": recall,
#             "f1": f1,
#             "specificity": specificity,
#             "class_accuracies": class_accuracies  # 新增类别准确率
#         }
#
#     def print_results(self):
#         """打印每一折的指标、每一折的类别平均指标以及所有折的类别平均指标"""
#         table = PrettyTable()
#         table.title = "每一折的指标"
#         headers = ["Fold"] + ["Accuracy"]
#         for label in self.labels:
#             headers.extend([f"{label} Acc", f"{label} Prec", f"{label} Rec", f"{label} F1", f"{label} Spec"])
#         headers.extend(["Avg Acc", "Avg Prec", "Avg Rec", "Avg F1", "Avg Spec"])
#         table.field_names = headers
#
#         all_accuracies = []
#         all_class_accuracies = []
#         all_precisions = []
#         all_recalls = []
#         all_f1s = []
#         all_specificities = []
#
#         for fold_metrics in self.all_fold_metrics:
#             row = [fold_metrics["fold"]]
#             accuracy_percentage = "{:.2f}%".format(fold_metrics["accuracy"] * 100)
#             row.append(accuracy_percentage)
#             class_accuracies = []
#             precisions = []
#             recalls = []
#             f1s = []
#             specificities = []
#             for i in range(self.num_classes):
#                 accuracy_percentage = "{:.2f}%".format(fold_metrics["class_accuracies"][i] * 100)
#                 precision_percentage = "{:.2f}%".format(fold_metrics["precision"][i] * 100)
#                 recall_percentage = "{:.2f}%".format(fold_metrics["recall"][i] * 100)
#                 f1_percentage = "{:.2f}%".format(fold_metrics["f1"][i] * 100)
#                 specificity_percentage = "{:.2f}%".format(fold_metrics["specificity"][i] * 100)
#
#                 class_accuracies.append(fold_metrics["class_accuracies"][i])
#                 precisions.append(fold_metrics["precision"][i])
#                 recalls.append(fold_metrics["recall"][i])
#                 f1s.append(fold_metrics["f1"][i])
#                 specificities.append(fold_metrics["specificity"][i])
#
#                 row.extend([accuracy_percentage, precision_percentage, recall_percentage, f1_percentage,
#                             specificity_percentage])
#
#             avg_accuracy = np.mean(class_accuracies)
#             avg_precision = np.mean(precisions)
#             avg_recall = np.mean(recalls)
#             avg_f1 = np.mean(f1s)
#             avg_specificity = np.mean(specificities)
#
#             avg_accuracy_percentage = "{:.2f}%".format(avg_accuracy * 100)
#             avg_precision_percentage = "{:.2f}%".format(avg_precision * 100)
#             avg_recall_percentage = "{:.2f}%".format(avg_recall * 100)
#             avg_f1_percentage = "{:.2f}%".format(avg_f1 * 100)
#             avg_specificity_percentage = "{:.2f}%".format(avg_specificity * 100)
#
#             row.extend([avg_accuracy_percentage, avg_precision_percentage, avg_recall_percentage, avg_f1_percentage,
#                         avg_specificity_percentage])
#             table.add_row(row)
#
#             all_accuracies.append(fold_metrics["accuracy"])
#             all_class_accuracies.append(class_accuracies)
#             all_precisions.append(precisions)
#             all_recalls.append(recalls)
#             all_f1s.append(f1s)
#             all_specificities.append(specificities)
#
#         all_accuracies = np.array(all_accuracies)
#         all_class_accuracies = np.array(all_class_accuracies)
#         all_precisions = np.array(all_precisions)
#         all_recalls = np.array(all_recalls)
#         all_f1s = np.array(all_f1s)
#         all_specificities = np.array(all_specificities)
#
#         overall_avg_accuracy = np.mean(all_accuracies)
#         overall_avg_class_accuracies = np.mean(all_class_accuracies, axis=0)
#         overall_avg_precisions = np.mean(all_precisions, axis=0)
#         overall_avg_recalls = np.mean(all_recalls, axis=0)
#         overall_avg_f1s = np.mean(all_f1s, axis=0)
#         overall_avg_specificities = np.mean(all_specificities, axis=0)
#
#         overall_avg_accuracy_all = np.mean(overall_avg_class_accuracies)
#         overall_avg_precision = np.mean(overall_avg_precisions)
#         overall_avg_recall = np.mean(overall_avg_recalls)
#         overall_avg_f1 = np.mean(overall_avg_f1s)
#         overall_avg_specificity = np.mean(overall_avg_specificities)
#
#         overall_accuracy_std = np.std(all_accuracies)
#         overall_class_accuracy_std = np.std(all_class_accuracies, axis=0)
#         overall_precision_std = np.std(all_precisions, axis=0)
#         overall_recall_std = np.std(all_recalls, axis=0)
#         overall_f1_std = np.std(all_f1s, axis=0)
#         overall_specificity_std = np.std(all_specificities, axis=0)
#
#         overall_avg_accuracy_str = "{:.2f}% ± {:.2f}%".format(overall_avg_accuracy * 100, overall_accuracy_std * 100)
#         overall_row = ["All Folds", overall_avg_accuracy_str]
#
#         for i in range(self.num_classes):
#             accuracy_str = "{:.2f}% ± {:.2f}%".format(overall_avg_class_accuracies[i] * 100,
#                                                       overall_class_accuracy_std[i] * 100)
#             precision_str = "{:.2f}% ± {:.2f}%".format(overall_avg_precisions[i] * 100, overall_precision_std[i] * 100)
#             recall_str = "{:.2f}% ± {:.2f}%".format(overall_avg_recalls[i] * 100, overall_recall_std[i] * 100)
#             f1_str = "{:.2f}% ± {:.2f}%".format(overall_avg_f1s[i] * 100, overall_f1_std[i] * 100)
#             specificity_str = "{:.2f}% ± {:.2f}%".format(overall_avg_specificities[i] * 100,
#                                                          overall_specificity_std[i] * 100)
#             overall_row.extend([accuracy_str, precision_str, recall_str, f1_str, specificity_str])
#
#         overall_avg_accuracy_all_str = "{:.2f}% ± {:.2f}%".format(overall_avg_accuracy_all * 100,
#                                                                   np.std(overall_avg_class_accuracies) * 100)
#         overall_avg_precision_str = "{:.2f}% ± {:.2f}%".format(overall_avg_precision * 100,
#                                                                np.std(overall_avg_precisions) * 100)
#         overall_avg_recall_str = "{:.2f}% ± {:.2f}%".format(overall_avg_recall * 100, np.std(overall_avg_recalls) * 100)
#         overall_avg_f1_str = "{:.2f}% ± {:.2f}%".format(overall_avg_f1 * 100, np.std(overall_avg_f1s) * 100)
#         overall_avg_specificity_str = "{:.2f}% ± {:.2f}%".format(overall_avg_specificity * 100,
#                                                                  np.std(overall_avg_specificities) * 100)
#
#         overall_row.extend(
#             [overall_avg_accuracy_all_str, overall_avg_precision_str, overall_avg_recall_str, overall_avg_f1_str,
#              overall_avg_specificity_str])
#         table.add_row(overall_row)
#
#         print(table)
#
#
# def main():
#     device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")
#
#     # 加载类别信息
#     json_path = './class_indices.json'
#     with open(json_path, 'r') as f:
#         class_indict = json.load(f)
#     labels = list(class_indict.values())
#     num_classes = len(labels)
#
#     # 验证集预处理（与训练时的验证集一致）
#     val_transform = transforms.Compose([transforms.Resize(256),
#                                         transforms.CenterCrop(224),
#                                         transforms.ToTensor(),
#                                         transforms.Normalize([0.485, 0.456, 0.406],
#                                                              [0.229, 0.224, 0.225])])
#
#     metrics_calculator = MetricsCalculator(num_classes, labels)
#
#     for fold in range(1, 6):
#         # 加载验证集数据
#         val_set_path = os.path.join("data_splits", f"fold_{fold}_val_set.txt")
#         with open(val_set_path, 'r') as f:
#             lines = [line.strip().split(',') for line in f]
#         val_images = [line[0] for line in lines]
#         val_labels = [int(line[1]) for line in lines]
#
#         # 创建数据加载器
#         val_dataset = MyDataSet(
#             images_path=val_images,
#             images_class=val_labels,
#             transform=val_transform
#         )
#         val_loader = torch.utils.data.DataLoader(
#             val_dataset,
#             batch_size=32,
#             shuffle=False,
#             num_workers=0,
#             pin_memory=True
#         )
#
#         # 加载模型
#         model = create_model(
#             num_classes=num_classes,
#         ).to(device)
#         weight_path = os.path.join("weights", f"best_fold{fold}.pth")
#         model.load_state_dict(torch.load(weight_path, map_location=device))
#         model.eval()
#
#         # 计算单折指标并保存
#         fold_metrics = metrics_calculator.calculate_metrics(fold, val_loader, model, device)
#         metrics_calculator.all_fold_metrics.append(fold_metrics)
#
#     # 打印每一折的指标、每一折的类别平均指标以及所有折的类别平均指标
#     metrics_calculator.print_results()
#
#
# if __name__ == '__main__':
#     main()


import os
import json
import torch
import numpy as np
from torchvision import transforms
from tqdm import tqdm
from prettytable import PrettyTable
from my_dataset import MyDataSet
# Ensure this import matches your actual file structure
from cnn_vit import cnn_vit_tiny as create_model
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
import random
import time  # Added for benchmarking


# Fixed random seed
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


set_seed()


# ==========================================
# New Benchmark Function
# ==========================================
def rigorous_benchmark(model, dataloader, device, repetitions=1000):
    """
    Nature/TPAMI-level Rigorous Speed Test:
    1. Uses real images from Dataloader (ensures consistent preprocessing)
    2. Strict CUDA synchronization
    3. Warm-up mechanism
    4. Batch Size = 1 (Simulating clinical single-slice diagnosis)
    """
    print("\n" + "=" * 40)
    print("Executing Rigorous Inference Benchmark (Standardized Protocol)")
    print("=" * 40)

    model.eval()

    # 1. Fetch a real batch from validation set
    #    We extract just one image to test single-slice latency
    iter_loader = iter(dataloader)
    images, _ = next(iter_loader)

    # Force batch_size=1 if the loader provided more
    single_image = images[0].unsqueeze(0).to(device)  # Shape: [1, 3, 224, 224]

    print(f"Input Specification: Real Validation Image")
    print(f"Tensor Shape: {single_image.shape}")

    # 2. Warm-up
    #    GPU needs warm-up to reach full clock speed
    print("Step 1: GPU Warming up (50 iterations)...")
    with torch.no_grad():
        for _ in range(50):
            _ = model(single_image)

    # 3. Official Benchmarking (1000 runs)
    print(f"Step 2: Benchmarking over {repetitions} runs...")

    timings = []

    # Force initial synchronization
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    with torch.no_grad():
        for _ in tqdm(range(repetitions), desc="Benchmarking"):
            start = time.time()
            _ = model(single_image)
            # Synchronize after every run for accurate timing
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            end = time.time()
            timings.append((end - start) * 1000)  # Convert to ms

    # 4. Statistics
    timings = np.array(timings)
    avg_time = np.mean(timings)
    std_time = np.std(timings)
    fps = 1000 / avg_time

    # Calculate Parameters
    params = sum(p.numel() for p in model.parameters()) / 1e6

    print("-" * 40)
    print(f"Model Parameters    : {params:.2f} M")
    print(f"Inference Latency   : {avg_time:.2f} ± {std_time:.2f} ms / slice")
    print(f"Throughput          : {fps:.2f} FPS")
    print("=" * 40 + "\n")

    return avg_time, params


class MetricsCalculator:
    def __init__(self, num_classes, labels):
        self.num_classes = num_classes
        self.labels = labels
        self.all_fold_metrics = []  # Stores metrics for each fold

    def calculate_metrics(self, fold, val_loader, model, device):
        """Calculates metrics for a single fold"""
        y_true = []
        y_pred = []

        with torch.no_grad():
            for batch in tqdm(val_loader, desc=f"Fold {fold} Predicting"):
                images, true_labels = batch
                images = images.to(device)
                true_labels = true_labels.to(device)

                outputs = model(images)
                preds = torch.argmax(outputs, dim=1).cpu().numpy()
                y_true.extend(true_labels.cpu().numpy())
                y_pred.extend(preds)

        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        # Calculate Accuracy
        accuracy = np.sum(y_true == y_pred) / len(y_true)

        # Calculate Precision, Recall, F1 for each class
        precision = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1 = f1_score(y_true, y_pred, average=None, zero_division=0)

        # Calculate Specificity for each class
        specificity = []
        cm = confusion_matrix(y_true, y_pred, labels=range(self.num_classes))
        for i in range(self.num_classes):
            tn = np.sum(np.delete(np.delete(cm, i, axis=0), i, axis=1))
            fp = np.sum(np.delete(cm[:, i], i))
            if tn + fp == 0:
                specificity.append(0)
            else:
                specificity.append(tn / (tn + fp))
        specificity = np.array(specificity)

        # Calculate Accuracy for each class
        class_accuracies = []
        for i in range(self.num_classes):
            class_indices = np.where(y_true == i)[0]
            if len(class_indices) == 0:
                class_accuracies.append(0)
                continue
            class_correct = np.sum(y_pred[class_indices] == i)
            class_accuracy = class_correct / len(class_indices)
            class_accuracies.append(class_accuracy)
        class_accuracies = np.array(class_accuracies)

        return {
            "fold": fold,
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "specificity": specificity,
            "class_accuracies": class_accuracies
        }

    def print_results(self):
        """Prints metrics for each fold and average metrics"""
        table = PrettyTable()
        table.title = "Metrics per Fold"
        headers = ["Fold"] + ["Accuracy"]
        for label in self.labels:
            headers.extend([f"{label} Acc", f"{label} Prec", f"{label} Rec", f"{label} F1", f"{label} Spec"])
        headers.extend(["Avg Acc", "Avg Prec", "Avg Rec", "Avg F1", "Avg Spec"])
        table.field_names = headers

        all_accuracies = []
        all_class_accuracies = []
        all_precisions = []
        all_recalls = []
        all_f1s = []
        all_specificities = []

        for fold_metrics in self.all_fold_metrics:
            row = [fold_metrics["fold"]]
            accuracy_percentage = "{:.2f}%".format(fold_metrics["accuracy"] * 100)
            row.append(accuracy_percentage)

            # Temporary storage for fold averages
            class_accuracies = []
            precisions = []
            recalls = []
            f1s = []
            specificities = []

            for i in range(self.num_classes):
                accuracy_percentage = "{:.2f}%".format(fold_metrics["class_accuracies"][i] * 100)
                precision_percentage = "{:.2f}%".format(fold_metrics["precision"][i] * 100)
                recall_percentage = "{:.2f}%".format(fold_metrics["recall"][i] * 100)
                f1_percentage = "{:.2f}%".format(fold_metrics["f1"][i] * 100)
                specificity_percentage = "{:.2f}%".format(fold_metrics["specificity"][i] * 100)

                class_accuracies.append(fold_metrics["class_accuracies"][i])
                precisions.append(fold_metrics["precision"][i])
                recalls.append(fold_metrics["recall"][i])
                f1s.append(fold_metrics["f1"][i])
                specificities.append(fold_metrics["specificity"][i])

                row.extend([accuracy_percentage, precision_percentage, recall_percentage, f1_percentage,
                            specificity_percentage])

            avg_accuracy = np.mean(class_accuracies)
            avg_precision = np.mean(precisions)
            avg_recall = np.mean(recalls)
            avg_f1 = np.mean(f1s)
            avg_specificity = np.mean(specificities)

            avg_accuracy_percentage = "{:.2f}%".format(avg_accuracy * 100)
            avg_precision_percentage = "{:.2f}%".format(avg_precision * 100)
            avg_recall_percentage = "{:.2f}%".format(avg_recall * 100)
            avg_f1_percentage = "{:.2f}%".format(avg_f1 * 100)
            avg_specificity_percentage = "{:.2f}%".format(avg_specificity * 100)

            row.extend([avg_accuracy_percentage, avg_precision_percentage, avg_recall_percentage, avg_f1_percentage,
                        avg_specificity_percentage])
            table.add_row(row)

            all_accuracies.append(fold_metrics["accuracy"])
            all_class_accuracies.append(class_accuracies)
            all_precisions.append(precisions)
            all_recalls.append(recalls)
            all_f1s.append(f1s)
            all_specificities.append(specificities)

        # Convert lists to numpy arrays for calculation
        all_accuracies = np.array(all_accuracies)
        all_class_accuracies = np.array(all_class_accuracies)
        all_precisions = np.array(all_precisions)
        all_recalls = np.array(all_recalls)
        all_f1s = np.array(all_f1s)
        all_specificities = np.array(all_specificities)

        overall_avg_accuracy = np.mean(all_accuracies)
        overall_avg_class_accuracies = np.mean(all_class_accuracies, axis=0)
        overall_avg_precisions = np.mean(all_precisions, axis=0)
        overall_avg_recalls = np.mean(all_recalls, axis=0)
        overall_avg_f1s = np.mean(all_f1s, axis=0)
        overall_avg_specificities = np.mean(all_specificities, axis=0)

        # Total Averages across all classes
        overall_avg_accuracy_all = np.mean(overall_avg_class_accuracies)
        overall_avg_precision = np.mean(overall_avg_precisions)
        overall_avg_recall = np.mean(overall_avg_recalls)
        overall_avg_f1 = np.mean(overall_avg_f1s)
        overall_avg_specificity = np.mean(overall_avg_specificities)

        # Standard Deviations
        overall_accuracy_std = np.std(all_accuracies)
        overall_class_accuracy_std = np.std(all_class_accuracies, axis=0)
        overall_precision_std = np.std(all_precisions, axis=0)
        overall_recall_std = np.std(all_recalls, axis=0)
        overall_f1_std = np.std(all_f1s, axis=0)
        overall_specificity_std = np.std(all_specificities, axis=0)

        overall_avg_accuracy_str = "{:.2f}% ± {:.2f}%".format(overall_avg_accuracy * 100, overall_accuracy_std * 100)
        overall_row = ["All Folds", overall_avg_accuracy_str]

        for i in range(self.num_classes):
            accuracy_str = "{:.2f}% ± {:.2f}%".format(overall_avg_class_accuracies[i] * 100,
                                                      overall_class_accuracy_std[i] * 100)
            precision_str = "{:.2f}% ± {:.2f}%".format(overall_avg_precisions[i] * 100, overall_precision_std[i] * 100)
            recall_str = "{:.2f}% ± {:.2f}%".format(overall_avg_recalls[i] * 100, overall_recall_std[i] * 100)
            f1_str = "{:.2f}% ± {:.2f}%".format(overall_avg_f1s[i] * 100, overall_f1_std[i] * 100)
            specificity_str = "{:.2f}% ± {:.2f}%".format(overall_avg_specificities[i] * 100,
                                                         overall_specificity_std[i] * 100)
            overall_row.extend([accuracy_str, precision_str, recall_str, f1_str, specificity_str])

        overall_avg_accuracy_all_str = "{:.2f}% ± {:.2f}%".format(overall_avg_accuracy_all * 100,
                                                                  np.std(overall_avg_class_accuracies) * 100)
        overall_avg_precision_str = "{:.2f}% ± {:.2f}%".format(overall_avg_precision * 100,
                                                               np.std(overall_avg_precisions) * 100)
        overall_avg_recall_str = "{:.2f}% ± {:.2f}%".format(overall_avg_recall * 100, np.std(overall_avg_recalls) * 100)
        overall_avg_f1_str = "{:.2f}% ± {:.2f}%".format(overall_avg_f1 * 100, np.std(overall_avg_f1s) * 100)
        overall_avg_specificity_str = "{:.2f}% ± {:.2f}%".format(overall_avg_specificity * 100,
                                                                 np.std(overall_avg_specificities) * 100)

        overall_row.extend(
            [overall_avg_accuracy_all_str, overall_avg_precision_str, overall_avg_recall_str, overall_avg_f1_str,
             overall_avg_specificity_str])
        table.add_row(overall_row)

        print(table)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load class info
    json_path = './class_indices.json'
    with open(json_path, 'r') as f:
        class_indict = json.load(f)
    labels = list(class_indict.values())
    num_classes = len(labels)

    # Validation Transform (Must match training transform)
    val_transform = transforms.Compose([transforms.Resize(256),
                                        transforms.CenterCrop(224),
                                        transforms.ToTensor(),
                                        transforms.Normalize([0.485, 0.456, 0.406],
                                                             [0.229, 0.224, 0.225])])

    metrics_calculator = MetricsCalculator(num_classes, labels)

    # Store val_loader from the last fold for speed testing
    last_val_loader = None

    for fold in range(1, 6):
        # Load validation data paths
        val_set_path = os.path.join("data_splits", f"fold_{fold}_val_set.txt")
        with open(val_set_path, 'r') as f:
            lines = [line.strip().split(',') for line in f]
        val_images = [line[0] for line in lines]
        val_labels = [int(line[1]) for line in lines]

        # Create Dataset
        val_dataset = MyDataSet(
            images_path=val_images,
            images_class=val_labels,
            transform=val_transform
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=32,
            shuffle=False,
            num_workers=0,
            pin_memory=True
        )

        # Keep reference to the last loader for benchmarking
        last_val_loader = val_loader

        # Load Model
        model = create_model(
            num_classes=num_classes,
        ).to(device)
        weight_path = os.path.join("weights", f"best_fold{fold}.pth")
        model.load_state_dict(torch.load(weight_path, map_location=device))
        model.eval()

        # Calculate metrics for this fold
        fold_metrics = metrics_calculator.calculate_metrics(fold, val_loader, model, device)
        metrics_calculator.all_fold_metrics.append(fold_metrics)

    # Print all performance metrics
    metrics_calculator.print_results()

    # ==========================================
    # Execute Speed Benchmark
    # ==========================================
    # Use the model and data from the last fold
    # Create a batch_size=1 loader for accurate single-slice latency testing
    speed_test_dataset = last_val_loader.dataset
    speed_test_loader = torch.utils.data.DataLoader(
        speed_test_dataset,
        batch_size=1,  # Crucial for "Clinical Applicability" (one patient at a time)
        shuffle=False,
        num_workers=0,
        pin_memory=True
    )

    print("\nStarting Clinical Applicability Analysis...")
    rigorous_benchmark(model, speed_test_loader, device)


if __name__ == '__main__':
    main()