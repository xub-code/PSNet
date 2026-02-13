import os
import sys
import json
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import random

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def read_split_data(root: str, val_rate: float = 0.3):
    random.seed(0)
    assert os.path.exists(root), f"dataset root: {root} does not exist."

    flower_class = [cla for cla in os.listdir(root) if os.path.isdir(os.path.join(root, cla))]
    flower_class.sort()
    class_indices = dict((k, v) for v, k in enumerate(flower_class))
    with open('class_indices.json', 'w') as json_file:
        json.dump(dict((val, key) for key, val in class_indices.items()), json_file, indent=4)

    train_images_path, train_images_label = [], []
    val_images_path, val_images_label = [], []
    every_class_num = []
    supported = [".jpg", ".JPG", ".png", ".PNG"]

    for cla in flower_class:
        cla_path = os.path.join(root, cla)
        images = [os.path.join(cla_path, i) for i in os.listdir(cla_path) if os.path.splitext(i)[-1] in supported]
        images.sort()
        class_idx = class_indices[cla]
        every_class_num.append(len(images))
        val_path = random.sample(images, k=int(len(images) * val_rate))

        for img_path in images:
            if img_path in val_path:
                val_images_path.append(img_path)
                val_images_label.append(class_idx)
            else:
                train_images_path.append(img_path)
                train_images_label.append(class_idx)

    print(f"Total images: {sum(every_class_num)}")
    print(f"Training images: {len(train_images_path)}")
    print(f"Validation images: {len(val_images_path)}")
    assert len(train_images_path) > 0 and len(val_images_path) > 0, "Dataset is empty."

    return train_images_path, train_images_label, val_images_path, val_images_label


def train_one_epoch(model, optimizer, data_loader, device, epoch, num_classes):
    model.train()
    loss_function = torch.nn.CrossEntropyLoss()
    accu_loss = torch.zeros(1, device=device)
    accu_num = torch.zeros(1, device=device)
    true_positives = torch.zeros(num_classes, device=device)
    false_positives = torch.zeros(num_classes, device=device)
    false_negatives = torch.zeros(num_classes, device=device)

    optimizer.zero_grad()
    dataset_size = len(data_loader.dataset)  # 在包装前获取数据集大小
    data_loader = tqdm(data_loader, file=sys.stdout)

    for step, data in enumerate(data_loader):
        images, labels = data
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]

        accu_num += torch.eq(pred_classes, labels.to(device)).sum()
        loss = loss_function(pred, labels.to(device))
        loss.backward()

        # 计算混淆矩阵
        for true_label, pred_label in zip(labels.to(device), pred_classes):
            true_label = true_label.item()
            pred_label = pred_label.item()
            if true_label == pred_label:
                true_positives[true_label] += 1
            else:
                false_positives[pred_label] += 1
                false_negatives[true_label] += 1

        accu_loss += loss.detach()
        data_loader.desc = f"[Train Epoch {epoch+1}] Loss: {accu_loss.item()/(step+1):.3f}, Acc: {accu_num.item()/dataset_size:.3f}"

        if not torch.isfinite(loss):
            print('WARNING: non-finite loss, ending training')
            sys.exit(1)

        optimizer.step()
        optimizer.zero_grad()

    # 计算评估指标
    precision = true_positives / (true_positives + false_positives + 1e-6)
    recall = true_positives / (true_positives + false_negatives + 1e-6)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-6)
    avg_precision = precision.mean().item()
    avg_recall = recall.mean().item()
    avg_f1 = f1_score.mean().item()

    return accu_loss.item() / (step + 1), \
           accu_num.item() / dataset_size, \
           avg_precision, avg_recall, avg_f1


@torch.no_grad()
def evaluate(model, data_loader, device, epoch, num_classes):
    model.eval()
    loss_function = torch.nn.CrossEntropyLoss()
    accu_num = torch.zeros(1, device=device)
    accu_loss = torch.zeros(1, device=device)
    true_positives = torch.zeros(num_classes, device=device)
    false_positives = torch.zeros(num_classes, device=device)
    false_negatives = torch.zeros(num_classes, device=device)

    dataset_size = len(data_loader.dataset)  # 在包装前获取数据集大小
    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]

        accu_num += torch.eq(pred_classes, labels.to(device)).sum()
        loss = loss_function(pred, labels.to(device))
        accu_loss += loss

        # 计算混淆矩阵
        for true_label, pred_label in zip(labels.to(device), pred_classes):
            true_label = true_label.item()
            pred_label = pred_label.item()
            if true_label == pred_label:
                true_positives[true_label] += 1
            else:
                false_positives[pred_label] += 1
                false_negatives[true_label] += 1

        data_loader.desc = f"[Val Epoch {epoch+1}] Loss: {accu_loss.item()/(step+1):.3f}, Acc: {accu_num.item()/dataset_size:.3f}"

    # 计算评估指标
    precision = true_positives / (true_positives + false_positives + 1e-6)
    recall = true_positives / (true_positives + false_negatives + 1e-6)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-6)
    avg_precision = precision.mean().item()
    avg_recall = recall.mean().item()
    avg_f1 = f1_score.mean().item()

    return accu_loss.item() / (step + 1), \
           accu_num.item() / dataset_size, \
           avg_precision, avg_recall, avg_f1

