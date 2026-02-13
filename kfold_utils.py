import os
import sys
import json
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt
import random

device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')


def read_all_data(root: str):
    """读取所有数据，不进行划分，用于 K 折交叉验证"""
    random.seed(0)
    assert os.path.exists(root), f"dataset root: {root} does not exist."

    flower_class = [cla for cla in os.listdir(root) if os.path.isdir(os.path.join(root, cla))]
    flower_class.sort()
    class_indices = dict((k, v) for v, k in enumerate(flower_class))
    with open('class_indices.json', 'w') as json_file:
        json.dump(dict((val, key) for key, val in class_indices.items()), json_file, indent=4)

    all_images_path = []
    all_images_label = []
    supported = [".jpg", ".JPG", ".png", ".PNG"]

    for cla in flower_class:
        cla_path = os.path.join(root, cla)
        images = [os.path.join(cla_path, i) for i in os.listdir(cla_path) if os.path.splitext(i)[-1] in supported]
        images.sort()
        class_idx = class_indices[cla]
        for img_path in images:
            all_images_path.append(img_path)
            all_images_label.append(class_idx)

    print(f"Total images: {len(all_images_path)}")
    return all_images_path, all_images_label, class_indices


def train_one_epoch(model, optimizer, data_loader, device, epoch, num_classes):
    model.train()
    loss_function = torch.nn.CrossEntropyLoss()
    accu_loss = torch.zeros(1, device=device)
    accu_num = torch.zeros(1, device=device)
    true_positives = torch.zeros(num_classes, device=device)
    false_positives = torch.zeros(num_classes, device=device)
    false_negatives = torch.zeros(num_classes, device=device)

    optimizer.zero_grad()
    dataset_size = len(data_loader.dataset)
    data_loader = tqdm(data_loader, file=sys.stdout)

    for step, data in enumerate(data_loader):
        images, labels = data
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]

        accu_num += torch.eq(pred_classes, labels.to(device)).sum()
        loss = loss_function(pred, labels.to(device))
        loss.backward()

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

    precision = true_positives / (true_positives + false_positives + 1e-6)
    recall = true_positives / (true_positives + false_negatives + 1e-6)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-6)
    return (accu_loss.item() / (step + 1),
            accu_num.item() / dataset_size,
            precision.mean().item(),
            recall.mean().item(),
            f1_score.mean().item())


@torch.no_grad()
def evaluate(model, data_loader, device, epoch, num_classes):
    model.eval()
    loss_function = torch.nn.CrossEntropyLoss()
    accu_num = torch.zeros(1, device=device)
    accu_loss = torch.zeros(1, device=device)
    true_positives = torch.zeros(num_classes, device=device)
    false_positives = torch.zeros(num_classes, device=device)
    false_negatives = torch.zeros(num_classes, device=device)

    dataset_size = len(data_loader.dataset)
    data_loader = tqdm(data_loader, file=sys.stdout)
    for step, data in enumerate(data_loader):
        images, labels = data
        pred = model(images.to(device))
        pred_classes = torch.max(pred, dim=1)[1]

        accu_num += torch.eq(pred_classes, labels.to(device)).sum()
        loss = loss_function(pred, labels.to(device))
        accu_loss += loss

        for true_label, pred_label in zip(labels.to(device), pred_classes):
            true_label = true_label.item()
            pred_label = pred_label.item()
            if true_label == pred_label:
                true_positives[true_label] += 1
            else:
                false_positives[pred_label] += 1
                false_negatives[true_label] += 1

        data_loader.desc = f"[Val Epoch {epoch+1}] Loss: {accu_loss.item()/(step+1):.3f}, Acc: {accu_num.item()/dataset_size:.3f}"

    precision = true_positives / (true_positives + false_positives + 1e-6)
    recall = true_positives / (true_positives + false_negatives + 1e-6)
    f1_score = 2 * (precision * recall) / (precision + recall + 1e-6)
    return (accu_loss.item() / (step + 1),
            accu_num.item() / dataset_size,
            precision.mean().item(),
            recall.mean().item(),
            f1_score.mean().item())
