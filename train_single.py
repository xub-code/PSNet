import os
import sys
import json
import datetime
import math
import random

import torch
import torch.nn as nn
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
import numpy as np
from tqdm import tqdm
from torchvision import transforms, datasets
from torch.utils.tensorboard import SummaryWriter
import matplotlib.pyplot as plt
import matplotlib

from cnn_vit import cnn_vit_tiny as create_model

def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# 设置随机种子
set_seed(42)


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using {} device.".format(device))

    # 创建保存模型权重及日志的文件夹
    if not os.path.exists("weights"):
        os.makedirs("weights")
    log_folder = './logs'
    if not os.path.exists(log_folder):
        os.makedirs(log_folder)

    tb_writer = SummaryWriter()

    # 数据增强与预处理
    data_transform = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
    }

    data_root = os.path.abspath(os.path.join(os.getcwd(), "../"))
    image_path = os.path.join(data_root, "Data")
    assert os.path.exists(image_path), "{} 路径不存在.".format(image_path)

    batch_size = 32
    nw = min([os.cpu_count(), batch_size if batch_size > 1 else 0, 8])  # number of workers
    print("Using {} dataloader workers every process".format(nw))

    train_dataset = datasets.ImageFolder(root=os.path.join(image_path, "train"),
                                         transform=data_transform["train"])
    train_num = len(train_dataset)
    train_loader = torch.utils.data.DataLoader(train_dataset,
                                               batch_size=batch_size,
                                               shuffle=True,
                                               num_workers=nw,
                                               pin_memory=True)
    train_steps = len(train_loader)

    validate_dataset = datasets.ImageFolder(root=os.path.join(image_path, "val"),
                                            transform=data_transform["val"])
    val_num = len(validate_dataset)
    validate_loader = torch.utils.data.DataLoader(validate_dataset,
                                                  batch_size=batch_size,
                                                  shuffle=False,
                                                  num_workers=nw,
                                                  pin_memory=True)
    val_steps = len(validate_loader)

    print("Using {} images for training, {} images for validation.".format(train_num, val_num))

    # 获取类别信息（保持不变）
    class_indices = train_dataset.class_to_idx
    cla_dict = {v: k for k, v in class_indices.items()}
    with open('class_indices.json', 'w') as json_file:
        json_file.write(json.dumps(cla_dict, indent=4))
    print("类别映射关系：", cla_dict)

    class_names = list(train_dataset.class_to_idx.keys())
    num_classes = len(class_names)
    print("数据集类别顺序:", class_names)


    # 创建模型时指定文本编码器
    model = create_model(
        num_classes=num_classes,
    ).to(device)

    loss_function = nn.CrossEntropyLoss()
    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(pg, lr=0.0001, weight_decay=0.01)

    warm_up_epochs = 5
    lrf = 0.01
    epochs = 300

    # 学习率调度器（保持不变）
    def lr_lambda(epoch):
        if epoch < warm_up_epochs:
            return (epoch + 1) / warm_up_epochs
        else:
            return ((1 + math.cos((epoch - warm_up_epochs) * math.pi / (epochs - warm_up_epochs))) / 2) * (
                        1 - lrf) + lrf

    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    results_file = os.path.join(log_folder, "results{}.txt".format(datetime.datetime.now().strftime("%Y%m%d-%H%M%S")))

    best_acc = 0.0
    train_loss_list, val_loss_list = [], []
    train_acc_list, val_acc_list = [], []

    for epoch in range(epochs):
        # 训练和验证逻辑（保持不变）
        model.train()
        running_train_loss = 0.0
        running_train_acc = 0.0
        train_bar = tqdm(train_loader, file=sys.stdout)
        for step, (images, labels) in enumerate(train_bar):
            optimizer.zero_grad()
            outputs = model(images.to(device))
            loss = loss_function(outputs, labels.to(device))
            loss.backward()
            optimizer.step()

            preds = torch.max(outputs, dim=1)[1]
            running_train_acc += torch.eq(preds, labels.to(device)).sum().item()
            running_train_loss += loss.item()

            train_bar.desc = "Train Epoch [{}/{}] Loss: {:.3f}".format(epoch + 1, epochs, loss.item())
        train_loss = running_train_loss / train_steps
        train_accuracy = running_train_acc / train_num
        train_loss_list.append(train_loss)
        train_acc_list.append(train_accuracy)

        model.eval()
        running_val_loss = 0.0
        running_val_acc = 0.0
        TP = [0] * num_classes
        FP = [0] * num_classes
        FN = [0] * num_classes
        with torch.no_grad():
            val_bar = tqdm(validate_loader, file=sys.stdout)
            for (images, labels) in val_bar:
                outputs = model(images.to(device))
                loss = loss_function(outputs, labels.to(device))
                running_val_loss += loss.item()
                preds = torch.max(outputs, dim=1)[1]
                running_val_acc += torch.eq(preds, labels.to(device)).sum().item()

                for i in range(len(labels)):
                    true_label = labels[i].item()
                    pred_label = preds[i].item()
                    if true_label == pred_label:
                        TP[true_label] += 1
                    else:
                        FP[pred_label] += 1
                        FN[true_label] += 1

                val_bar.desc = "Val Epoch [{}/{}] Loss: {:.3f}".format(epoch + 1, epochs, loss.item())
        val_loss = running_val_loss / val_steps
        val_accuracy = running_val_acc / val_num
        val_loss_list.append(val_loss)
        val_acc_list.append(val_accuracy)

        # 评价指标计算、日志记录、曲线绘制等（保持不变）
        total_precision, total_recall, total_f1 = 0.0, 0.0, 0.0
        for i in range(num_classes):
            precision = TP[i] / (TP[i] + FP[i]) if (TP[i] + FP[i]) > 0 else 0
            recall = TP[i] / (TP[i] + FN[i]) if (TP[i] + FN[i]) > 0 else 0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
            total_precision += precision
            total_recall += recall
            total_f1 += f1
        avg_precision = total_precision / num_classes
        avg_recall = total_recall / num_classes
        avg_f1 = total_f1 / num_classes

        epoch_result = ("Epoch [{}/{}] - Train Loss: {:.4f}, Val Loss: {:.4f}, "
                        "Train Acc: {:.4f}, Val Acc: {:.4f}, "
                        "Precision: {:.4f}, Recall: {:.4f}, F1: {:.4f}\n").format(
            epoch + 1, epochs, train_loss, val_loss,
            train_accuracy, val_accuracy,
            avg_precision, avg_recall, avg_f1)
        with open(results_file, 'a') as f:
            f.write(epoch_result)

        tb_writer.add_scalar("train_loss", train_loss, epoch)
        tb_writer.add_scalar("train_accuracy", train_accuracy, epoch)
        tb_writer.add_scalar("val_loss", val_loss, epoch)
        tb_writer.add_scalar("val_accuracy", val_accuracy, epoch)
        tb_writer.add_scalar("learning_rate", optimizer.param_groups[0]["lr"], epoch)
        tb_writer.add_scalar("val_precision", avg_precision, epoch)
        tb_writer.add_scalar("val_recall", avg_recall, epoch)
        tb_writer.add_scalar("val_F1", avg_f1, epoch)

        print(epoch_result)

        if val_accuracy > best_acc:
            best_acc = val_accuracy
            best_epoch_result = epoch_result
            torch.save(model.state_dict(), "weights/best.pth")

        scheduler.step()

    torch.save(model.state_dict(), "weights/last.pth")

    # 曲线绘制逻辑（保持不变）
    matplotlib.rcParams['font.family'] = 'Times New Roman'
    matplotlib.rcParams['font.size'] = 8
    fig_width = 6.69
    fig_height = 6.69 * 0.6
    plt.figure(figsize=(fig_width, fig_height))
    plt.plot(train_loss_list, 'b-', label='Train Loss', linewidth=0.75)
    plt.plot(val_loss_list, 'r-', label='Val Loss', linewidth=0.75)
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training and Validation Loss')
    plt.legend()
    plt.savefig('loss_graph.png', dpi=300)
    plt.close()

    plt.figure(figsize=(fig_width, fig_height))
    plt.plot(train_acc_list, 'b-', label='Train Acc', linewidth=0.75)
    plt.plot(val_acc_list, 'r-', label='Val Acc', linewidth=0.75)
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.legend()
    plt.savefig('accuracy_graph.png', dpi=300)
    plt.close()

    with open(os.path.join(log_folder, "best_epoch.txt"), 'w') as f:
        f.write(best_epoch_result)
    print("Finished Training")
    tb_writer.close()


if __name__ == '__main__':
    main()
