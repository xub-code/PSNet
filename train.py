import os
import math
import argparse
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
from my_dataset import MyDataSet
from cnn_vit import cnn_vit_tiny as create_model
from utils import read_split_data, train_one_epoch, evaluate
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import datetime
import time
import numpy as np
import random


def set_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# 设置随机种子
set_seed(42)


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"using {device} device.")

    if os.path.exists("weights") is False:
        os.makedirs("weights")

    tb_writer = SummaryWriter()

    # 读取数据并获取类别名称
    train_images_path, train_images_label, val_images_path, val_images_label = read_split_data(args.data_path)
    class_names = list(sorted(set(train_images_label)))  # 提取唯一类别名称
    num_classes = len(class_names)
    print(f"Detected {num_classes} classes: {class_names}")

    data_transform = {
        "train": transforms.Compose([
            transforms.RandomResizedCrop(224),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ]),
        "val": transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])
    }

    train_dataset = MyDataSet(
        images_path=train_images_path,
        images_class=train_images_label,
        transform=data_transform["train"]
    )

    val_dataset = MyDataSet(
        images_path=val_images_path,
        images_class=val_images_label,
        transform=data_transform["val"]
    )

    batch_size = args.batch_size
    nw = 0  # Windows 适配
    print(f"Using {nw} dataloader workers.")

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=True,
        num_workers=nw,
        collate_fn=train_dataset.collate_fn
    )

    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        pin_memory=True,
        num_workers=nw,
        collate_fn=val_dataset.collate_fn
    )

    # 创建模型时传递类别名称（关键修改）
    model = create_model(
        num_classes=num_classes,
    ).to(device)

    # 加载预训练权重（如有）
    if args.weights != "":
        assert os.path.exists(args.weights), f"Weights file '{args.weights}' not found."
        weights_dict = torch.load(args.weights, map_location=device)
        # 删除不匹配的分类头参数
        del_keys = [k for k in weights_dict if "head" in k]
        for k in del_keys:
            del weights_dict[k]
        model.load_state_dict(weights_dict, strict=False)
        print("Loaded pretrained weights.")

    # 冻结非头层参数（可选）
    if args.freeze_layers:
        for name, param in model.named_parameters():
            if "head" not in name and "text_encoder" not in name:
                param.requires_grad_(False)
            else:
                print(f"Training {name}")

    pg = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.AdamW(pg, lr=args.lr, weight_decay=5e-5)
    lf = lambda x: ((1 + math.cos(x * math.pi / args.epochs)) / 2) * (1 - args.lrf) + args.lrf
    scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lf)

    results_file = f"results_{datetime.datetime.now().strftime('%Y%m%d-%H%M%S')}.txt"
    train_loss_list, val_loss_list = [], []
    train_acc_list, val_acc_list = [], []
    best_val_acc = 0.0

    start_time = time.time()

    for epoch in range(args.epochs):
        # 训练和验证时传递类别数（关键修改）
        train_loss, train_acc, train_precision, train_recall, train_f1 = train_one_epoch(
            model=model,
            optimizer=optimizer,
            data_loader=train_loader,
            device=device,
            epoch=epoch,
            num_classes=num_classes  # 传递类别数用于混淆矩阵计算
        )

        val_loss, val_acc, val_precision, val_recall, val_f1 = evaluate(
            model=model,
            data_loader=val_loader,
            device=device,
            epoch=epoch,
            num_classes=num_classes
        )

        scheduler.step()

        # 记录日志
        with open(results_file, "a") as f:
            f.write(f"Epoch {epoch + 1}/{args.epochs}\n")
            f.write(f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f}\n")
            f.write(f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}\n\n")

        train_loss_list.append(train_loss)
        val_loss_list.append(val_loss)
        train_acc_list.append(train_acc)
        val_acc_list.append(val_acc)

        # TensorBoard 记录
        tb_writer.add_scalar("Train/Loss", train_loss, epoch)
        tb_writer.add_scalar("Train/Accuracy", train_acc, epoch)
        tb_writer.add_scalar("Val/Loss", val_loss, epoch)
        tb_writer.add_scalar("Val/Accuracy", val_acc, epoch)

        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), "weights/best.pth")
            print(f"Best model saved at epoch {epoch + 1}, Val Acc: {val_acc:.4f}")

    total_time = time.time() - start_time
    print(f"Training complete in {total_time:.2f}s, Best Val Acc: {best_val_acc:.4f}")

    # 绘制训练曲线
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(train_loss_list, label='Train Loss')
    plt.plot(val_loss_list, label='Val Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(train_acc_list, label='Train Acc')
    plt.plot(val_acc_list, label='Val Acc')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig('training_curves.png', dpi=300)
    plt.close()

    tb_writer.close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--lrf', type=float, default=0.01)
    parser.add_argument('--data-path', type=str, default=r"../Data/Axial")
    parser.add_argument('--weights', type=str, default='', help='Initial weights path')
    parser.add_argument('--freeze-layers', action='store_true', help='Freeze non-head layers')
    parser.add_argument('--device', default='cuda:0', help='Device id (i.e. 0 or 0,1 or cpu)')

    opt = parser.parse_args()
    main(opt)
