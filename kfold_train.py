import os
import math
import argparse
import torch
import torch.optim as optim
import torch.optim.lr_scheduler as lr_scheduler
from torch.utils.tensorboard import SummaryWriter
from torchvision import transforms
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


from my_dataset import MyDataSet
from cnn_vit import cnn_vit_tiny as create_model
from kfold_utils import read_all_data, train_one_epoch, evaluate
import random
import numpy as np
from sklearn.model_selection import StratifiedKFold


def set_seed(seed=42):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()  # 固定随机种子确保可复现性


def cross_validate(args, all_images_path, all_images_label, class_indices, device):
    skf = StratifiedKFold(n_splits=args.k, shuffle=True, random_state=42)
    class_names = list(class_indices.keys())
    num_classes = len(class_names)
    best_val_acc = 0.0
    if not os.path.exists("weights"):
        os.makedirs("weights")
    if not os.path.exists("plots"):
        os.makedirs("plots")
    if not os.path.exists("data_splits"):
        os.makedirs("data_splits")

    for fold, (train_idx, val_idx) in enumerate(skf.split(all_images_path, all_images_label)):
        print(f"\nFold {fold + 1}/{args.k} - Training...")

        # 划分当前折的训练/验证集
        train_images_fold = [all_images_path[i] for i in train_idx]
        train_labels_fold = [all_images_label[i] for i in train_idx]
        val_images_fold = [all_images_path[i] for i in val_idx]
        val_labels_fold = [all_images_label[i] for i in val_idx]

        # 保存当前折的训练集信息
        train_set_path = os.path.join("data_splits", f"fold_{fold + 1}_train_set.txt")
        with open(train_set_path, 'w') as f:
            for img_path, label in zip(train_images_fold, train_labels_fold):
                f.write(f"{img_path},{label}\n")

        # 保存当前折的验证集信息
        val_set_path = os.path.join("data_splits", f"fold_{fold + 1}_val_set.txt")
        with open(val_set_path, 'w') as f:
            for img_path, label in zip(val_images_fold, val_labels_fold):
                f.write(f"{img_path},{label}\n")


        # 数据增强与预处理
        data_transform = {
            "train": transforms.Compose([transforms.RandomResizedCrop(224),
                                         transforms.RandomHorizontalFlip(),
                                         transforms.ToTensor(),
                                         transforms.Normalize([0.485, 0.456, 0.406],
                                                              [0.229, 0.224, 0.225])]),
            "val": transforms.Compose([transforms.Resize(256),
                                       transforms.CenterCrop(224),
                                       transforms.ToTensor(),
                                       transforms.Normalize([0.485, 0.456, 0.406],
                                                            [0.229, 0.224, 0.225])])}

        # 创建数据集和数据加载器
        train_dataset = MyDataSet(
            images_path=train_images_fold,
            images_class=train_labels_fold,
            transform=data_transform["train"]
        )
        val_dataset = MyDataSet(
            images_path=val_images_fold,
            images_class=val_labels_fold,
            transform=data_transform["val"]
        )

        nw = min([os.cpu_count(), args.batch_size if args.batch_size > 1 else 0, 8])  # number of workers
        print("num_works:",nw)
        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=nw,
            pin_memory=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=nw,
            pin_memory=True
        )

        # 初始化模型
        model = create_model(
            num_classes=num_classes,
        ).to(device)

        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        warm_up_epochs = 5
        lrf = 0.01

        def lr_lambda(epoch):
            if epoch < warm_up_epochs:
                return (epoch + 1) / warm_up_epochs
            else:
                return ((1 + math.cos((epoch - warm_up_epochs) * math.pi / (args.epochs - warm_up_epochs))) / 2) * (
                        1 - lrf) + lrf

        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

        # 训练过程记录
        fold_results = f"fold_{fold + 1}_results.txt"
        train_losses, val_losses = [], []
        train_accs, val_accs = [], []
        best_fold_acc = 0.0
        best_epoch = 0

        for epoch in range(args.epochs):
            # 训练与验证
            train_loss, train_acc, train_prec, train_rec, train_f1 = train_one_epoch(
                model, optimizer, train_loader, device, epoch, num_classes
            )
            val_loss, val_acc, val_prec, val_rec, val_f1 = evaluate(
                model, val_loader, device, epoch, num_classes
            )

            scheduler.step()
            train_losses.append(train_loss)
            val_losses.append(val_loss)
            train_accs.append(train_acc)
            val_accs.append(val_acc)

            # 保存最佳模型（仅保存最高验证准确率的模型）
            if val_acc > best_fold_acc:
                best_fold_acc = val_acc
                best_epoch = epoch + 1
                torch.save(model.state_dict(), f"weights/best_fold{fold + 1}.pth")
                print(f"Fold {fold + 1} Epoch {epoch + 1}: Best Val Acc {val_acc:.4f} (Best Model Saved)")

            # 记录日志（包含所有指标）
            with open(fold_results, "a") as f:
                f.write(f"Epoch {epoch + 1}\n")
                f.write(f"Train: Loss={train_loss:.4f}, Acc={train_acc:.4f}, Prec={train_prec:.4f}, Rec={train_rec:.4f}, F1={train_f1:.4f}\n")
                f.write(f"Val:   Loss={val_loss:.4f}, Acc={val_acc:.4f}, Prec={val_prec:.4f}, Rec={val_rec:.4f}, F1={val_f1:.4f}\n\n")

        # ----------------------- 新增：保存最后一个 epoch 的权重 -----------------------
        last_epoch_weight_path = f"weights/last_fold{fold + 1}.pth"
        torch.save(model.state_dict(), last_epoch_weight_path)
        print(f"Fold {fold + 1}: Last Epoch ({args.epochs}) Weight Saved to {last_epoch_weight_path}")
        # -----------------------------------------------------------------------------

        # 记录最后一个 epoch 和最佳 epoch 的指标（包含新增的最后权重保存提示）
        with open(fold_results, "a") as f:
            f.write(f"{'=' * 50}\n")
            f.write(f"Fold {fold + 1} Training Summary:\n")
            f.write(f"Best Epoch: {best_epoch}, Best Val Acc: {best_fold_acc:.4f}\n")
            f.write(f"Last Epoch: {args.epochs}, Last Val Acc: {val_accs[-1]:.4f}\n")
            f.write(f"Best Model Saved: weights/best_fold{fold + 1}.pth\n")
            f.write(f"Last Epoch Model Saved: weights/last_fold{fold + 1}.pth\n")
            f.write(f"{'=' * 50}\n\n")

        # 保存训练曲线
        matplotlib.rcParams['font.family'] = 'Times New Roman'
        matplotlib.rcParams['font.size'] = 8
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(train_losses, label='Train Loss', linewidth=0.75)
        plt.plot(val_losses, label='Val Loss', linewidth=0.75)
        plt.title(f'Fold {fold + 1} Loss Curve')
        plt.subplot(1, 2, 2)
        plt.plot(train_accs, label='Train Acc', linewidth=0.75)
        plt.plot(val_accs, label='Val Acc', linewidth=0.75)
        plt.title(f'Fold {fold + 1} Accuracy Curve')
        plt.savefig(f"plots/fold_{fold + 1}_curve.png", dpi=300, bbox_inches='tight')
        plt.close()

        if best_fold_acc > best_val_acc:
            best_val_acc = best_fold_acc

    print(f"\nOverall Best Val Acc Across Folds: {best_val_acc:.4f}")
    return best_val_acc


def main(args):
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    all_images_path, all_images_label, class_indices = read_all_data(args.data_path)
    tb_writer = SummaryWriter()

    # 执行 k 折交叉验证
    cross_validate(args, all_images_path, all_images_label, class_indices, device)

    tb_writer.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--num_classes', type=int, default=4)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--k', type=int, default=5, help='Number of folds (default: 5)')  # 修改默认值为5折
    parser.add_argument('--data-path', type=str, default='../Data/multi-classification')
    parser.add_argument('--device', default='cuda:0', help='Device ID')

    opt = parser.parse_args()
    main(opt)
