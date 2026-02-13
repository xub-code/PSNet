import os
import json
import torch
import numpy as np
from tqdm import tqdm
from torchvision import transforms, datasets
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from cnn_vit import cnn_vit_tiny as create_model
import  matplotlib


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print("Using {} device.".format(device))

    # 加载类别索引
    json_path = './class_indices.json'
    with open(json_path, 'r') as f:
        class_indict = json.load(f)
    labels = list(class_indict.values())
    num_classes = len(labels)
    print("数据集类别顺序:", labels)

    # 数据预处理
    test_transform = transforms.Compose([transforms.Resize(256),
                                       transforms.CenterCrop(224),
                                       transforms.ToTensor(),
                                       transforms.Normalize([0.485, 0.456, 0.406],
                                                            [0.229, 0.224, 0.225])])

    # 加载测试数据集
    data_root = os.path.abspath(os.path.join(os.getcwd(), "../"))
    test_image_path = os.path.join(data_root, "Data", "test")
    assert os.path.exists(test_image_path), "{} 路径不存在.".format(test_image_path)
    test_dataset = datasets.ImageFolder(root=test_image_path, transform=test_transform)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32, shuffle=False, num_workers=2,
                                              pin_memory=True)

    # 加载模型
    model = create_model(
        num_classes=num_classes,
    ).to(device)
    weight_path = "./weights/best_fold1.pth"
    assert os.path.exists(weight_path), f"Weight file {weight_path} not found!"
    model.load_state_dict(torch.load(weight_path, map_location=device))
    model.eval()

    # 收集预测概率和真实标签
    all_probs = []
    all_labels = []

    # 逐批预测
    with torch.no_grad():
        for batch in tqdm(test_loader, desc="Testing"):
            images, true_labels = batch
            images = images.to(device)
            true_labels = true_labels.to(device)

            outputs = model(images)
            probs = torch.softmax(outputs, dim=1).cpu().numpy()
            true_labels = true_labels.cpu().numpy()

            all_probs.extend(probs)
            all_labels.extend(true_labels)

    all_probs = np.array(all_probs)
    all_labels = np.array(all_labels)

    # 绘制 ROC 曲线
    matplotlib.rcParams['font.family'] = 'Times New Roman'
    matplotlib.rcParams['font.size'] = 12
    fig_width = 6.69
    fig_height = 6.69*0.6
    plt.figure(figsize=(fig_width, fig_height))
    for i in range(num_classes):
        fpr, tpr, _ = roc_curve(all_labels == i, all_probs[:, i])
        roc_auc = roc_auc_score(all_labels == i, all_probs[:, i])
        plt.plot(fpr, tpr, label=f'{labels[i]} (AUC = {roc_auc:.3f})', linewidth=0.75)

    plt.plot([0, 1], [0, 1], 'k--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.0])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic Curve')
    plt.legend()
    save_dir = "plots/roc_curves"
    os.makedirs(save_dir, exist_ok=True)
    save_path = os.path.join(save_dir, 'roc_curve.png')
    plt.savefig(save_path, dpi=300)
    plt.close()


if __name__ == '__main__':
    main()
