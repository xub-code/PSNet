import os
import json
import torch
import numpy as np
from PIL import Image
from torchvision import transforms
from cnn_vit import cnn_vit_tiny as create_model


def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using {device} device for testing.")

    num_classes = 4

    # 数据预处理（与训练时完全一致）
    data_transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    test_dir = r"../oasis/test"
    assert os.path.exists(test_dir), f"Directory '{test_dir}' does not exist."

    json_path = './class_indices.json'
    assert os.path.exists(json_path), f"File '{json_path}' does not exist."

    with open(json_path, "r") as f:
        class_indict = json.load(f)

    # 加载模型（显式设置 use_knowledge=True）
    model = create_model(
        num_classes=num_classes,
    ).to(device)

    model_weight_path = "./weights/best.pth"
    assert os.path.exists(model_weight_path), f"Weight file '{model_weight_path}' not found."
    model.load_state_dict(torch.load(model_weight_path, map_location=device))
    model.eval()

    class_folder_to_label = {v: int(k) for k, v in class_indict.items()}
    confusion_matrix = torch.zeros((num_classes, num_classes), dtype=torch.int32)

    # 测试循环（保持原有逻辑）
    for class_folder in os.listdir(test_dir):
        class_folder_path = os.path.join(test_dir, class_folder)
        if os.path.isdir(class_folder_path):
            true_class = class_folder_to_label.get(class_folder, None)
            if true_class is not None:
                for img_file in os.listdir(class_folder_path):
                    img_path = os.path.join(class_folder_path, img_file)
                    img = Image.open(img_path).convert('RGB')
                    img_tensor = data_transform(img).unsqueeze(0).to(device)

                    with torch.no_grad():
                        output = model(img_tensor)
                        predict = torch.softmax(output, dim=1)
                        predict_class = torch.argmax(predict, dim=1).item()

                    confusion_matrix[true_class, predict_class] += 1

    # 指标计算部分（添加Specificity计算）
    print("\nPer-Class Metrics:")
    precisions, recalls, f1_scores, specificities, accuracies = [], [], [], [], []
    for i in range(num_classes):
        TP = confusion_matrix[i, i]
        FP = confusion_matrix[:, i].sum() - TP
        FN = confusion_matrix[i, :].sum() - TP
        TN = confusion_matrix.sum() - TP - FP - FN

        # 计算每类Accuracy
        class_accuracy = TP / (TP + FN) if (TP + FN) != 0 else 0

        precision = TP / (TP + FP) if (TP + FP) != 0 else 0
        recall = TP / (TP + FN) if (TP + FN) != 0 else 0
        specificity = TN / (TN + FP) if (TN + FP) != 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) != 0 else 0

        precisions.append(precision)
        recalls.append(recall)
        specificities.append(specificity)
        f1_scores.append(f1)
        accuracies.append(class_accuracy)

        class_name = class_indict[str(i)]
        print(f"Class {class_name}:")
        print(f"  Accuracy:  {class_accuracy * 100:.2f}%")  # 新增每类Accuracy输出
        print(f"  Precision: {precision * 100:.2f}%")
        print(f"  Recall:    {recall * 100:.2f}%")
        print(f"  Specificity: {specificity * 100:.2f}%")
        print(f"  F1 Score:  {f1 * 100:.2f}%\n")

    macro_precision = np.mean(precisions)
    macro_recall = np.mean(recalls)
    macro_specificity = np.mean(specificities)
    macro_f1 = np.mean(f1_scores)
    macro_accuracy = np.mean(accuracies)  # 新增宏平均Accuracy

    print(f"Macro Average:")
    print(f"  Accuracy:  {macro_accuracy * 100:.2f}%")  # 新增宏平均Accuracy输出
    print(f"  Precision: {macro_precision * 100:.2f}%")
    print(f"  Recall:    {macro_recall * 100:.2f}%")
    print(f"  Specificity: {macro_specificity * 100:.2f}%")
    print(f"  F1 Score:  {macro_f1 * 100:.2f}%")

    total_accuracy = np.diag(confusion_matrix).sum() / confusion_matrix.sum()
    print(f"\nOverall Accuracy: {total_accuracy * 100:.2f}%")


if __name__ == '__main__':
    main()