import os
import json
import torch
from PIL import Image
from torchvision import transforms
import matplotlib.pyplot as plt

from cnn_vit import cnn_vit_tiny as create_model
import numpy as np


plt.rcParams['font.sans-serif'] = ['SimHei'] # 步骤一（替换sans-serif字体）
plt.rcParams['axes.unicode_minus'] = False   # 步骤二（解决坐标轴负数的负号显示问题）
def main():
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    # 1. 加载类别索引和名称
    json_path = './class_indices.json'
    assert os.path.exists(json_path), f"文件 '{json_path}' 不存在."
    with open(json_path, "r") as f:
        class_indict = json.load(f)
    class_names = list(class_indict.values())  # 获取类别名称列表
    num_classes = len(class_names)
    # 2. 图像预处理
    data_transform = transforms.Compose([transforms.Resize(256),
                                       transforms.CenterCrop(224),
                                       transforms.ToTensor(),
                                       transforms.Normalize([0.485, 0.456, 0.406],
                                                            [0.229, 0.224, 0.225])])

    # 3. 加载图像
    img_path = r"/home/xub/Projects/Paper/Data/test/AD/AD002_S_0816a104.png"
    assert os.path.exists(img_path), f"图像文件 '{img_path}' 不存在."
    img = Image.open(img_path).convert('RGB')
    plt.imshow(img)

    # 4. 创建模型（需与训练时的配置一致）
    model = create_model(
        num_classes=num_classes,
    ).to(device)

    # 5. 加载模型权重（支持命令行参数或固定路径）
    model_weight_path = "weights/best_fold1.pth"  # 可改为通过参数传入
    assert os.path.exists(model_weight_path), f"权重文件 '{model_weight_path}' 不存在."
    model.load_state_dict(torch.load(model_weight_path, map_location=device))
    model.eval()

    # 6. 预处理图像并生成虚拟标签（预测时需要一个batch_size=1的标签张量）
    img_tensor = data_transform(img)
    img_tensor = torch.unsqueeze(img_tensor, dim=0).to(device)


    # 7. 推理
    with torch.no_grad():
        output = model(img_tensor)  # 传入虚拟标签
        predict = torch.softmax(output, dim=1).squeeze().cpu().numpy()
        predict_cla = np.argmax(predict)

    # 8. 结果展示
    print_res = f"预测类别: {class_indict[str(predict_cla)]}, 概率: {predict[predict_cla]:.4f}"
    plt.title(print_res)
    print("各分类概率:")
    for i, prob in enumerate(predict):
        print(f"{class_indict[str(i)]}: {prob:.4f}")
    plt.show()


if __name__ == '__main__':
    main()
