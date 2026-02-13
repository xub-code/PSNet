import os
import json
import numpy as np
import onnxruntime as ort
from PIL import Image
import matplotlib.pyplot as plt


def preprocess_image(image_path):
    """严格对标 torchvision.transforms 的逐步骤实现（浮点精度一致）"""
    # 1. 加载图像并转为RGB（与PyTorch预处理一致）
    img = Image.open(image_path).convert('RGB')  # 确保3通道，避免灰度图

    # 2. Resize到256x256（双线性插值，与torchvision默认一致）
    # PIL.Image.BILINEAR 对应 torchvision.transforms.InterpolationMode.BILINEAR
    img = img.resize((256, 256), resample=Image.BILINEAR)

    # 3. 中心裁剪（坐标计算与torchvision完全一致）
    width, height = img.size
    target_size = 224
    left = (width - target_size) // 2
    top = (height - target_size) // 2
    right = left + target_size
    bottom = top + target_size
    img = img.crop((left, top, right, bottom))

    # 4. 转换为numpy数组并归一化到[0,1]（严格复现ToTensor）
    # ToTensor的实现：将PIL图像的uint8像素转为0-1的float32，通道顺序为CHW
    img_np = np.array(img, dtype=np.uint8)  # 先获取原始uint8数据
    img_float = img_np.astype(np.float32) / 255.0  # 显式转换，与ToTensor一致

    # 5. 标准化（对标Normalize，注意通道顺序为RGB）
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    # 在HWC维度上，对每个通道独立标准化（等价于CHW的逐通道处理）
    for c in range(3):
        img_float[..., c] = (img_float[..., c] - mean[c]) / std[c]

    # 6. 维度转换为CHW（与PyTorch的通道优先一致）
    img_chw = img_float.transpose((2, 0, 1))  # HWC -> CHW

    # 7. 添加batch维度（模型输入要求NCHW）
    img_input = np.expand_dims(img_chw, axis=0)

    return img_input


def main():
    # 推理配置（与代码1一致）
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if ort.get_device() == 'GPU' else [
        'CPUExecutionProvider']
    session = ort.InferenceSession("model.onnx", providers=providers)

    img_path = r"/home/xub/Projects/Paper/Data/test/AD/AD002_S_0816b081.png"
    assert os.path.exists(img_path), f"file: '{img_path}' does not exist."

    # 对比模式：打印PyTorch预处理结果（仅调试用）
    # torch_input = torch_preprocess(img_path)
    # numpy_input = preprocess_image(img_path)
    # print("Pixel (0,0,0) diff:", np.abs(torch_input - numpy_input).max())  # 应接近1e-7以下

    # 显示原始图片（与代码1一致）
    original_img = Image.open(img_path).convert('RGB')
    plt.imshow(original_img)

    img = preprocess_image(img_path)

    # 加载类别索引（与代码1一致）
    json_path = './class_indices.json'
    assert os.path.exists(json_path), f"file: '{json_path}' does not exist."
    with open(json_path, "r") as f:
        class_indict = json.load(f)

    # 推理（与代码1一致）
    inputs = {session.get_inputs()[0].name: img}
    outputs = session.run(None, inputs)
    predict = outputs[0][0]

    # 计算概率（与代码1一致）
    def softmax(x):
        exp_x = np.exp(x - np.max(x))  # 防止溢出
        return exp_x / np.sum(exp_x)

    predict_probs = softmax(predict)
    predict_cla = np.argmax(predict_probs)

    print_res = "class: {}   prob: {:.6f}".format(class_indict[str(predict_cla)],
                                                  predict_probs[predict_cla])
    plt.title(print_res)
    for i in range(len(predict_probs)):
        print("class: {:10}   prob: {:.6f}".format(class_indict[str(i)],
                                                   predict_probs[i]))
    plt.show()


if __name__ == '__main__':
    main()
