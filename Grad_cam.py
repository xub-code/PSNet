# from pytorch_grad_cam import GradCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM, XGradCAM, EigenCAM, EigenGradCAM, LayerCAM, FullGrad
# from pytorch_grad_cam import GuidedBackpropReLUModel
# from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
# import cv2
# import numpy as np
# import torch
# from PIL import Image
# import numpy as np
# import matplotlib.pyplot as plt
#
# # from ResNet.Test.A import img_rgb
# from cnn_vit import cnn_vit_tiny as create_model
#
#
# device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
# print('device', device)
# checkpoint=r'weights/best_fold1.pth'
# classes=4
# model = create_model(num_classes=classes).to(device)
# print(model)
# model.load_state_dict(torch.load(checkpoint, map_location=device))
# model.eval()
#
#
# use_cuda = torch.cuda.is_available()
# if use_cuda:
#     model = model.cuda() #如果是gpu的话加速
#
#
# def reshape_transform(tensor, height=7, width=7):
#     # 去掉cls token
#     result = tensor[:, 1:, :].reshape(tensor.size(0),
#                                       height, width, tensor.size(2))
#     # 将通道维度放到第一个位置
#     result = result.transpose(2, 3).transpose(1, 2)
#     return result
#
# # 创建 GradCAM 对象
# """
# GradCAM, ScoreCAM, GradCAMPlusPlus, AblationCAM,
# XGradCAM, EigenCAM, EigenGradCAM, LayerCAM, FullGrad
# """
#
# cam = GradCAM(model=model,
#               target_layers=[model.blocks[-1].norm1],
#               # 这里的target_layer要看模型情况，调试时自己打印下model吧
#               reshape_transform=reshape_transform)
#
# image_path = r"../Data/multi-classification/MD/1 (14).jpg"
#
#
# rgb_img_ori = cv2.imread(image_path, 1)[:, :, ::-1]
#
# rgb_img = cv2.resize(rgb_img_ori, (224, 224))
#
# # 预处理图像
# input_tensor = preprocess_image(
#     rgb_img,
#     mean=[0.485, 0.456, 0.406],
#     std=[0.229, 0.224, 0.225])
#
#
# # 看情况将图像转换为批量形式
# # input_tensor = input_tensor.unsqueeze(0)
# if use_cuda:
#     input_tensor = input_tensor.cuda()
#
# # 计算 grad-cam
# target_category = None # 可以指定一个类别，或者使用 None 表示最高概率的类别
# grayscale_cam = cam(input_tensor=input_tensor, targets=target_category)
# grayscale_cam = grayscale_cam[0, :]
#
# # 将 grad-cam 的输出叠加到原始图像上
# #visualization = show_cam_on_image(rgb_img, grayscale_cam)，借鉴的代码rgb格式不对，换成下面
# visualization = show_cam_on_image(rgb_img.astype(dtype=np.float32)/255,grayscale_cam)
#
# h,w=rgb_img_ori.shape[:2]
# visualization=cv2.resize(visualization,(w,h),interpolation=cv2.INTER_AREA)
#
# # 保存可视化结果
# # cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR, visualization)##注意自己图像格式，吐过本身就是BGR，就不用这行
#
# # 假设 `visualization` 是您计算得到的 CAM 可视化图像
# cv2.imshow('CAM Visualization', visualization)  # 显示图片
# # 等待按键事件后关闭窗口
# cv2.waitKey(0)
# cv2.destroyAllWindows()
# cv2.imwrite('cam.jpg', visualization)


# import os
# import json
# import torch
# import cv2
# import numpy as np
# from pytorch_grad_cam import LayerCAM
# from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
# from cnn_vit import cnn_vit_tiny as create_model
#
# # ==================== 1. 严格配置区域 ====================
# DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
# print(f"⚙️ 运行设备: {DEVICE}")
#
# # 路径配置 (请反复核对路径是否真实存在)
# WEIGHTS_PATH = 'weights/best_fold1.pth'
# JSON_PATH = './class_indices.json'
# # 强烈建议：选一张 VMD (Early MCI) 的图片，这是您论文的核心卖点
# IMG_PATH = r"../Data/multi-classification/MD/1 (19).jpg"
#
# # ==================== 2. 模型加载 ====================
# if not os.path.exists(JSON_PATH):
#     raise FileNotFoundError(f"❌ 找不到类别文件: {JSON_PATH}")
#
# with open(JSON_PATH, "r") as f:
#     class_names = {int(k): v for k, v in json.load(f).items()}
# num_classes = len(class_names)
#
# model = create_model(num_classes=num_classes).to(DEVICE)
#
# if not os.path.exists(WEIGHTS_PATH):
#     raise FileNotFoundError(f"❌ 找不到权重文件: {WEIGHTS_PATH}")
#
# # 加载权重 (使用 strict=True 确保完全匹配)
# weights_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
# model.load_state_dict(weights_dict, strict=True)
# model.eval()
# print("✅ 模型权重加载完毕，状态: 冻结 (Eval Mode)")
#
# # ==================== 3. 图像高保真预处理 ====================
# if not os.path.exists(IMG_PATH):
#     raise FileNotFoundError(f"❌ 找不到图片: {IMG_PATH}")
#
# img_bgr = cv2.imread(IMG_PATH)
# if img_bgr is None:
#     raise ValueError("❌ OpenCV 读取图片失败，请检查文件格式")
#
# # 转换为 RGB 并使用双三次插值调整大小 (保证底图清晰)
# img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
# img_rgb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_CUBIC)
#
# # 归一化 (必须与训练时完全一致，否则模型看任何图都是噪声)
# input_tensor = preprocess_image(
#     img_rgb,
#     mean=[0.485, 0.456, 0.406],
#     std=[0.229, 0.224, 0.225]
# ).to(DEVICE)
#
# # ==================== 4. 预测与验证 ====================
# # 先看模型觉得这张图是什么，如果预测错了，热力图看哪里都没意义
# with torch.no_grad():
#     output = model(input_tensor)
#     probs = torch.softmax(output, dim=1)
#     conf, idx = probs.max(1)
#     pred_label = class_names[idx.item()]
#     conf_val = conf.item()
#
# print("-" * 40)
# print(f"📸 输入图片: {os.path.basename(IMG_PATH)}")
# print(f"🧠 模型预测: {pred_label}")
# print(f"📊 置信度:   {conf_val:.4f} (如果低于 0.6，建议换张图测试)")
# print("-" * 40)
# target_layers = [model.cnn_stages[-1]]
# print(f"🎯 可视化目标层: model.cnn_stages[-1] (28x28 Resolution)")
# cam = LayerCAM(model=model, target_layers=target_layers)
# grayscale_cam = cam(input_tensor=input_tensor, targets=None)
# grayscale_cam = grayscale_cam[0, :]
#
# # 【自我检查机制】
# if grayscale_cam.max() < 0.1:
#     print("⚠️ 警告：热力图激活值极低！这说明模型并没有在这个层面上找到强烈的特征支撑。")
#     print("   可能原因：1. 这张图确实很难分辨 2. 模型主要靠更深层的 ViT 全局特征做决策")
# else:
#     print(f"✅ 热力图生成成功 (激活强度: {grayscale_cam.max():.2f})")
# # ==================== 7. 叠加与保存 ====================
# rgb_img_float = img_rgb.astype(np.float32) / 255.0
# # image_weight=0.5 让原图稍微淡一点，突出红色热力图
# visualization = show_cam_on_image(rgb_img_float, grayscale_cam, use_rgb=True, image_weight=0.7)
#
# # 保存文件
# save_name = f"Verified_CAM_{pred_label}_conf{conf_val:.2f}.jpg"
# cv2.imwrite(save_name, cv2.cvtColor(visualization, cv2.COLOR_RGB2BGR))
#
# print(f"💾 结果已保存至: {save_name}")

import os
import json
import time
import torch
import cv2
import numpy as np
from pytorch_grad_cam import LayerCAM
from pytorch_grad_cam.utils.image import show_cam_on_image, preprocess_image
from cnn_vit import cnn_vit_tiny as create_model

# ==================== 1. 配置 ====================
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"⚙️ 运行设备: {DEVICE}")

WEIGHTS_PATH = 'weights/best_fold1.pth'
JSON_PATH = './class_indices.json'
IMG_PATH = r"../Data/multi-classification/VMD/8.jpg"

OUT_DIR = "./cam_outputs_paper"
os.makedirs(OUT_DIR, exist_ok=True)

IMAGE_WEIGHT = 0.70       # 原图占比（越小热力图越突出）
CLIP_PERCENTILE = 60      # 50~70：越大热点越集中（推荐 60）

# ==================== 2. 模型加载 ====================
if not os.path.exists(JSON_PATH):
    raise FileNotFoundError(f"❌ 找不到类别文件: {JSON_PATH}")

with open(JSON_PATH, "r", encoding="utf-8") as f:
    class_names = {int(k): v for k, v in json.load(f).items()}
num_classes = len(class_names)

model = create_model(num_classes=num_classes).to(DEVICE)

if not os.path.exists(WEIGHTS_PATH):
    raise FileNotFoundError(f"❌ 找不到权重文件: {WEIGHTS_PATH}")

weights_dict = torch.load(WEIGHTS_PATH, map_location=DEVICE)
model.load_state_dict(weights_dict, strict=True)
model.eval()
print("✅ 模型权重加载完毕，Eval 模式")

# ==================== 3. 图像预处理 ====================
if not os.path.exists(IMG_PATH):
    raise FileNotFoundError(f"❌ 找不到图片: {IMG_PATH}")

img_bgr = cv2.imread(IMG_PATH)
if img_bgr is None:
    raise ValueError("❌ OpenCV 读取图片失败，请检查文件格式")

img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
img_rgb = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_CUBIC)

input_tensor = preprocess_image(
    img_rgb,
    mean=[0.485, 0.456, 0.406],
    std=[0.229, 0.224, 0.225]
).to(DEVICE)

# ==================== 4. 预测 ====================
with torch.no_grad():
    output = model(input_tensor)
    probs = torch.softmax(output, dim=1)
    conf, idx = probs.max(1)
    pred_id = int(idx.item())
    pred_label = class_names.get(pred_id, str(pred_id))
    conf_val = float(conf.item())

print("-" * 50)
print(f"📸 输入图片: {os.path.basename(IMG_PATH)}")
print(f"🧠 模型预测: {pred_label}")
print(f"📊 置信度:   {conf_val:.4f}")
print("-" * 50)

# ==================== 5. CAM 生成 ====================
target_layers = [model.cnn_stages[-1]]
print("🎯 可视化目标层: model.cnn_stages[-1] (约 28x28)")

cam = LayerCAM(model=model, target_layers=target_layers)
grayscale_cam = cam(input_tensor=input_tensor, targets=None)[0, :]

# ==================== 6. 轻量美化（让热点更集中） ====================
# 归一化到 [0,1]
grayscale_cam = np.nan_to_num(grayscale_cam, nan=0.0, posinf=0.0, neginf=0.0)
cmin, cmax = float(grayscale_cam.min()), float(grayscale_cam.max())
if cmax - cmin > 1e-8:
    grayscale_cam = (grayscale_cam - cmin) / (cmax - cmin + 1e-8)

# percentile 截断（可注释掉这段就完全“原始CAM”）
thr = float(np.percentile(grayscale_cam, CLIP_PERCENTILE))
grayscale_cam = np.clip(grayscale_cam - thr, 0.0, 1.0)
if grayscale_cam.max() > 1e-8:
    grayscale_cam = grayscale_cam / (grayscale_cam.max() + 1e-8)

# ==================== 7. 叠加与保存（只保存两张） ====================
rgb_float = img_rgb.astype(np.float32) / 255.0
overlay = show_cam_on_image(rgb_float, grayscale_cam, use_rgb=True, image_weight=IMAGE_WEIGHT)

ts = time.strftime("%Y%m%d_%H%M%S")
base = f"{ts}_S4_LayerCAM_pred-{pred_label}_conf{conf_val:.2f}"
base = base.replace(" ", "_")

save_original = os.path.join(OUT_DIR, base + "_original.jpg")
save_overlay = os.path.join(OUT_DIR, base + "_overlay.jpg")

# 保存原图
cv2.imwrite(save_original, cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
# 保存叠加图
cv2.imwrite(save_overlay, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

print(f"💾 已保存两张图：\n  {save_original}\n  {save_overlay}")
