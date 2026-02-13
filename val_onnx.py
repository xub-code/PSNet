import onnxruntime as ort
import numpy as np

# 加载 ONNX 模型
session = ort.InferenceSession("model.onnx")

# 获取正确的输入名称
input_name = session.get_inputs()[0].name
print(f"Model expects input name: {input_name}")

# 构造输入张量（NCHW 格式，假设模型输入尺寸为 224x224）
input_tensor = np.random.rand(1, 3, 224, 224).astype(np.float32)

# 推理（使用正确的输入名称）
outputs = session.run(None, {input_name: input_tensor})
print("ONNX inference output shape:", [o.shape for o in outputs])
