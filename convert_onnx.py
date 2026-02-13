import torch
import onnx
from tqdm import tqdm
from cnn_vit import cnn_vit_tiny as create_model


def export_model_to_onnx(model_path, output_onnx_path, num_classes=4):
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # 1. 初始化模型并加载权重
    model = create_model(
        num_classes=num_classes,
    ).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    # 2. 定义输入张量（显式指定float32类型，解决类型推断警告）
    batch_size = 1
    image_input = torch.randn(
        batch_size, 3, 224, 224,
        dtype=torch.float32,  # 显式指定输入数据类型
        device=device
    )

    # 3. 导出 ONNX，传入所有必需输入并优化配置
    with torch.no_grad():
        pbar = tqdm(total=1, desc="Exporting to ONNX")
        try:
            torch.onnx.export(
                model,
                (image_input),  # 输入张量（已指定类型，避免类型推断问题）
                output_onnx_path,
                input_names=["images"],
                output_names=["output"],
                opset_version=13,
                dynamic_axes={  # 启用动态批次大小（可选，根据部署需求）
                    "images": {0: "batch_size"},
                    "output": {0: "batch_size"}
                },
                do_constant_folding=True,  # 启用常量折叠优化模型体积
                # 以下参数针对Vit中的除法警告修复（需在模型定义中修改，示例为假设的模型调整）
                # 注意：实际需在模型代码（cnn_vit.py）中修复__floordiv__警告，例如：
                # 将 C // self.num_heads 替换为 torch.div(C, self.num_heads, rounding_mode='trunc')
            )
            pbar.update(1)
            pbar.close()
        except Exception as e:
            print(f"Export failed: {e}")
            pbar.close()
            return

    # 4. 验证 ONNX 模型
    try:
        onnx_model = onnx.load(output_onnx_path)
        onnx.checker.check_model(onnx_model)
        print("ONNX model exported successfully and verified!")
    except Exception as e:
        print(f"ONNX model verification failed: {e}")


if __name__ == "__main__":
    model_path = "./weights/best_fold1.pth"  # 训练保存的权重路径
    output_onnx_path = "model.onnx"
    export_model_to_onnx(model_path, output_onnx_path)
