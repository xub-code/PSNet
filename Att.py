import torch
from torch import nn
from torch.nn import init


class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, padding):
        super(DepthwiseSeparableConv, self).__init__()
        # 深度卷积：每个输入通道由一个独立的卷积核处理
        self.depthwise = nn.Conv2d(in_channels, in_channels, kernel_size,
                                   padding=padding, groups=in_channels, bias=False)
        # 逐点卷积：应用1x1卷积将深度卷积的输出组合
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        return x


class PSA(nn.Module):

    def __init__(self, channel=512, reduction=4, S=4):
        super().__init__()
        self.S = S

        self.convs = nn.ModuleList()
        for i in range(S):
            # 使用深度可分离卷积替代标准卷积
            self.convs.append(DepthwiseSeparableConv(
                channel // S, channel // S,
                kernel_size=2 * (i + 1) + 1,
                padding=i + 1
            ))

        self.se_blocks = nn.ModuleList()
        for i in range(S):
            self.se_blocks.append(nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(channel // S, channel // (S * reduction), kernel_size=1, bias=False),
                nn.ReLU(),
                nn.Conv2d(channel // (S * reduction), channel // S, kernel_size=1, bias=False),
                nn.Sigmoid()
            ))

        self.softmax = nn.Softmax(dim=1)

    def init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                init.constant_(m.weight, 1)
                init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                init.normal_(m.weight, std=0.001)
                if m.bias is not None:
                    init.constant_(m.bias, 0)
            # 初始化深度可分离卷积中的卷积层
            elif isinstance(m, DepthwiseSeparableConv):
                init.kaiming_normal_(m.depthwise.weight, mode='fan_out')
                init.kaiming_normal_(m.pointwise.weight, mode='fan_out')

    def forward(self, x):
        b, c, h, w = x.size()

        # Step1:SPC module
        SPC_out = x.view(b, self.S, c // self.S, h, w)  # bs,s,ci,h,w
        # 改为：对每个通道独立计算并复制，避免视图原地修改
        SPC_out_list = []
        for idx, conv in enumerate(self.convs):
            channel_tensor = SPC_out[:, idx, :, :, :]  # 取出第 idx 通道（视图）
            processed_tensor = conv(channel_tensor)  # 卷积得到新张量
            SPC_out_list.append(processed_tensor)  # 保存新张量，不原地修改视图
        SPC_out = torch.stack(SPC_out_list, dim=1)  # 重新拼接，避免视图依赖

        # Step2:SE weight
        se_out = []
        for idx, se in enumerate(self.se_blocks):
            se_out.append(se(SPC_out[:, idx, :, :, :]))
        SE_out = torch.stack(se_out, dim=1)
        SE_out = SE_out.expand_as(SPC_out)

        # Step3:Softmax
        softmax_out = self.softmax(SE_out)

        # Step4:SPA
        PSA_out = SPC_out * softmax_out
        PSA_out = PSA_out.view(b, -1, h, w)

        return PSA_out


if __name__ == '__main__':
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PSA(channel=512, reduction=8).to(device)
    input_size = (512, 7, 7)