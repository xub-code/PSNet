import torch
import torch.nn as nn


class DenseReuseASPP(nn.Module):
    def __init__(self, in_channels, dilations=[1, 2, 3], out_channels=None):
        super().__init__()
        self.dilations = dilations
        self.out_channels = out_channels if out_channels is not None else in_channels
        assert self.out_channels == in_channels, "输出通道需与输入通道一致以支持相加操作"

        # 全局平均池化分支
        self.global_pooling = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.GELU(),
        )

        # 空洞卷积分支
        self.conv_blocks = nn.ModuleList()
        for i, d in enumerate(dilations):
            self.conv_blocks.append(
                nn.Sequential(
                    nn.Conv2d(in_channels, in_channels, 3,
                              padding=d, dilation=d, bias=False),
                    nn.BatchNorm2d(in_channels),
                    nn.GELU()
                )
            )

        # 1x1卷积输入通道数为所有分支的总和（全局池化 + 空洞卷积）
        conv1x1_in_channels = in_channels * (len(dilations) + 1)  # +1 是因为全局池化分支
        self.conv1x1 = nn.Conv2d(conv1x1_in_channels, in_channels, kernel_size=1)

    def forward(self, x):
        # 初始特征经过全局平均池化处理
        global_feat = self.global_pooling(x)
        # 使用双线性插值恢复到原始尺寸
        global_feat = nn.functional.interpolate(global_feat, size=x.size()[2:], mode='bilinear', align_corners=True)
        feat_list = [global_feat]

        # 计算不同扩张率下的特征图
        for i, conv_block in enumerate(self.conv_blocks):
            input_feat = sum(feat_list)
            out_feat = conv_block(input_feat)
            feat_list.append(out_feat)

        # 拼接所有特征图
        concatenated_feats = torch.cat(feat_list, dim=1)

        # 通过1x1卷积降维
        output = self.conv1x1(concatenated_feats)

        return output