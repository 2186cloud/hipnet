"""
与视觉有关的部件放在此部分
"""
import cv2
import torch.nn as nn
import torch
import numpy as np
import matplotlib.pyplot as plt
from torch.nn import functional as F
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange, Reduce


class OpticNerve(nn.Module):
    """
    视神经
    目前使用4层卷积组成，由于使用极小训练数据，所以不用bn层
    这一部分不参与海马学习，首先单独加载训练好的权重
    输出维度为794
    todo:可能没必要很多通道
    """

    def __init__(self):
        super(OpticNerve, self).__init__()
        self.four_layer_conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(3, 1, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(1, 1, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(1, 1, 3, 1, 1),
            nn.ReLU()
        )
        print('视觉加载完成')

    def forward(self, x):
        output = self.four_layer_conv(x)
        return output


class OpticNerve_(nn.Module):
    """
    视神经
    目前使用4层卷积组成，由于使用极小训练数据，所以不用bn层
    这一部分不参与海马学习，首先单独加载训练好的权重
    输出维度：
    todo:可能没必要很多通道
    """

    def __init__(self):
        super(OpticNerve_, self).__init__()
        self.four_layer_conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=3, kernel_size=3, stride=1, padding=1, bias=False),
            nn.ReLU(),
            nn.Conv2d(3, 4, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(4, 8, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(8, 16, 3, 1, 1),
            nn.ReLU()
        )
        print('视觉加载完成')

    def forward(self, x):
        output = self.four_layer_conv(x)
        return output


class OpticNerve_s(nn.Module):
    """
    视神经
    目前使用4层卷积组成，由于使用极小训练数据，所以不用bn层
    这一部分不参与海马学习，首先单独加载训练好的权重
    输出维度：
    todo:可能没必要很多通道
    """

    def __init__(self):
        super(OpticNerve_s, self).__init__()
        self.four_layer_conv = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=96, kernel_size=7, stride=2, padding=0, bias=False),
            nn.ReLU(),
            nn.MaxPool2d(3, stride=2),
            nn.Conv2d(3, 4, 3, 1, 0),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(4, 4, 3, 1, 0),
            nn.ReLU(),
            nn.Conv2d(4, 8, 3, 1, 0),
            nn.ReLU()
        )
        print('视觉加载完成')

    def forward(self, x):
        output = self.four_layer_conv(x)
        return output


class OpticNerve_ZF(nn.Module):
    """
    视神经
    目前使用4层卷积组成，由于使用极小训练数据，所以不用bn层
    这一部分不参与海马学习，首先单独加载训练好的权重
    输出维度：
    todo:可能没必要很多通道
    """

    def __init__(self):
        super(OpticNerve_ZF, self).__init__()
        self.zf_conv = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=7, stride=2, padding=2),  # input[3, 224, 224]  output[96, 111, 111]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # output[96, 55, 55]
            nn.Conv2d(4, 8, kernel_size=5, padding=2),  # output[256, 55, 55]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # output[256, 27, 27]
            nn.Conv2d(8, 16, kernel_size=3, padding=1),  # output[512, 27, 27]
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # output[1024, 27, 27]
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 16, kernel_size=3, padding=1),  # output[512, 27, 27]
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(kernel_size=3, stride=2),  # output[512, 13, 13]
        )
        print('视觉加载完成')

    def forward(self, x):
        output = self.zf_conv(x)
        return output


class OpticNerve_ZF_2(nn.Module):
    """
    视神经
    目前使用4层卷积组成，由于使用极小训练数据，所以不用bn层
    这一部分不参与海马学习，首先单独加载训练好的权重
    输出维度：
    todo:可能没必要很多通道
    """

    def __init__(self):
        super(OpticNerve_ZF_2, self).__init__()
        self.zf_conv = nn.Sequential(
            nn.Conv2d(1, 4, kernel_size=7, stride=2, padding=2),  # input[3, 224, 224]  output[96, 111, 111]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # output[96, 55, 55]
            nn.Conv2d(4, 16, kernel_size=5, padding=2),  # output[256, 55, 55]
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),  # output[256, 27, 27]
            nn.Conv2d(16, 64, kernel_size=3, padding=1),  # output[512, 27, 27]
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # output[1024, 27, 27]
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),  # output[512, 27, 27]
            nn.ReLU(inplace=True),
            # nn.MaxPool2d(kernel_size=3, stride=2),  # output[512, 13, 13]
        )
        print('视觉加载完成')

    def forward(self, x):
        output = self.zf_conv(x)
        return output


class OpticNerve_V1():
    """
    直接指定视觉设计
    """

    def __init__(self):
        self.size = 224  # 图的大小
        # 方向卷积核
        self.V1_kernel1 = torch.tensor([[[[-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1],  # 90
                                          [-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1]]]], dtype=torch.float32)
        self.V1_kernel2 = torch.tensor([[[[-1, -1, -1, 4, -1], [-1, -1, 1.5, 1.5, -1], [-1, -1, 4, -1, -1],  # 60
                                          [-1, 1.5, 1.5, -1, -1], [-1, 4, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_kernel3 = torch.tensor([[[[-1, -1, -1, -1, 4], [-1, -1, -1, 4, -1], [-1, -1, 4, -1, -1],  # 45
                                          [-1, 4, -1, -1, -1], [4, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_kernel4 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, 1.5, 4], [-1, 1.5, 4, 1.5, -1],  # 30
                                          [4, 1.5, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_kernel5 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [4, 4, 4, 4, 4],  # 0
                                          [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_kernel6 = torch.tensor([[[[-1, -1, -1, -1, -1], [4, 1.5, -1, -1, -1], [-1, 1.5, 4, 1.5, -1],  # -30
                                          [-1, -1, -1, 1.5, 4], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_kernel7 = torch.tensor([[[[4, -1, -1, -1, -1], [-1, 4, -1, -1, -1], [-1, -1, 4, -1, -1],  # -45
                                          [-1, -1, -1, 4, -1], [-1, -1, -1, -1, 4]]]], dtype=torch.float32)
        self.V1_kernel8 = torch.tensor([[[[-1, 4, -1, -1, -1], [-1, 1.5, 1.5, -1, -1], [-1, -1, 4, -1, -1],  # -60
                                          [-1, -1, 1.5, 1.5, -1], [-1, -1, -1, 4, -1]]]], dtype=torch.float32)

        self.V1_kernel1_15 = torch.tensor([[[[0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],  # 90
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             ]]], dtype=torch.float32)
        self.V1_kernel2_15 = torch.tensor([[[[0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 1.5, 1.5, -1, 0, 0],  # 60
                                             [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, -1, 1.5, 1.5, -1, -1, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, -1, 4, -1, -1, -1, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 1.5, 1.5, -1, -1, -1, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, -1, 4, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 1.5, 1.5, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, 1.5, 1.5, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, 4, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, -1, -1, -1, 1.5, 1.5, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, -1, -1, -1, 4, -1, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, -1, -1, 1.5, 1.5, -1, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, -1, 1.5, 1.5, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0]
                                             ]]], dtype=torch.float32)
        self.V1_kernel3_15 = torch.tensor([[[[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 4],  # 45
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, 4, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 4, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 4, -1, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, -1, -1, -1, -1],
                                             [0, 0, 0, 0, 0, -1, -1, -1, -1, 4, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, -1, 4, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, 4, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 4, -1, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, -1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, 4, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, 4, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, 4, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [4, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                                             ]]], dtype=torch.float32)
        self.V1_kernel4_15 = torch.tensor([[[[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 30
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 1.5],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 1.5, 4, 1.5],
                                             [0, 0, 0, 0, 0, -1, -1, -1, -1, -1, 1.5, 4, 1.5, -1, -1],
                                             [0, 0, 0, 0, 0, -1, -1, -1, 1.5, 4, 1.5, -1, -1, -1, -1],
                                             [0, 0, 0, 0, 0, -1, 1.5, 4, 1.5, -1, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, -1, 1.5, 4, 1.5, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [-1, -1, 1.5, 4, 1.5, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [1.5, 4, 1.5, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [1.5, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                                             ]]], dtype=torch.float32)
        self.V1_kernel5_15 = torch.tensor([[[[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # 0
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                                             [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                                             [4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4],
                                             [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                                             [-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
                                             ]]], dtype=torch.float32)
        self.V1_kernel6_15 = torch.tensor([[[[0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # -30
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [1.5, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [1.5, 4, 1.5, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, 1.5, 4, 1.5, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, -1, 1.5, 4, 1.5, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, 1.5, 4, 1.5, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, -1, 1.5, 4, 1.5, -1, -1, -1, -1],
                                             [0, 0, 0, 0, 0, -1, -1, -1, -1, -1, 1.5, 4, 1.5, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 1.5, 4, 1.5],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 1.5],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             ]]], dtype=torch.float32)
        self.V1_kernel7_15 = torch.tensor([[[[4, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],  # -45
                                             [-1, 4, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, 4, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, 4, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [-1, -1, -1, -1, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 4, -1, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, 4, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, -1, 4, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, -1, -1, 4, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, -1, -1, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, 4, -1, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 4, -1, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, 4, -1],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 4]
                                             ]]], dtype=torch.float32)
        self.V1_kernel8_15 = torch.tensor([[[[0, 0, -1, 1.5, 1.5, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0],  # -60
                                             [0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, -1, -1, 1.5, 1.5, -1, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, -1, -1, -1, 4, -1, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, -1, -1, -1, 1.5, 1.5, 0, 0, 0, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, 4, -1, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, 1.5, 1.5, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, 1.5, 1.5, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, -1, -1, -1, 4, -1, 0, 0, 0, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, 1.5, 1.5, -1, -1, -1, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, -1, 4, -1, -1, -1, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, -1, 1.5, 1.5, -1, -1, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 4, -1, -1, 0, 0],
                                             [0, 0, 0, 0, 0, 0, 0, 0, -1, -1, 1.5, 1.5, -1, 0, 0]
                                             ]]], dtype=torch.float32)

        # 角度卷积核
        self.V1_angle_kernel1 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, 4, 4, 4],  # L
                                                [-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel2 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [4, 4, 4, -1, -1],
                                                [-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel3 = torch.tensor([[[[-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1], [4, 4, 4, -1, -1],
                                                [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel4 = torch.tensor([[[[-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1], [-1, -1, 4, 4, 4],
                                                [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel5 = torch.tensor([[[[-1, -1, -1, -1, 4], [-1, -1, -1, 4, -1], [-1, -1, 4, -1, -1],  # V
                                                [-1, -1, -1, 4, -1], [-1, -1, -1, -1, 4]]]], dtype=torch.float32)
        self.V1_angle_kernel6 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, 4, -1, -1],
                                                [-1, 4, -1, 4, -1], [4, -1, -1, -1, 4]]]], dtype=torch.float32)
        self.V1_angle_kernel7 = torch.tensor([[[[4, -1, -1, -1, -1], [-1, 4, -1, -1, -1], [-1, -1, 4, -1, -1],
                                                [-1, 4, -1, -1, -1], [4, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel8 = torch.tensor([[[[4, -1, -1, -1, 4], [-1, 4, -1, 4, -1], [-1, -1, 4, -1, -1],
                                                [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)

        self.V1_angle_kernel9 = torch.tensor([[[[-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1],  # Y1
                                                [-1, 4, -1, -1, -1], [4, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel10 = torch.tensor([[[[4, -1, -1, -1, -1], [-1, 4, -1, -1, -1], [-1, -1, 4, 4, 4],
                                                 [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel11 = torch.tensor([[[[-1, -1, -1, -1, 4], [-1, -1, -1, 4, -1], [-1, -1, 4, -1, -1],
                                                 [-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel12 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [4, 4, 4, -1, -1],
                                                 [-1, -1, -1, 4, -1], [-1, -1, -1, -1, 4]]]], dtype=torch.float32)
        self.V1_angle_kernel13 = torch.tensor([[[[-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1],  # Y2
                                                 [-1, -1, -1, 4, -1], [-1, -1, -1, -1, 4]]]], dtype=torch.float32)
        self.V1_angle_kernel14 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, 4, 4, 4],
                                                 [-1, 4, -1, -1, -1], [4, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel15 = torch.tensor([[[[4, -1, -1, -1, -1], [-1, 4, -1, -1, -1], [-1, -1, 4, -1, -1],
                                                 [-1, -1, 4, -1, -1], [-1, -1, 4, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel16 = torch.tensor([[[[-1, -1, -1, -1, 4], [-1, -1, -1, 4, -1], [4, 4, 4, -1, -1],
                                                 [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)

        self.V1_angle_kernel17 = torch.tensor([[[[-1, -1, 4, -1, 4], [-1, -1, 4, 4, -1], [-1, -1, 4, -1, -1],  # >1
                                                 [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel18 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, 4, 4, 4],
                                                 [-1, -1, -1, 4, -1], [-1, -1, -1, -1, 4]]]], dtype=torch.float32)
        self.V1_angle_kernel19 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, 4, -1, -1],
                                                 [-1, 4, 4, -1, -1], [4, -1, 4, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel20 = torch.tensor([[[[4, -1, -1, -1, -1], [-1, 4, -1, -1, -1], [4, 4, 4, -1, -1],
                                                 [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel21 = torch.tensor([[[[4, -1, 4, -1, -1], [-1, 4, 4, -1, -1], [-1, -1, 4, -1, -1],  # >2
                                                 [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel22 = torch.tensor([[[[-1, -1, -1, -1, 4], [-1, -1, -1, 4, -1], [-1, -1, 4, 4, 4],
                                                 [-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1]]]], dtype=torch.float32)
        self.V1_angle_kernel23 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [-1, -1, 4, -1, -1],
                                                 [-1, -1, 4, 4, -1], [-1, -1, 4, -1, 4]]]], dtype=torch.float32)
        self.V1_angle_kernel24 = torch.tensor([[[[-1, -1, -1, -1, -1], [-1, -1, -1, -1, -1], [4, 4, 4, -1, -1],
                                                 [-1, 4, -1, -1, -1], [4, -1, -1, -1, -1]]]], dtype=torch.float32)

    def get_edge_V1(self, x):  # 获取边缘
        x = x.squeeze(0)
        x = x.permute(1, 2, 0)
        x = x.cpu().numpy()
        plt.imshow(x)
        plt.show()
        # 高斯降噪
        src1 = cv2.GaussianBlur(x, (25, 25), 0, 0)
        plt.imshow(src1)
        plt.show()
        # 灰度处理
        # if src1.shape[2] == 3:
        #     src2 = cv2.cvtColor(src1, cv2.COLOR_BGR2GRAY)
        #     cv2.imshow('preg', src2)
        # 边缘检测
        src1 = src1.astype(np.uint8)
        lthrehlod = 50
        hthrehlod = 100
        src2 = cv2.Canny(src1, lthrehlod, hthrehlod)
        plt.imshow(src2)
        plt.show()
        return src2

    def get_line_V1(self, x):  # 各方向的线条
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
        conv_1 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)
        conv_1.weight = nn.Parameter(self.V1_kernel1, requires_grad=False)
        line_90 = conv_1(x)
        conv_2 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)
        conv_2.weight = nn.Parameter(self.V1_kernel2, requires_grad=False)
        line_60 = conv_2(x)
        conv_3 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)
        conv_3.weight = nn.Parameter(self.V1_kernel3, requires_grad=False)
        line_45 = conv_3(x)
        conv_4 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)
        conv_4.weight = nn.Parameter(self.V1_kernel4, requires_grad=False)
        line_30 = conv_4(x)
        conv_5 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)
        conv_5.weight = nn.Parameter(self.V1_kernel5, requires_grad=False)
        line_0 = conv_5(x)
        conv_6 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)
        conv_6.weight = nn.Parameter(self.V1_kernel6, requires_grad=False)
        line_30_ = conv_6(x)
        conv_7 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)
        conv_7.weight = nn.Parameter(self.V1_kernel7, requires_grad=False)
        line_45_ = conv_7(x)
        conv_8 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)
        conv_8.weight = nn.Parameter(self.V1_kernel8, requires_grad=False)
        line_60_ = conv_8(x)

        # large RF
        conv_L1 = nn.Conv2d(1, 1, (15, 15), stride=1, padding='same', bias=False)
        conv_L1.weight = nn.Parameter(self.V1_kernel1_15, requires_grad=False)
        line_L90 = conv_L1(x)
        conv_L2 = nn.Conv2d(1, 1, (15, 15), stride=1, padding='same', bias=False)
        conv_L2.weight = nn.Parameter(self.V1_kernel2_15, requires_grad=False)
        line_L60 = conv_L2(x)
        conv_L3 = nn.Conv2d(1, 1, (15, 15), stride=1, padding='same', bias=False)
        conv_L3.weight = nn.Parameter(self.V1_kernel3_15, requires_grad=False)
        line_L45 = conv_L3(x)
        conv_L4 = nn.Conv2d(1, 1, (15, 15), stride=1, padding='same', bias=False)
        conv_L4.weight = nn.Parameter(self.V1_kernel4_15, requires_grad=False)
        line_L30 = conv_L4(x)
        conv_L5 = nn.Conv2d(1, 1, (15, 15), stride=1, padding='same', bias=False)
        conv_L5.weight = nn.Parameter(self.V1_kernel5_15, requires_grad=False)
        line_L0 = conv_L5(x)
        conv_L6 = nn.Conv2d(1, 1, (15, 15), stride=1, padding='same', bias=False)
        conv_L6.weight = nn.Parameter(self.V1_kernel6_15, requires_grad=False)
        line_L30_ = conv_L6(x)
        conv_L7 = nn.Conv2d(1, 1, (15, 15), stride=1, padding='same', bias=False)
        conv_L7.weight = nn.Parameter(self.V1_kernel7_15, requires_grad=False)
        line_L45_ = conv_L7(x)
        conv_L8 = nn.Conv2d(1, 1, (15, 15), stride=1, padding='same', bias=False)
        conv_L8.weight = nn.Parameter(self.V1_kernel8_15, requires_grad=False)
        line_L60_ = conv_L8(x)

        conv_angle_1 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 1
        conv_angle_1.weight = nn.Parameter(self.V1_angle_kernel1, requires_grad=False)
        angle_1 = conv_angle_1(x)
        conv_angle_2 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 2
        conv_angle_2.weight = nn.Parameter(self.V1_angle_kernel2, requires_grad=False)
        angle_2 = conv_angle_2(x)
        conv_angle_3 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 3
        conv_angle_3.weight = nn.Parameter(self.V1_angle_kernel3, requires_grad=False)
        angle_3 = conv_angle_3(x)
        conv_angle_4 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 4
        conv_angle_4.weight = nn.Parameter(self.V1_angle_kernel4, requires_grad=False)
        angle_4 = conv_angle_4(x)
        conv_angle_5 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 5
        conv_angle_5.weight = nn.Parameter(self.V1_angle_kernel5, requires_grad=False)
        angle_5 = conv_angle_5(x)
        conv_angle_6 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 6
        conv_angle_6.weight = nn.Parameter(self.V1_angle_kernel6, requires_grad=False)
        angle_6 = conv_angle_6(x)
        conv_angle_7 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 7
        conv_angle_7.weight = nn.Parameter(self.V1_angle_kernel7, requires_grad=False)
        angle_7 = conv_angle_7(x)
        conv_angle_8 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 8
        conv_angle_8.weight = nn.Parameter(self.V1_angle_kernel8, requires_grad=False)
        angle_8 = conv_angle_8(x)
        conv_angle_9 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 9
        conv_angle_9.weight = nn.Parameter(self.V1_angle_kernel9, requires_grad=False)
        angle_9 = conv_angle_9(x)
        conv_angle_10 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 10
        conv_angle_10.weight = nn.Parameter(self.V1_angle_kernel10, requires_grad=False)
        angle_10 = conv_angle_10(x)
        conv_angle_11 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 11
        conv_angle_11.weight = nn.Parameter(self.V1_angle_kernel11, requires_grad=False)
        angle_11 = conv_angle_11(x)
        conv_angle_12 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 12
        conv_angle_12.weight = nn.Parameter(self.V1_angle_kernel12, requires_grad=False)
        angle_12 = conv_angle_12(x)
        conv_angle_13 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 13
        conv_angle_13.weight = nn.Parameter(self.V1_angle_kernel13, requires_grad=False)
        angle_13 = conv_angle_13(x)
        conv_angle_14 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 14
        conv_angle_14.weight = nn.Parameter(self.V1_angle_kernel14, requires_grad=False)
        angle_14 = conv_angle_14(x)
        conv_angle_15 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 15
        conv_angle_15.weight = nn.Parameter(self.V1_angle_kernel15, requires_grad=False)
        angle_15 = conv_angle_15(x)
        conv_angle_16 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 16
        conv_angle_16.weight = nn.Parameter(self.V1_angle_kernel16, requires_grad=False)
        angle_16 = conv_angle_16(x)
        conv_angle_17 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 17
        conv_angle_17.weight = nn.Parameter(self.V1_angle_kernel17, requires_grad=False)
        angle_17 = conv_angle_17(x)
        conv_angle_18 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 18
        conv_angle_18.weight = nn.Parameter(self.V1_angle_kernel18, requires_grad=False)
        angle_18 = conv_angle_18(x)
        conv_angle_19 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 19
        conv_angle_19.weight = nn.Parameter(self.V1_angle_kernel19, requires_grad=False)
        angle_19 = conv_angle_19(x)
        conv_angle_20 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 20
        conv_angle_20.weight = nn.Parameter(self.V1_angle_kernel20, requires_grad=False)
        angle_20 = conv_angle_20(x)
        conv_angle_21 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 21
        conv_angle_21.weight = nn.Parameter(self.V1_angle_kernel21, requires_grad=False)
        angle_21 = conv_angle_21(x)
        conv_angle_22 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 22
        conv_angle_22.weight = nn.Parameter(self.V1_angle_kernel22, requires_grad=False)
        angle_22 = conv_angle_22(x)
        conv_angle_23 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 23
        conv_angle_23.weight = nn.Parameter(self.V1_angle_kernel23, requires_grad=False)
        angle_23 = conv_angle_23(x)
        conv_angle_24 = nn.Conv2d(1, 1, (5, 5), stride=1, padding='same', bias=False)  # 24
        conv_angle_24.weight = nn.Parameter(self.V1_angle_kernel24, requires_grad=False)
        angle_24 = conv_angle_24(x)

        # 阈值处理
        result = torch.tensor([])
        line_90 = line_90.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_90.max() // 2
        line_90 = torch.where(line_90 > threshold, torch.ones_like(line_90), torch.zeros_like(line_90))
        line_90 = line_90.unsqueeze(0)
        result = torch.cat([result, line_90], dim=0)
        line_60 = line_60.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_60.max() // 2
        line_60 = torch.where(line_60 > threshold, torch.ones_like(line_60), torch.zeros_like(line_60))
        line_60 = line_60.unsqueeze(0)
        result = torch.cat([result, line_60], dim=0)
        line_45 = line_45.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_45.max() // 2
        line_45 = torch.where(line_45 > threshold, torch.ones_like(line_45), torch.zeros_like(line_45))
        line_45 = line_45.unsqueeze(0)
        result = torch.cat([result, line_45], dim=0)
        line_30 = line_30.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_30.max() // 2
        line_30 = torch.where(line_30 > threshold, torch.ones_like(line_30), torch.zeros_like(line_30))
        line_30 = line_30.unsqueeze(0)
        result = torch.cat([result, line_30], dim=0)
        line_0 = line_0.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_0.max() // 2
        line_0 = torch.where(line_0 > threshold, torch.ones_like(line_0), torch.zeros_like(line_0))
        line_0 = line_0.unsqueeze(0)
        result = torch.cat([result, line_0], dim=0)
        line_30_ = line_30_.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_30_.max() // 2
        line_30_ = torch.where(line_30_ > threshold, torch.ones_like(line_30_), torch.zeros_like(line_30_))
        line_30_ = line_30_.unsqueeze(0)
        result = torch.cat([result, line_30_], dim=0)
        line_45_ = line_45_.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_45_.max() // 2
        line_45_ = torch.where(line_45_ > threshold, torch.ones_like(line_45_), torch.zeros_like(line_45_))
        line_45_ = line_45_.unsqueeze(0)
        result = torch.cat([result, line_45_], dim=0)
        line_60_ = line_60_.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_60_.max() // 2
        line_60_ = torch.where(line_60_ > threshold, torch.ones_like(line_60_), torch.zeros_like(line_60_))
        line_60_ = line_60_.unsqueeze(0)
        result = torch.cat([result, line_60_], dim=0)

        resultL = torch.tensor([])  # todo：阈值如何选择？
        line_L90 = line_L90.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_90.max() // 2
        line_L90 = torch.where(line_L90 > threshold, torch.ones_like(line_L90), torch.zeros_like(line_L90))
        line_L90 = line_L90.unsqueeze(0)
        resultL = torch.cat([resultL, line_L90], dim=0)
        line_L60 = line_L60.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_60.max() // 2
        line_L60 = torch.where(line_L60 > threshold, torch.ones_like(line_L60), torch.zeros_like(line_L60))
        line_L60 = line_L60.unsqueeze(0)
        resultL = torch.cat([resultL, line_L60], dim=0)
        line_L45 = line_L45.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_45.max() // 2
        line_L45 = torch.where(line_L45 > threshold, torch.ones_like(line_L45), torch.zeros_like(line_L45))
        line_L45 = line_L45.unsqueeze(0)
        resultL = torch.cat([resultL, line_L45], dim=0)
        line_L30 = line_L30.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_30.max() // 2
        line_L30 = torch.where(line_L30 > threshold, torch.ones_like(line_L30), torch.zeros_like(line_L30))
        line_L30 = line_L30.unsqueeze(0)
        resultL = torch.cat([resultL, line_L30], dim=0)
        line_L0 = line_L0.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_0.max() // 2
        line_L0 = torch.where(line_L0 > threshold, torch.ones_like(line_L0), torch.zeros_like(line_L0))
        line_L0 = line_L0.unsqueeze(0)
        resultL = torch.cat([resultL, line_L0], dim=0)
        line_L30_ = line_L30_.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_30_.max() // 2
        line_L30_ = torch.where(line_L30_ > threshold, torch.ones_like(line_L30_), torch.zeros_like(line_L30_))
        line_L30_ = line_L30_.unsqueeze(0)
        resultL = torch.cat([resultL, line_L30_], dim=0)
        line_L45_ = line_L45_.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_45_.max() // 2
        line_L45_ = torch.where(line_L45_ > threshold, torch.ones_like(line_L45_), torch.zeros_like(line_L45_))
        line_L45_ = line_L45_.unsqueeze(0)
        resultL = torch.cat([resultL, line_L45_], dim=0)
        line_L60_ = line_L60_.squeeze(0).squeeze(0)
        threshold = 0  # 12 * 255.0  # line_60_.max() // 2
        line_L60_ = torch.where(line_L60_ > threshold, torch.ones_like(line_L60_), torch.zeros_like(line_L60_))
        line_L60_ = line_L60_.unsqueeze(0)
        resultL = torch.cat([resultL, line_L60_], dim=0)

        result_angle = torch.tensor([])
        angle_1 = angle_1.squeeze(0).squeeze(0)  # 1
        threshold = 12 * 255.0
        angle_1 = torch.where(angle_1 > threshold, torch.ones_like(angle_1), torch.zeros_like(angle_1))
        angle_1 = angle_1.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_1], dim=0)
        angle_2 = angle_2.squeeze(0).squeeze(0)  # 2
        threshold = 12 * 255.0
        angle_2 = torch.where(angle_2 > threshold, torch.ones_like(angle_2), torch.zeros_like(angle_2))
        angle_2 = angle_2.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_2], dim=0)
        angle_3 = angle_3.squeeze(0).squeeze(0)  # 3
        threshold = 12 * 255.0
        angle_3 = torch.where(angle_3 > threshold, torch.ones_like(angle_3), torch.zeros_like(angle_3))
        angle_3 = angle_3.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_3], dim=0)
        angle_4 = angle_4.squeeze(0).squeeze(0)  # 4
        threshold = 12 * 255.0
        angle_4 = torch.where(angle_4 > threshold, torch.ones_like(angle_4), torch.zeros_like(angle_4))
        angle_4 = angle_4.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_4], dim=0)
        angle_5 = angle_5.squeeze(0).squeeze(0)  # 5
        threshold = 12 * 255.0
        angle_5 = torch.where(angle_5 > threshold, torch.ones_like(angle_5), torch.zeros_like(angle_5))
        angle_5 = angle_5.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_5], dim=0)
        angle_6 = angle_6.squeeze(0).squeeze(0)  # 6
        threshold = 12 * 255.0
        angle_6 = torch.where(angle_6 > threshold, torch.ones_like(angle_6), torch.zeros_like(angle_6))
        angle_6 = angle_6.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_6], dim=0)
        angle_7 = angle_7.squeeze(0).squeeze(0)  # 7
        threshold = 12 * 255.0
        angle_7 = torch.where(angle_7 > threshold, torch.ones_like(angle_7), torch.zeros_like(angle_7))
        angle_7 = angle_7.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_7], dim=0)
        angle_8 = angle_8.squeeze(0).squeeze(0)  # 8
        threshold = 12 * 255.0
        angle_8 = torch.where(angle_8 > threshold, torch.ones_like(angle_8), torch.zeros_like(angle_8))
        angle_8 = angle_8.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_8], dim=0)
        angle_9 = angle_9.squeeze(0).squeeze(0)  # 9
        threshold = 12 * 255.0
        angle_9 = torch.where(angle_9 > threshold, torch.ones_like(angle_9), torch.zeros_like(angle_9))
        angle_9 = angle_9.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_9], dim=0)
        angle_10 = angle_10.squeeze(0).squeeze(0)  # 10
        threshold = 12 * 255.0
        angle_10 = torch.where(angle_10 > threshold, torch.ones_like(angle_10), torch.zeros_like(angle_10))
        angle_10 = angle_10.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_10], dim=0)
        angle_11 = angle_11.squeeze(0).squeeze(0)  # 11
        threshold = 12 * 255.0
        angle_11 = torch.where(angle_11 > threshold, torch.ones_like(angle_11), torch.zeros_like(angle_11))
        angle_11 = angle_11.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_11], dim=0)
        angle_12 = angle_12.squeeze(0).squeeze(0)  # 12
        threshold = 12 * 255.0
        angle_12 = torch.where(angle_12 > threshold, torch.ones_like(angle_12), torch.zeros_like(angle_12))
        angle_12 = angle_12.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_12], dim=0)
        angle_13 = angle_13.squeeze(0).squeeze(0)  # 13
        threshold = 12 * 255.0
        angle_13 = torch.where(angle_13 > threshold, torch.ones_like(angle_13), torch.zeros_like(angle_13))
        angle_13 = angle_13.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_13], dim=0)
        angle_14 = angle_14.squeeze(0).squeeze(0)  # 14
        threshold = 12 * 255.0
        angle_14 = torch.where(angle_14 > threshold, torch.ones_like(angle_14), torch.zeros_like(angle_14))
        angle_14 = angle_14.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_14], dim=0)
        angle_15 = angle_15.squeeze(0).squeeze(0)  # 15
        threshold = 12 * 255.0
        angle_15 = torch.where(angle_15 > threshold, torch.ones_like(angle_15), torch.zeros_like(angle_15))
        angle_15 = angle_15.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_15], dim=0)
        angle_16 = angle_16.squeeze(0).squeeze(0)  # 16
        threshold = 12 * 255.0
        angle_16 = torch.where(angle_16 > threshold, torch.ones_like(angle_16), torch.zeros_like(angle_16))
        angle_16 = angle_16.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_16], dim=0)
        angle_17 = angle_17.squeeze(0).squeeze(0)  # 17
        threshold = 12 * 255.0
        angle_17 = torch.where(angle_17 > threshold, torch.ones_like(angle_17), torch.zeros_like(angle_17))
        angle_17 = angle_17.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_17], dim=0)
        angle_18 = angle_18.squeeze(0).squeeze(0)  # 18
        threshold = 12 * 255.0
        angle_18 = torch.where(angle_18 > threshold, torch.ones_like(angle_18), torch.zeros_like(angle_18))
        angle_18 = angle_18.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_18], dim=0)
        angle_19 = angle_19.squeeze(0).squeeze(0)  # 19
        threshold = 12 * 255.0
        angle_19 = torch.where(angle_19 > threshold, torch.ones_like(angle_19), torch.zeros_like(angle_19))
        angle_19 = angle_19.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_19], dim=0)
        angle_20 = angle_20.squeeze(0).squeeze(0)  # 20
        threshold = 12 * 255.0
        angle_20 = torch.where(angle_20 > threshold, torch.ones_like(angle_20), torch.zeros_like(angle_20))
        angle_20 = angle_20.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_20], dim=0)
        angle_21 = angle_21.squeeze(0).squeeze(0)  # 21
        threshold = 12 * 255.0
        angle_21 = torch.where(angle_21 > threshold, torch.ones_like(angle_21), torch.zeros_like(angle_21))
        angle_21 = angle_21.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_21], dim=0)
        angle_22 = angle_22.squeeze(0).squeeze(0)  # 22
        threshold = 12 * 255.0
        angle_22 = torch.where(angle_22 > threshold, torch.ones_like(angle_22), torch.zeros_like(angle_22))
        angle_22 = angle_22.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_22], dim=0)
        angle_23 = angle_23.squeeze(0).squeeze(0)  # 23
        threshold = 12 * 255.0
        angle_23 = torch.where(angle_23 > threshold, torch.ones_like(angle_23), torch.zeros_like(angle_23))
        angle_23 = angle_23.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_23], dim=0)
        angle_24 = angle_24.squeeze(0).squeeze(0)  # 24
        threshold = 12 * 255.0
        angle_24 = torch.where(angle_24 > threshold, torch.ones_like(angle_24), torch.zeros_like(angle_24))
        angle_24 = angle_24.unsqueeze(0)
        result_angle = torch.cat([result_angle, angle_24], dim=0)
        # plt.imshow(line_30)
        # plt.show()
        return result, result_angle, resultL

    def get_curvature(self, lines):  # 得到曲率

        ...

    def get_center(self):  # 求特征中心
        ...

    def feature_alignment(self):  # 特征对齐
        ...

    def feature_weight(self):  # 求每个特征权重
        ...

    def feature_combination(self):  # 取9个位置的特征组合成语义
        ...

    def get_feature_code(self):  # 求对应特征的编码
        ...

    def Retina2V1_handle(self, x):  # 特征提取主流程
        edge = self.get_edge_V1(x)  # 得到整体边缘
        lines_S, angles, lines_L = self.get_line_V1(edge)  # 分解为8个方向的直线


class ResBlk(nn.Module):
    expansion = 1

    def __init__(self, ch_in, ch_out, stride):
        super(ResBlk, self).__init__()

        self.conv1 = nn.Conv2d(ch_in, ch_out, kernel_size=3, stride=stride, padding=1)
        # self.bn1 = nn.BatchNorm2d(ch_out)
        self.conv2 = nn.Conv2d(ch_out, ch_out, kernel_size=3, stride=1, padding=1)
        # self.bn2 = nn.BatchNorm2d(ch_out)

        self.extra = nn.Sequential()
        if ch_in != ch_out:
            self.extra = nn.Sequential(
                nn.Conv2d(ch_in, ch_out, kernel_size=1, stride=stride),
                # nn.BatchNorm2d(ch_out)
            )

    def forward(self, x):
        # out = F.relu(self.bn1(self.conv1(x)))
        out = F.relu(self.conv1(x))
        # out = self.bn2(self.conv2(out))
        out = self.conv2(out)

        out = self.extra(x) + out
        out = F.relu(out)

        return out


class OpticNerve_Feature_invariance_ResNet_(nn.Module):  # 原本的ResNet18
    def __init__(self, block=ResBlk, num_blocks=[2, 2, 2, 2], num_classes=10):
        super(OpticNerve_Feature_invariance_ResNet_, self).__init__()
        self.in_planes = 64

        # 初始卷积层
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # self.bn1 = nn.BatchNorm2d(64)
        # 四个残差层
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        # 特征降级层
        self.layer5 = nn.Sequential(
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1),
            nn.ReLU(),
        )
        # 全连接层
        self.linear = nn.Linear(512 * block.expansion, num_classes)

    # 创建一个残差层
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        # out = F.avg_pool2d(out, 4)
        out_obj = self.layer5(out)
        out_ = F.adaptive_avg_pool2d(out_obj, [1, 1])
        out_ = out_.view(out.size(0), -1)
        out_ = self.linear(out_)
        return out_, out, out_obj


class OpticNerve_Feature_invariance_ResNet_freeze(nn.Module):  # 缩小的ResNet
    def __init__(self, block=ResBlk, num_blocks=[3, 4, 6, 3], num_classes=10):  # 18->2222 34->3463
        super(OpticNerve_Feature_invariance_ResNet_freeze, self).__init__()
        self.in_planes = 8

        # 初始卷积层
        self.conv1 = nn.Conv2d(1, 8, kernel_size=7, stride=2, padding=3, bias=False)
        # self.bn1 = nn.BatchNorm2d(64)
        # 四个残差层
        self.layer1 = self._make_layer(block, 8, num_blocks[0], stride=1)  # 4conv
        self.layer2 = self._make_layer(block, 16, num_blocks[1], stride=2)  # 4
        self.layer3 = self._make_layer(block, 32, num_blocks[2], stride=2)  # 4
        self.layer4 = self._make_layer(block, 64, num_blocks[3], stride=2)  # 4
        # 全连接层
        self.linear = nn.Linear(64 * block.expansion, num_classes)

    # 创建一个残差层
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.conv1(x))
        out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)  # out_size:56
        out_1 = self.layer1(out)  # out_size:56
        out_2 = self.layer2(out_1)  # out_size:28
        out_3 = self.layer3(out_2)  # out_size:14
        out_4 = self.layer4(out_3)  # out_size:7
        # out = F.avg_pool2d(out, 4)
        out_ = F.adaptive_avg_pool2d(out_4, [1, 1])
        out_ = out_.view(out_.size(0), -1)
        out_ = self.linear(out_)
        return out_, out_2, out_4


class OpticNerve_Feature_invariance_ResNet_1(nn.Module):  # 缩小的ResNet
    def __init__(self, block=ResBlk, num_blocks=[6, 6, 3, 6], num_classes=10):  # 18->2222 34->3463
        super(OpticNerve_Feature_invariance_ResNet_1, self).__init__()
        self.in_planes = 64

        # 初始卷积层
        # self.conv1 = nn.Conv2d(1, 128, kernel_size=7, stride=2, padding=3, bias=False)  # 改
        self.conv1 = nn.Conv2d(1, 64, kernel_size=3, stride=1, padding=1, bias=False)  # 改
        # self.bn1 = nn.BatchNorm2d(64)
        # 四个残差层
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)  # 4conv
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)  # 4
        self.layer3 = self._make_layer(block, 64, num_blocks[1], stride=2)  # 4
        self.layer4 = self._make_layer(block, 16, num_blocks[1], stride=2)  # 4

        # 全连接层
        # self.linear = nn.Linear(64 * block.expansion, num_classes)

    # 创建一个残差层
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.conv1(x))  # 112
        # out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)  # out_size:56
        out = self.layer1(out)  # out_size:112
        out = self.layer2(out)  # out_size:56
        out = self.layer3(out)  # out_size:28
        out = self.layer4(out)  # out_size:28
        return out


import torch
import torch.nn as nn
import torch.nn.functional as F
from torchsummary import summary


class DenseLayer(nn.Module):
    """Basic unit of DenseBlock (DenseLayer) """

    def __init__(self, input_c, growth_rate, bn_size, drop_rate):
        super(DenseLayer, self).__init__()

        # self.ln1 = nn.LayerNorm([input_c, 112, 112])
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(input_c, bn_size * growth_rate,
                               kernel_size=1, stride=1, bias=False)

        self.ln2 = nn.LayerNorm([bn_size * growth_rate, 224, 224])
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate,
                               kernel_size=3, stride=1, padding=1, bias=False)
        self.drop_rate = drop_rate

    def forward(self, inputs):
        # 1×1卷积 bottleneck瓶颈层
        # output = self.ln1(inputs)
        output = inputs
        # output = self.relu1(output)
        output = self.conv1(output)
        # 3×3卷积
        # output = self.ln2(output)
        output = self.relu2(output)
        output = self.conv2(output)

        if self.drop_rate > 0:
            output = F.dropout(output, p=self.drop_rate)
        return output


class DenseBlock(nn.ModuleDict):
    def __init__(self, num_layers, input_c, bn_size, growth_rate, drop_rate):
        super(DenseBlock, self).__init__()
        for i in range(num_layers):
            layer = DenseLayer(input_c + i * growth_rate,
                               growth_rate=growth_rate,
                               bn_size=bn_size,
                               drop_rate=drop_rate)
            self.add_module("denselayer%d" % (i + 1), layer)

    def forward(self, init_features):
        features = [init_features]
        for name, layer in self.items():
            concat_features = torch.cat(features, 1)
            # 当前DenseLayer的输出特征
            new_features = layer(concat_features)
            # 收集所有DenseLayer的输出特征
            features.append(new_features)
        return torch.cat(features, 1)


class Transition(nn.Module):
    def __init__(self, input_c, output_c):
        super(Transition, self).__init__()
        # self.ln = nn.LayerNorm([input_c, 224, 224])
        self.relu = nn.ReLU(inplace=True)
        # 1×1卷积
        self.conv = nn.Conv2d(input_c, output_c,
                              kernel_size=1, stride=1, bias=False)
        # 2×2池化
        self.pool = nn.AvgPool2d(2, stride=2)

    def forward(self, input):
        # output = self.ln(input)
        output = input
        output = self.relu(output)
        output = self.conv(output)
        output = self.pool(output)
        return output


class OpticNerve_Feature_invariance_DenseNet_1(nn.Module):
    def __init__(self, growth_rate=32, block_config=(6, 12, 24, 16), num_init_features=64, bn_size=4,
                 compression_rate=0.5, drop_rate=0, num_classes=1000):
        super(OpticNerve_Feature_invariance_DenseNet_1, self).__init__()

        # 前部 conv+-bn+relu+pool
        self.features = nn.Sequential(
            # 第一层
            nn.Conv2d(1, num_init_features, kernel_size=3, stride=1, padding=1, bias=False),
            nn.LayerNorm([num_init_features, 224, 224]),
            nn.ReLU(inplace=True),
            # 第二层
            # nn.MaxPool2d(3, stride=2, padding=1)
        )

        # 中部 DenseBlock
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = DenseBlock(num_layers=num_layers,
                               input_c=num_features,
                               bn_size=bn_size,
                               growth_rate=growth_rate,
                               drop_rate=drop_rate)
            # 新增DenseBlock
            self.features.add_module("denseblock%d" % (i + 1), block)
            # 更新通道数
            num_features = num_features + num_layers * growth_rate

            # 除去最后一层DenseBlock不需要加Transition来连接两个相邻的DenseBlock
            if i != len(block_config) - 1:
                transition = Transition(input_c=num_features, output_c=int(num_features * compression_rate))
                # 添加Transition
                self.features.add_module("transition%d" % (i + 1), transition)
                # 更新通道数
                num_features = int(num_features * compression_rate)

        self.conv_trans = nn.Sequential(
            # 第一层
            nn.Conv2d(224, 64, kernel_size=3, stride=1, padding=1, bias=False),
            nn.LayerNorm([num_init_features, 28, 28]),
            nn.ReLU(inplace=True),
        )

        # 后部 bn+ReLU
        # self.tail = nn.Sequential(
        #     # nn.BatchNorm2d(num_features),
        #     nn.ReLU(inplace=True)
        # )

        # 分类器 classification
        # self.classifier = nn.Linear(num_features, num_classes)

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        features = self.features(x)
        out = self.conv_trans(features)
        # tail_output = self.tail(features)
        # 平均池化
        # out = F.adaptive_avg_pool2d(tail_output, (1, 1))
        # out = torch.flatten(out, 1)
        # out = self.classifier(out)
        return out


def densenet_1(**kwargs):
    return OpticNerve_Feature_invariance_DenseNet_1(growth_rate=32,
                                                    block_config=(6, 12, 2, 2),  # 2, 2
                                                    num_init_features=64,
                                                    bn_size=1,
                                                    compression_rate=0.5,
                                                    **kwargs)


class OpticNerve_Feature_invariance_UNet_1(nn.Module):  # 原本UNet
    def __init__(self, n_channels=1, n_classes=10, bilinear=True):
        super(OpticNerve_Feature_invariance_UNet_1, self).__init__()

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv_(n_channels, 64)
        self.down1 = DoubleConv_(64, 128)
        self.down2 = DoubleConv_(128, 256)
        self.down3 = DoubleConv_(256, 512)
        # factor = 2 if bilinear else 1
        self.down4 = DoubleConv_(512, 512)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=3, stride=1, padding=1)
        self.up2 = nn.ConvTranspose2d(768, 128, kernel_size=3, stride=1, padding=1)
        self.up3 = nn.ConvTranspose2d(256, 64, kernel_size=3, stride=1, padding=1)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=3, stride=1, padding=1)
        self.proj = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),  # 得到最终64个特征
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, 1, 1),
            nn.ReLU(),
        )

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(torch.cat([x5, x4], dim=1))
        x = self.up2(torch.cat([x, x3], dim=1))
        x = self.up3(torch.cat([x, x2], dim=1))
        x = self.up4(torch.cat([x, x1], dim=1))
        fea_proj = self.proj(x)
        # logits = self.outc(fea_proj)
        return fea_proj


class MultiHeadAttention(nn.Module):  # 采用注意力机制的v2设计
    def __init__(self, emb_size=62720, num_heads=16, dropout=0):
        super(MultiHeadAttention, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.qkv = nn.Linear(emb_size, emb_size * 3)  # 将输入a1234...映射为qkv1234...,一个patch是16*16*3个像素信息
        self.att_drop = nn.Dropout(dropout)  # 以dropout的概率将元素置为0
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x):
        if len(x.shape) == 2:
            x = x.unsqueeze(0)
        qkv = self.qkv(x)  # QKV矩阵，x:(b,n,16*16*3)->qkv:(b,n,16*16*3*3)->(b,n,8*96*3)
        qkv = rearrange(qkv, 'b n (h d qkv) -> (qkv) b h n d', h=self.num_heads,  # (1，197，8*96*3)->(3,1,8,197,96)
                        qkv=3)  # qkv在前面便于下一步分开它们，n为信息编码长度,d应该是2304分成qkv三份，随后分成head8份后的剩余数而已
        q, k, v = qkv[0], qkv[1], qkv[2]  # (b,h,n,d) h在前因为h是仅次于b的不相关计算划分
        energy = torch.einsum('bhqd, bhkd -> bhqk', q, k)  # 爱因斯坦求和约定表示的q*kT

        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy, dim=-1) / scaling  # todo
        # att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)  # ?
        out = torch.einsum('bhal, bhlv -> bhav', att, v)  # att*v得到最终结果
        out = rearrange(out, 'b h n d -> b n (h d)')
        out = self.projection(out)  # FC
        return out


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super(ResidualAdd, self).__init__()
        self.fn = fn

    def forward(self, x, **kwargs):
        res = x
        x = self.fn(x, **kwargs)  # 应该就是残差结构跳过的函数
        x = x + res
        return x


class cnn_head(nn.Module):
    def __init__(self):
        super(cnn_head, self).__init__()
        c = 256
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, c, 3, 1, 1),
            nn.ReLU()
        )
        self.res1 = ResidualAdd(
            nn.Sequential(
                nn.LayerNorm([c, 224, 224]),
                nn.Conv2d(c, c, 3, 1, 1),
                nn.ReLU(),
                # nn.Conv2d(c, c, 3, 1, 1),
                # nn.ReLU(),
            )
        )
        self.pool1 = nn.MaxPool2d(2)
        self.res2 = ResidualAdd(
            nn.Sequential(
                nn.LayerNorm([c, 112, 112]),
                nn.Conv2d(c, c, 3, 1, 1),
                nn.ReLU(),
                # nn.Conv2d(c, c, 3, 1, 1),
                # nn.ReLU(),
            )
        )
        self.pool2 = nn.MaxPool2d(2)
        self.res3 = ResidualAdd(
            nn.Sequential(
                # nn.LayerNorm([c, 56, 56]),
                nn.Conv2d(c, c, 3, 1, 1),
                nn.ReLU(),
                # nn.Conv2d(c, c, 3, 1, 1),
                # nn.ReLU(),
            )
        )
        self.pool3 = nn.MaxPool2d(2)
        self.conv2 = nn.Sequential(
            nn.Conv2d(c, 64, 3, 1, 1),
            nn.ReLU()
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.res1(x)
        x = self.pool1(x)
        x = self.res2(x)
        x = self.pool2(x)
        x = self.res3(x)
        x = self.pool3(x)
        out = self.conv2(x)
        return out


class cnn_channel_trans(nn.Module):
    def __init__(self):
        super(cnn_channel_trans, self).__init__()
        c = 256
        self.conv1 = nn.Sequential(
            nn.Conv2d(80, c, 3, 1, 1),
            nn.ReLU()
        )
        self.res1 = ResidualAdd(
            nn.Sequential(
                nn.Conv2d(c, c, 3, 1, 1),
                nn.ReLU(),
                # nn.Conv2d(c, c, 3, 1, 1),
                # nn.ReLU(),
            )
        )
        self.pool1 = nn.MaxPool2d(2)
        self.res2 = ResidualAdd(
            nn.Sequential(
                nn.LayerNorm([c, 14, 14]),
                nn.Conv2d(c, c, 3, 1, 1),
                nn.ReLU(),
                # nn.Conv2d(c, c, 3, 1, 1),
                # nn.ReLU(),
            )
        )
        self.pool2 = nn.MaxPool2d(2)
        self.res3 = ResidualAdd(
            nn.Sequential(
                # nn.LayerNorm([c, 7, 7]),
                nn.Conv2d(c, c, 3, 1, 1),
                nn.ReLU(),
            )
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(c, 64, 3, 1, 1),
            nn.ReLU(),
        )

    def forward(self, x):
        x = x.reshape((1, 80, 28, 28))
        x = self.conv1(x)
        x1 = self.res1(x)
        x1 = self.pool1(x1)
        x2 = self.res2(x1)
        x2 = self.pool2(x2)
        x3 = self.res3(x2)
        out = self.conv2(x3)
        return out


class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size=62720, drop_p=0., forward_expansion=4, forward_drop_p=0., **kwargs):
        super(TransformerEncoderBlock, self).__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, **kwargs),
                nn.Dropout(drop_p)
            )),
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth=12, **kwargs):
        super(TransformerEncoder, self).__init__(*[TransformerEncoderBlock(**kwargs) for _ in range(depth)])


class FeatureHeader(nn.Sequential):
    def __init__(self):
        super(FeatureHeader, self).__init__(
            cnn_head()
        )


class ChannelT(nn.Sequential):
    def __init__(self):
        super(ChannelT, self).__init__(
            cnn_channel_trans()
        )


class OpticNerve_Feature_invariance_attention_2(nn.Module):
    def __init__(self, in_channel=3, patch_size=16, emb_size=28 * 28, img_size=224, depth=32, n_class=1000, **kwargs):
        super(OpticNerve_Feature_invariance_attention_2, self).__init__(
            # FeatureHeader(),
            # TransformerEncoder(depth, emb_size=emb_size, **kwargs),
            # ChannelT()
        )
        self.head = cnn_head()
        self.transformer = TransformerEncoder(depth, emb_size=emb_size, **kwargs)
        self.trans = cnn_channel_trans()

    def forward(self, x, x_v1):
        x_ = self.head(x)  # 将图像处理成和x_v1相同的形式
        x_v2_input = torch.cat([x_v1, x_], dim=1)  # 合并
        x_v2_input = x_v2_input.reshape((-1, 28 * 28))
        out_att = self.transformer(x_v2_input)
        out = self.trans(out_att)
        return out


class OpticNerve_Feature_invariance_ResNet_2(nn.Module):  # 缩小的ResNet
    def __init__(self, block=ResBlk, num_blocks=[3, 3, 3, 3], num_classes=10):  # 18->2222 34->3463
        super(OpticNerve_Feature_invariance_ResNet_2, self).__init__()
        self.in_planes = 16

        # 初始卷积层
        self.conv1 = nn.Conv2d(16, 16, kernel_size=3, stride=1, padding=1, bias=False)
        # self.bn1 = nn.BatchNorm2d(64)
        # 四个残差层
        self.layer1 = self._make_layer(block, 16, num_blocks[0], stride=1)  # 4conv
        self.layer2 = self._make_layer(block, 32, num_blocks[1], stride=2)  # 4
        self.layer3 = self._make_layer(block, 64, num_blocks[2], stride=2)  # 4

        # 全连接层
        # self.linear = nn.Linear(64 * block.expansion, num_classes)

    # 创建一个残差层
    def _make_layer(self, block, planes, num_blocks, stride):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride in strides:
            layers.append(block(self.in_planes, planes, stride))
            self.in_planes = planes * block.expansion
        return nn.Sequential(*layers)

    def forward(self, x):
        out = F.relu(self.conv1(x))
        # out = F.max_pool2d(out, kernel_size=3, stride=2, padding=1)  # out_size:56
        out = self.layer1(out)  # out_size:
        out = self.layer2(out)  # out_size:
        out = self.layer3(out)
        # out_ = F.adaptive_avg_pool2d(out, [1, 1])
        # out_ = out_.view(out.size(0), -1)
        # out_ = self.linear(out_)
        return out


class DoubleConv(nn.Module):
    """(convolution => [BN] => ReLU) * 2"""

    def __init__(self, in_channels, out_channels):
        super(DoubleConv, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            # nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)


class OpticNerve_Feature_invariance_UNet(nn.Module):  # 原本UNet
    def __init__(self, n_channels=64, n_classes=10, bilinear=True):
        super(OpticNerve_Feature_invariance_UNet, self).__init__()

        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = DoubleConv_(n_channels, 64)
        self.down1 = DoubleConv_(64, 128)
        self.down2 = DoubleConv_(128, 256)
        self.down3 = DoubleConv_(256, 512)
        # factor = 2 if bilinear else 1
        self.down4 = DoubleConv_(512, 512)
        self.up1 = nn.ConvTranspose2d(1024, 512, kernel_size=2, stride=2)
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.up3 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.up4 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.proj = nn.Conv2d(64, 64, kernel_size=1)  # 得到最终64个特征
        self.outc = nn.Conv2d(64, n_classes, kernel_size=1)

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(torch.cat([x5, x4], dim=1))
        x = self.up2(torch.cat([x, x3], dim=1))
        x = self.up3(torch.cat([x, x2], dim=1))
        x = self.up4(torch.cat([x, x1], dim=1))
        fea_proj = self.proj(x)
        logits = self.outc(fea_proj)
        return logits, fea_proj


class DoubleConv_(nn.Module):
    def __init__(self, in_ch, out_ch):
        super(DoubleConv_, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            # nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            # nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, input):
        return self.conv(input)


class OpticNerve_Feature_invariance_UNet_(nn.Module):
    def __init__(self, in_ch=64, out_ch=10):
        super(OpticNerve_Feature_invariance_UNet_, self).__init__()

        self.conv1 = DoubleConv(in_ch, 64)
        # self.pool1 = nn.MaxPool2d(2)
        self.conv2 = DoubleConv(64, 128)
        # self.pool2 = nn.MaxPool2d(2)
        self.conv3 = DoubleConv(128, 256)
        # self.pool3 = nn.MaxPool2d(2)
        self.conv4 = DoubleConv(256, 512)
        # self.pool4 = nn.MaxPool2d(2)
        self.conv5 = DoubleConv(512, 1024)
        self.up6 = nn.ConvTranspose2d(1024, 512, 2, stride=2)
        self.conv6 = DoubleConv(1024, 512)
        self.up7 = nn.ConvTranspose2d(512, 256, 2, stride=2)
        self.conv7 = DoubleConv(512, 256)
        self.up8 = nn.ConvTranspose2d(256, 128, 2, stride=2)
        self.conv8 = DoubleConv(256, 128)
        self.up9 = nn.ConvTranspose2d(128, 64, 2, stride=2)
        self.conv9 = DoubleConv(128, 64)
        self.conv10 = nn.Conv2d(64, out_ch, 1)

    def forward(self, x):
        c1 = self.conv1(x)
        # p1 = self.pool1(c1)
        c2 = self.conv2(c1)
        # p2 = self.pool2(c2)
        c3 = self.conv3(c2)
        # p3 = self.pool3(c3)
        c4 = self.conv4(c3)
        # p4 = self.pool4(c4)
        c5 = self.conv5(c4)
        up_6 = self.up6(c5)
        merge6 = torch.cat([up_6, c4], dim=1)
        c6 = self.conv6(merge6)
        up_7 = self.up7(c6)
        merge7 = torch.cat([up_7, c3], dim=1)
        c7 = self.conv7(merge7)
        up_8 = self.up8(c7)
        merge8 = torch.cat([up_8, c2], dim=1)
        c8 = self.conv8(merge8)
        up_9 = self.up9(c8)
        merge9 = torch.cat([up_9, c1], dim=1)
        c9 = self.conv9(merge9)
        c10 = self.conv10(c9)
        out = nn.Sigmoid()(c10)
        return out, c9


class Conv1(nn.Module):
    def __init__(self):
        super(Conv1, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 256, 3, 1),
            nn.ReLU(),
            nn.Conv2d(256, 8, 3, 1),
            nn.ReLU()
        )

    def forward(self, x):
        out = self.conv(x)
        return out


class Conv2(nn.Module):
    def __init__(self):
        super(Conv2, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(8 * 49, 96, 3, 1),
            nn.ReLU(),
            nn.Conv2d(96, 256, 3, 1),  # 中间层要不要？
            nn.ReLU(),
            nn.Conv2d(256, 1, 3, 1),
            nn.ReLU()
        )

    def forward(self, x):
        out = self.conv(x)
        return out


class Conv3(nn.Module):
    def __init__(self):
        super(Conv3, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 96, 11, 4, 2),  #
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(96, 256, 5, 1, 2),
            nn.ReLU(),
            # nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(256, 1, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )

    def forward(self, x):
        out = self.conv(x)
        return out


class Conv3_5(nn.Module):
    def __init__(self):
        super(Conv3_5, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 96, 7, 1, 1),  # 96
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(96, 256, 3, 1, 1),  # 256
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(256, 512, 3, 1, 1),  # 512
            nn.ReLU(),
            nn.Conv2d(512, 512, 3, 1, 1),  # 512
            nn.ReLU(),
            nn.Conv2d(512, 1, 3, 1, 1),  # 1
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x):
        out = self.conv(x)
        return out


class Conv4(nn.Module):
    def __init__(self):
        super(Conv4, self).__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 8, 5, 1),  #
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(8, 8, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(8, 1, 9, 1),
            nn.ReLU()
        )

    def forward(self, x):
        out = self.conv(x)
        return out


class OpticNerve_Eye_Movement_Mask(nn.Module):
    def __init__(self):
        super(OpticNerve_Eye_Movement_Mask, self).__init__()
        self.conv_list = nn.ModuleList()
        self.conv_list2 = nn.ModuleList()
        # self.conv_list = []
        # self.conv_list2 = []

        for i in range(49 * 9):
            self.conv1 = Conv1()
            self.conv_list.append(self.conv1)
        for i in range(9):
            self.conv2 = Conv2()
            self.conv_list2.append(self.conv2)
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(9 * 18 * 18, 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, 10)
        )

    def PicSplit(self, x, major_size=112, nm=False, k=0, stride=1):
        if nm == False:
            major_area = torch.tensor([]).cuda()
            for i in range(3):
                for j in range(3):
                    tmp = x[:, :, i * major_size // 2:i * major_size // 2 + major_size,
                          j * major_size // 2:j * major_size // 2 + major_size]
                    major_area = torch.cat([major_area, tmp], dim=1)  # todo:检查维度
        else:
            stride = stride
            ssize = major_size // stride + 1
            i = k // ssize
            j = k % ssize
            major_area = torch.tensor([]).cuda()
            tmp = x[:, :, i * stride:i * stride + major_size, j * stride:j * stride + major_size]
            for ii in range(9):
                major_area = torch.cat([major_area, tmp], dim=1)
        return major_area

    def MinSplit(self, x, mini_size=28):
        mini_area = torch.tensor([]).cuda()
        for k in range(9):
            for i in range(7):
                for j in range(7):
                    xk = x[:, k, :, :]
                    tmp = xk[:, i * mini_size // 2:i * mini_size // 2 + mini_size,
                          j * mini_size // 2:j * mini_size // 2 + mini_size]
                    mini_area = torch.cat([mini_area, tmp], dim=0)  # todo:检查维度
        return mini_area

    def minarea_conv(self, x):
        mini_fmap = torch.tensor([]).cuda()
        # print('conv_list:', self.conv_list[0])
        for k in range(len(x)):  # 49*9
            xk = x[k].unsqueeze(0).unsqueeze(0)
            conv1k = self.conv_list[k].cuda()
            # if k == 0:
            #     print('2===================================')
            #     weights = conv1k.state_dict()
            #     for name, param in weights.items():
            #         print(f'Layer: {name} | Weights: {param.data}')
            yk = conv1k(xk)
            # if k == 0:
            #     print('yk:', yk)
            mini_fmap = torch.cat([mini_fmap, yk], dim=1)  # todo:检查维度
        return mini_fmap  # 每个小区域卷积后的结果

    def major_conv(self, x):
        major_fmap = torch.tensor([]).cuda()
        for k in range(9):
            xk = x[k].unsqueeze(0)
            conv2k = self.conv_list2[k].cuda()
            yk = conv2k(xk)
            major_fmap = torch.cat([major_fmap, yk], dim=1)  # todo
        return major_fmap

    def local_cat(self, x, mini_len=49):
        res = torch.tensor([]).cuda()
        for i in range(9):
            x_split = x[0][i * 8 * mini_len:(i + 1) * 8 * mini_len]
            major_fmap = torch.tensor([]).cuda()
            for j in range(mini_len):  # 把49个拼在一起
                major_fmap = torch.cat([major_fmap, x_split[j * 8:(j + 1) * 8]], dim=0)  # todo
            res = torch.cat([res, major_fmap.unsqueeze(0)], dim=0)  # todo
        return res

    def forward(self, x, nm=False, k=0, stride=1):
        major_9 = self.PicSplit(x, nm=nm, k=k, stride=stride)  # 将输入拆分成9个主子区域:224->112
        # print('m9:', major_9)
        min_area = self.MinSplit(major_9)  # 将每个主子区域拆分成更小的子区域：112->28*28*49
        # print('ma:', min_area)
        local_conv = self.minarea_conv(min_area)  # 以28*28为输入，使用49*9个两层卷积分别抽取特征：28->24
        # print('lc:', local_conv)
        major_channel = self.local_cat(local_conv)  # 每49个8*24*24拼接为一个49*8*24*24
        major_conv = self.major_conv(major_channel)  # 将全部的局部特征图卷积为最终的9个特征
        out = self.mlp(major_conv)
        # assert major_conv.max() > -100000, f"major_conv.max():{major_conv.max()}"
        return major_conv, out


class OpticNerve_Eye_Movement_Mask_2(nn.Module):
    def __init__(self):
        super(OpticNerve_Eye_Movement_Mask_2, self).__init__()
        self.conv_list = nn.ModuleList()
        for i in range(9):
            self.conv = Conv3_5()  # Conv3():由大至小，Conv4():由小至大
            self.conv_list.append(self.conv)
        self.mlp = nn.Sequential(
            # nn.Conv2d(9, 9, 3, 1, 1),
            nn.Flatten(),
            nn.Linear(9 * 13 * 13, 4096),  # 18 18
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, 10)
        )

    def PicSplit(self, x, major_size=112, nm=False, k=0, stride=1):
        if nm == False:
            major_area = torch.tensor([]).cuda()
            for i in range(3):
                for j in range(3):
                    tmp = x[:, :, i * major_size // 2:i * major_size // 2 + major_size,
                          j * major_size // 2:j * major_size // 2 + major_size]
                    major_area = torch.cat([major_area, tmp], dim=1)  # todo:检查维度
        else:
            stride = stride
            ssize = major_size // stride + 1
            i = k // ssize
            j = k % ssize
            major_area = torch.tensor([]).cuda()
            tmp = x[:, :, i * stride:i * stride + major_size, j * stride:j * stride + major_size]
            for ii in range(9):
                major_area = torch.cat([major_area, tmp], dim=1)
        return major_area

    def area_conv(self, x):
        mini_fmap = torch.tensor([]).cuda()
        for k in range(len(x[0])):  # 9
            xk = x[0][k].unsqueeze(0).unsqueeze(0)
            conv1k = self.conv_list[k].cuda()
            yk = conv1k(xk)
            mini_fmap = torch.cat([mini_fmap, yk], dim=1)  # todo:检查维度
        return mini_fmap  # 每个小区域卷积后的结果

    def forward(self, x, nm=False, k=0, stride=1):
        major_9 = self.PicSplit(x, nm=nm, k=k, stride=stride)  # 将输入拆分成9个主子区域:224->112
        local_conv = self.area_conv(major_9)
        out = self.mlp(local_conv)
        return local_conv, out


class OpticNerve_Eye_Movement_Mask_A(nn.Module):
    def __init__(self):
        super(OpticNerve_Eye_Movement_Mask_A, self).__init__()
        self.conv_list = nn.ModuleList()
        self.conv = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(1, 96, 29, 1),  # 16
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(96, 256, 3, 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(256, 9, 3, 1),
            nn.ReLU()
        )
        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(9 * 18 * 18, 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, 10)
        )

    def forward(self, x, nm=False, k=0, stride=1):
        conv_res = self.conv(x)
        out = self.mlp(conv_res)
        return conv_res, out


class OpticNerve_Eye_Movement_Mask_3(nn.Module):
    def __init__(self):
        super(OpticNerve_Eye_Movement_Mask_3, self).__init__()
        self.conv1 = Conv1()
        self.conv2 = Conv2()

        self.mlp = nn.Sequential(
            nn.Flatten(),
            nn.Linear(9 * 18 * 18, 4096),
            nn.ReLU(),
            nn.Linear(4096, 4096),
            nn.ReLU(),
            nn.Linear(4096, 10)
        )

    def PicSplit(self, x, major_size=112, nm=False, k=0, stride=1):
        if nm == False:
            major_area = torch.tensor([]).cuda()
            for i in range(3):
                for j in range(3):
                    tmp = x[:, :, i * major_size // 2:i * major_size // 2 + major_size,
                          j * major_size // 2:j * major_size // 2 + major_size]
                    major_area = torch.cat([major_area, tmp], dim=1)  # todo:检查维度
        else:
            stride = stride
            ssize = major_size // stride + 1
            i = k // ssize
            j = k % ssize
            major_area = torch.tensor([]).cuda()
            tmp = x[:, :, i * stride:i * stride + major_size, j * stride:j * stride + major_size]
            for ii in range(9):
                major_area = torch.cat([major_area, tmp], dim=1)
        return major_area

    def MinSplit(self, x, mini_size=28):
        mini_area = torch.tensor([]).cuda()
        for k in range(9):
            for i in range(7):
                for j in range(7):
                    xk = x[:, k, :, :]
                    tmp = xk[:, i * mini_size // 2:i * mini_size // 2 + mini_size,
                          j * mini_size // 2:j * mini_size // 2 + mini_size]
                    mini_area = torch.cat([mini_area, tmp], dim=0)  # todo:检查维度
        return mini_area

    def minarea_conv(self, x):
        mini_fmap = torch.tensor([]).cuda()
        conv1k = self.conv1
        # print('conv_list:', self.conv_list[0])
        for k in range(len(x)):  # 49*9
            xk = x[k].unsqueeze(0).unsqueeze(0)
            yk = conv1k(xk)
            mini_fmap = torch.cat([mini_fmap, yk], dim=1)  # todo:检查维度
        return mini_fmap  # 每个小区域卷积后的结果

    def major_conv(self, x):
        major_fmap = torch.tensor([]).cuda()
        conv2k = self.conv2
        for k in range(9):
            xk = x[k].unsqueeze(0)
            yk = conv2k(xk)
            major_fmap = torch.cat([major_fmap, yk], dim=1)  # todo
        return major_fmap

    def local_cat(self, x, mini_len=49):
        res = torch.tensor([]).cuda()
        for i in range(9):
            x_split = x[0][i * 8 * mini_len:(i + 1) * 8 * mini_len]
            major_fmap = torch.tensor([]).cuda()
            for j in range(mini_len):  # 把49个拼在一起
                major_fmap = torch.cat([major_fmap, x_split[j * 8:(j + 1) * 8]], dim=0)  # todo
            res = torch.cat([res, major_fmap.unsqueeze(0)], dim=0)  # todo
        return res

    def forward(self, x, nm=False, k=0, stride=1):
        major_9 = self.PicSplit(x, nm=nm, k=k, stride=stride)  # 将输入拆分成9个主子区域:224->112
        # print('m9:', major_9)
        min_area = self.MinSplit(major_9)  # 将每个主子区域拆分成更小的子区域：112->28*28*49
        # print('ma:', min_area)
        local_conv = self.minarea_conv(min_area)  # 以28*28为输入，使用49*9个两层卷积分别抽取特征：28->24
        # print('lc:', local_conv)
        major_channel = self.local_cat(local_conv)  # 每49个8*24*24拼接为一个49*8*24*24
        major_conv = self.major_conv(major_channel)  # 将全部的局部特征图卷积为最终的9个特征
        out = self.mlp(major_conv)
        # assert major_conv.max() > -100000, f"major_conv.max():{major_conv.max()}"
        return major_conv, out


class AlexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_1 = nn.Sequential(  # 为了输出conv结果把模型分开了
            # 使⽤⼀个11*11的更⼤窗⼝来捕捉对象。
            # 同时，步幅为4，以减少输出的⾼度和宽度。
            # 另外，输出通道的数⽬远⼤于LeNet
            nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # 减⼩卷积窗⼝，使⽤填充为2来使得输⼊与输出的⾼和宽⼀致，且增⼤输出通道数
            nn.Conv2d(96, 256, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # 使⽤三个连续的卷积层和较⼩的卷积窗⼝。
            # 除了最后的卷积层，输出通道的数量进⼀步增加。
            # 在前两个卷积层之后，汇聚层不⽤于减少输⼊的⾼度和宽度
            nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv2d(384, 256, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self.model_2 = nn.Sequential(  # 这⾥，全连接层的输出数量是LeNet中的好⼏倍。使⽤dropout层来减轻过拟合
            nn.Flatten(),
            nn.Linear(6400, 4096), nn.ReLU(),
            nn.Dropout(p=0.5),
            nn.Linear(4096, 4096), nn.ReLU(),
            nn.Dropout(p=0.5),
            # 最后是输出层。由于这⾥使⽤Fashion-MNIST，所以⽤类别数为10，⽽⾮论⽂中的1000
            nn.Linear(4096, 10)
        )

    def forward(self, X):
        X1 = self.model_1(X)
        X2 = self.model_2(X1)
        return X2, X1


if __name__ == '__main__':
    vis = OpticNerve_V1()
    path = r"C:\Users\TPG\Desktop\hipnet\Visualization\fmap\picture\pic_tensor([0]).fmap"
    pic = torch.load(path)
    edge = vis.get_edge_V1(pic)  # 提取边缘
    lines_S, angles, lines_L = vis.get_line_V1(edge)  # 提取角度和直线
    # 得到纹理边界
    ...
    # 去掉纹理边界内的边缘
    ...
    # 中心化
    ...
    # 采样
    ...
    # 计算采样部分的曲率
    ...
