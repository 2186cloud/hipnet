import math
from torch import nn
# from d2l import torch as d2l
# from torchstat import stat
import torch, gc
import argparse
import time
import os
from tqdm import tqdm
import numpy as np
import torch.utils.model_zoo as model_zoo

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
}

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


# =====================================AlexNet===============================================================
class AlexNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.model_1 = nn.Sequential(  # 为了输出conv结果把模型分开了
            # 使⽤⼀个11*11的更⼤窗⼝来捕捉对象。
            # 同时，步幅为4，以减少输出的⾼度和宽度。
            # 另外，输出通道的数⽬远⼤于LeNet
            nn.Conv2d(1, 96, kernel_size=11, stride=4, padding=1),  # 96
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),

            # 减⼩卷积窗⼝，使⽤填充为2来使得输⼊与输出的⾼和宽⼀致，且增⼤输出通道数
            nn.Conv2d(96, 256, kernel_size=5, padding=2), nn.ReLU(),  # 256
            nn.MaxPool2d(kernel_size=3, stride=2),

            # 使⽤三个连续的卷积层和较⼩的卷积窗⼝。
            # 除了最后的卷积层，输出通道的数量进⼀步增加。
            # 在前两个卷积层之后，汇聚层不⽤于减少输⼊的⾼度和宽度
            nn.Conv2d(256, 384, kernel_size=3, padding=1), nn.ReLU(),  # 384
            nn.Conv2d(384, 384, kernel_size=3, padding=1), nn.ReLU(),  # 384
            nn.Conv2d(384, 9, kernel_size=3, padding=1), nn.ReLU(),  # 256
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self.model_2 = nn.Sequential(  # 这⾥，全连接层的输出数量是LeNet中的好⼏倍。使⽤dropout层来减轻过拟合
            nn.Flatten(),
            nn.Linear(225, 4096), nn.ReLU(),  # 6400,4096
            # nn.Dropout(p=0.5),
            nn.Linear(4096, 4096), nn.ReLU(),
            # nn.Dropout(p=0.5),
            # 最后是输出层。由于这⾥使⽤Fashion-MNIST，所以⽤类别数为10，⽽⾮论⽂中的1000
            nn.Linear(4096, 10)
        )

    def forward(self, X):
        X1 = self.model_1(X)
        X2 = self.model_2(X1)
        return X2, X1


# =====================================ResNet===============================================================
class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=10):  # layers=参数列表
        # 对于stage0，大家都是一样的
        self.inplanes = 64
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        # self.bn1 = nn.BatchNorm2d(64)  #
        # self.conv1_=nn.Sequential(
        #     nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False),
        #     nn.InstanceNorm2d(64, affine=True),
        # )
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # 从stage1开始不一样
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AvgPool2d(7)
        self.fc = nn.Linear(441 * block.expansion, num_classes)  # 25088 * block.expansion
        self.conv_ = nn.Conv2d(512, 9, 3, 1, 1)
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        # 如果stride！=0 或者输入通道数不等于输出通道数就要进行下采样
        # 通道数不等于输出通道数：也就是从stage1开始的每个stage的第一个block
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                # nn.BatchNorm2d(planes * block.expansion),
                nn.InstanceNorm2d(planes * block.expansion, affine=True),
            )

        layers = []
        # 我们可以看到这边每个layer的第一个block都要分开加进去，因为第一个block涉及到的stride和downsample不一样
        layers.append(block(self.inplanes, planes, stride, downsample))
        # 注意这边self.inplanes 改变之后的值 是保存的，下一个layer用的时候就是上一个算下来的值
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x, nm=None, k=None, stride=None):
        x = self.conv1(x)
        # x = self.conv1_(x)
        # x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # x = self.avgpool(x)
        x = self.conv_(x)
        x = self.relu(x)
        x_ = x.view(x.size(0), -1)  # 将输出结果展成一行
        x_ = self.fc(x_)

        return x, x_


def conv3x3(in_planes, out_planes, stride=1):
    "3x3 convolution with padding"
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=1, bias=False)


# 残差网络中的basicblock(在resnet18和resnet34中用到)
class BasicBlock(nn.Module):
    expansion = 1  # 在每个basicblock中有的两个conv大小通道数都一样，所以这边expansion = 1

    # inplanes代表输入通道数，planes代表输出通道数
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        # self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        # self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        # out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        # out = self.bn2(out)

        # 这边下采样的作用是，我们知道resnet一共有5个stage（0，1，2，3，4），第1-4个都是由block组成的，但stage1的第一个block不进行下采样
        # 也就是说它的stride=1，所以除了stage1的shortcut不需要进行下采样以外，其他的都需要；因为2-4的第一个block，stride=2
        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


def resnet18(pretrained=False):
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=10)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet18']))
    return model
