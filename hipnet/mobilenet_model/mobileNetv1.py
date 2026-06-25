import torch
import torch.nn as nn


def make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v


class DepthSeparableConv2d(nn.Module):
    def __init__(self, in_channel, out_channel, kernel_size, **kwargs):
        super(DepthSeparableConv2d, self).__init__()

        self.depthConv = nn.Sequential(
            nn.Conv2d(in_channel, in_channel, kernel_size, groups=in_channel, **kwargs),
            # nn.BatchNorm2d(in_channel),
            nn.InstanceNorm2d(in_channel),
            nn.ReLU(inplace=True)
        )

        self.pointConv = nn.Sequential(
            nn.Conv2d(in_channel, out_channel, (1, 1)),
            # nn.BatchNorm2d(out_channel),
            nn.InstanceNorm2d(in_channel),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        x = self.depthConv(x)
        x = self.pointConv(x)
        return x


class ConvBNReLU(nn.Module):

    def __init__(self, input_channels, output_channels, kernel_size, stride, **kwargs):
        super(ConvBNReLU, self).__init__()
        self.conv = nn.Conv2d(input_channels, output_channels, kernel_size, stride, **kwargs)
        # self.bn = nn.BatchNorm2d(output_channels)
        self.instance_norm = nn.InstanceNorm2d(output_channels,affine=True),
        # nn.LayerNorm(output_channels),
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        # x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))  #
        # x = self.bn(x)
        # x = self.instance_norm(x)
        x = self.relu(x)
        return x


class MobileNetV1(nn.Module):

    def __init__(self, in_channels=1, scale=1.0, num_classes=10, **kwargs):
        super(MobileNetV1, self).__init__()

        input_channel = make_divisible(32 * scale)

        self.conv1 = ConvBNReLU(in_channels, input_channel, 3, 2, padding=1, bias=False)

        depthSeparableConvSize = [
            # in out ,s, s
            [32, 64, 1],
            [64, 128, 2],
            [128, 256, 1],
            [256, 256, 1],
            [256, 512, 2],
        ]

        conv2 = []

        for i, o, s in depthSeparableConvSize:
            output_channel = make_divisible(o * scale)
            conv2.append(DepthSeparableConv2d(input_channel, output_channel, 3, stride=s, padding=1, bias=False))
            input_channel = output_channel

        self.conv2 = nn.Sequential(*conv2)

        conv3 = []
        for i in range(5):
            conv3.append(DepthSeparableConv2d(input_channel, input_channel, 3, stride=1, padding=1, bias=False))
        self.conv3 = nn.Sequential(*conv3)

        last_channel = make_divisible(1024 * scale)
        self.conv4 = nn.Sequential(
            DepthSeparableConv2d(input_channel, last_channel, 3, stride=2, padding=1, bias=False),
            DepthSeparableConv2d(last_channel, last_channel, 3, stride=2, padding=1, bias=False)
        )

        self.avgpool = nn.AdaptiveAvgPool2d(1)

        self.fc = nn.Sequential(
            nn.Linear(last_channel, num_classes),
            nn.Softmax(),
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        # print(len(x[0]))
        x = self.fc(x)
        return x
