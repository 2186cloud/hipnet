import torch
import torch.nn as nn

def make_divisible(v, divisor=8, min_value=None):
    if min_value is None:
        min_value = divisor
    new_v = max(min_value, int(v + divisor / 2) // divisor * divisor)
    if new_v < 0.9 * v:
        new_v += divisor
    return new_v

class InvertedResidualBottleNeck(nn.Module):
    def __init__(self, in_channels, out_channels, stride, t=6):
        super(InvertedResidualBottleNeck, self).__init__()
        self.use_shortcut = stride == 1 and in_channels == out_channels
        self.residual = nn.Sequential(
            ConvBNReLU(in_channels, in_channels * t, kernel_size=1),
            ConvBNReLU(in_channels * t, in_channels * t, kernel_size=3, stride=stride, groups=in_channels * t),
            ConvBNReLU(in_channels * t, out_channels, kernel_size=1, if_act=False)
        )

    def forward(self, x):
        if self.use_shortcut:
            return x + self.residual(x)
        else:
            return self.residual(x)


class ConvBNReLU(nn.Module):

    def __init__(self, in_channel, out_channel, kernel_size=3, stride=1, groups=1, if_act=True):
        super(ConvBNReLU, self).__init__()
        padding = (kernel_size - 1) // 2
        self.ifAct = if_act
        self.conv = nn.Conv2d(in_channel, out_channel, kernel_size=kernel_size, stride=stride, padding=padding, groups=groups)
        self.bn = nn.BatchNorm2d(out_channel)
        if if_act:
            self.relu = nn.ReLU6(inplace=True)

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        if self.ifAct:
            x = self.relu(x)
        return x


class MobileNetV2_det(nn.Module):
    def __init__(self, in_channels=3, scale=1.0, round_nearest=8, **kwargs):
        super(MobileNetV2_det, self).__init__()

        input_channel = make_divisible(32 * scale, round_nearest)
        last_channel = make_divisible(1280 * scale, round_nearest)

        self.conv1 = nn.Conv2d(in_channels, input_channel, kernel_size=3, stride=2)

        inverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        features = []

        for t, c, n, s in inverted_residual_setting:
            output_channel = make_divisible(c * scale, round_nearest)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidualBottleNeck(input_channel, output_channel, stride, t=t))
                input_channel = output_channel

        features.append(ConvBNReLU(input_channel, last_channel, 1))
        self.features = nn.Sequential(*features)

        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))

        self.conv2 = nn.Conv2d(last_channel, last_channel, 1)

    def forward(self, x):
        x = self.conv1(x)
        x = self.features(x)
        x = self.avgpool(x)
        x = self.conv2(x)
        return x


class MobileNetV2_Rec(nn.Module):
    def __init__(self, in_channels=1, scale=1.0, round_nearest=8,  num_classes=10, **kwargs):
        super(MobileNetV2_Rec, self).__init__()
        features = []
        self.num_classes = num_classes

        input_channel = make_divisible(32 * scale, round_nearest)
        last_channel = make_divisible(1280 * scale, round_nearest)

        features.append(ConvBNReLU(in_channels, input_channel, kernel_size=1, stride=2))

        inverted_residual_setting = [
            # t, c, n, s
            [1, 16, 1, 1],
            [6, 24, 2, 2],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]

        for t, c, n, s in inverted_residual_setting:
            output_channel = make_divisible(c * scale, round_nearest)
            for i in range(n):
                stride = s if i == 0 else 1
                features.append(InvertedResidualBottleNeck(input_channel, output_channel, stride, t=t))
                input_channel = output_channel

        features.append(ConvBNReLU(input_channel, last_channel, kernel_size=1))

        self.features = nn.Sequential(*features)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        if num_classes > 0:
            self.classifier = nn.Sequential(nn.Dropout(0.2),
                                            nn.Linear(last_channel, num_classes))

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        if self.num_classes > 0:
            x = torch.flatten(x, 1)
            # print(len(x))
            x = self.classifier(x)
        return x

