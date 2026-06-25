# 用其他模型进行对比
# 1.导入基础的包
import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import math
import torch.utils.model_zoo as model_zoo

model_urls = {
    'resnet18': 'https://download.pytorch.org/models/resnet18-5c106cde.pth',
    'resnet34': 'https://download.pytorch.org/models/resnet34-333f7ec4.pth',
    'resnet50': 'https://download.pytorch.org/models/resnet50-19c8e357.pth',
}

"""
image classification training
"""
from integration import Brain1
from data.dataloader import train_data_load, FashionMNIST_train_loader, FashionMNIST_test_loader, one_shot_data, \
    test_data_load, few_shot_data
import torch, gc
import argparse
import time
import os
from modules.utils import onehot, process_tqdm, frame_handle
from tqdm import tqdm
import numpy as np

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='FashionMNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址',
                        default='', type=str)
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.00001')
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址', default='D:/save_for_hipnet', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='416', type=str)
    parser.add_argument('--epoch', dest='epochs', help='模型训练轮数', default='90', type=str)
    parser.add_argument('--sleep', dest='sleep', help='睡眠时间', default='1', type=str)
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='5', type=str)

    return parser.parse_args()


def train(data, network, mlp, optimizer, loss_function, epochs=7, sleep=1, class_num=10):
    y_list = []
    network.train()
    ce_loss = []
    for epoch in tqdm(range(epochs), colour='#FF6699', position=0):
        process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
        for i, (x, y) in enumerate(process):
            if epoch == 0:
                y_list.append(y)
            process.set_description(f'第{epoch + 1}/{epochs}轮训练第{i}/{class_num}类')
            y_ = onehot(y, class_num)
            y_ = torch.tensor(y_)
            y = torch.tensor([y])

            x = frame_handle(x, input_dim=224)
            x = torch.tensor(x).unsqueeze(0)

            x = x.to(dtype=torch.float32).cuda()
            y = y.cuda()
            output = network(x)
            output = mlp(output)

            # l_regularization = torch.tensor(0.).cuda()
            # for param in network.parameters():
            #     l_regularization += torch.norm(param, 1)

            loss_function_ = torch.nn.CrossEntropyLoss()
            CEloss = loss_function_(output, y)  # 用交叉熵作为衡量
            ce_loss.append(CEloss.item())

            optimizer.zero_grad()
            CEloss.backward()
            optimizer.step()

            del x, y, y_, output
            torch.cuda.empty_cache()

    ce_loss = torch.tensor(ce_loss)
    torch.save(ce_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ce_loss_resnet')
    print(y_list)


def save_model():
    savename = f'model_{time.time()}.pth'
    savepath = os.path.join(args.savefile, savename)
    torch.save(net.state_dict(), savepath)


def test(data, network,mlp):
    network.eval()
    predict_list = []
    process = process_tqdm(data)
    for i, (x, y) in enumerate(process):
        # if i == 400:  # 只放前4个简单调试
        #     break
        y = onehot(y)
        y = torch.tensor(y)

        x = x.squeeze(0)
        x = np.array(x)
        x = frame_handle(x, input_dim=224)
        x = torch.tensor(x).unsqueeze(0)

        x = x.to(dtype=torch.float32).cuda()
        y = y.cuda()
        with torch.no_grad():
            output = network(x)
            output = mlp(output)
        predict_list.append([output, y])
    accuracy = test_acc(predict_list)
    print(f'acc:{accuracy}')
    predict_list = [[y.cpu() for y in x] for x in predict_list]
    pre_np = np.array(predict_list)
    # torch.save(pre_torch, r'C:\Users\TPG\Desktop\hipnet\results\test/output_y')
    np.save(r'C:\Users\TPG\Desktop\hipnet\results\test/output_y_resnet', pre_np)


def test_acc(predict_list):
    right = 0
    predict_rec = []
    for result in predict_list:
        predict = np.array(result[0].cpu())
        label = np.array(result[1].cpu())
        predict = np.argmax(predict)
        label = np.argmax(label)
        predict_rec.append(f'{predict}_{label}')
        if label == predict:
            right += 1
    acc = right / len(predict_list)
    save_as_txt(predict_rec)
    return acc


def save_as_txt(data, path=r'C:\Users\TPG\Desktop\hipnet\results\test\pre_label.txt'):
    file = open(path, 'w')
    file.write(str(data))
    file.close()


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


class Bottleneck(nn.Module):
    expansion = 4  # 输出通道数的倍乘

    # 因为Bottleneck 每个block里面三个卷积层通道数是不一样的，最后一个是前两个的4倍，所以expansion=4
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        # self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride,
                               padding=1, bias=False)
        # self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        # self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        residual = x

        out = self.conv1(x)
        # out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        # out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        # out = self.bn3(out)

        if self.downsample is not None:
            residual = self.downsample(x)

        out += residual
        out = self.relu(out)

        return out


class ResNet(nn.Module):
    def __init__(self, block, layers, num_classes=1000):  # layers=参数列表
        # 对于stage0，大家都是一样的
        self.inplanes = 16  # 64
        super(ResNet, self).__init__()
        self.conv1 = nn.Conv2d(1, 16, kernel_size=7, stride=2, padding=3, bias=False)  # 64
        # self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        # 从stage1开始不一样
        self.layer1 = self._make_layer(block, 16, layers[0])  # 64
        self.layer2 = self._make_layer(block, 32, layers[1], stride=2)  # 128
        self.layer3 = self._make_layer(block, 64, layers[2], stride=2)  # 256
        self.layer4 = self._make_layer(block, 128, layers[3], stride=2)  # 512
        self.avgpool = nn.AvgPool2d(7)
        self.fc = nn.Linear(12544 * block.expansion, num_classes)  # 25088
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
            )

        layers = []
        # 我们可以看到这边每个layer的第一个block都要分开加进去，因为第一个block涉及到的stride和downsample不一样
        layers.append(block(self.inplanes, planes, stride, downsample))
        # 注意这边self.inplanes 改变之后的值 是保存的，下一个layer用的时候就是上一个算下来的值
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        # x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        # x = self.avgpool(x)
        x = x.view(x.size(0), -1)  # 将输出结果展成一行
        # x = self.fc(x)

        return x


class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(12544, 4096), nn.ReLU(),
            nn.Linear(4096, 4096), nn.ReLU(),
            # 最后是输出层。由于这⾥使⽤Fashion-MNIST，所以⽤类别数为10，⽽⾮论⽂中的1000
            nn.Linear(4096, 10),
        )

    def forward(self, x):
        out = self.mlp(x)
        return out


def resnet18(pretrained=False):
    model = ResNet(BasicBlock, [2, 2, 2, 2], num_classes=10)
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet18']))
    return model


def resnet34(pretrained=False):
    model = ResNet(BasicBlock, [3, 4, 6, 3])
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet34']))
    return model


def resnet50(pretrained=False):
    model = ResNet(Bottleneck, [3, 4, 6, 3])
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet50']))
    return model


def resnet101(pretrained=False):
    model = ResNet(Bottleneck, [3, 4, 23, 3])
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet101']))
    return model


def resnet152(pretrained=False):
    model = ResNet(Bottleneck, [3, 8, 36, 3])
    if pretrained:
        model.load_state_dict(model_zoo.load_url(model_urls['resnet152']))
    return model


if __name__ == '__main__':
    args = arg_init()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert torch.cuda.is_available()
    # 1.加载数据集
    # traindata = train_data_load(args.train_datafile)
    # traindata = one_shot_data(args.train_datafile)
    traindata = few_shot_data(args.train_datafile, k=int(args.shotnum))
    testdata = test_data_load(args.train_datafile)
    # 2.加载海马网络
    net = resnet18()
    net.cuda()
    mlp = MLP()
    mlp.cuda()
    loss_function = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(mlp.parameters(), lr=float(args.lr))
    # optimizer = torch.optim.SGD(hipnet.parameters(), lr=float(args.lr))
    epochs = int(args.epochs)
    # 3.训练海马网络
    if args.train_datafile == 'FashionMNIST':
        class_num = 10
    else:
        class_num = 1000
    train(traindata, net, mlp, optimizer, loss_function, epochs, int(args.sleep), class_num)
    # 4.保存模型参数
    # save_model()
    # 5.验证模型效果
    test(testdata, net, mlp)
