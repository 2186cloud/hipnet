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
from torch.nn import functional as F
from copy import deepcopy

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='FashionMNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址',
                        default='FashionMNIST', type=str)
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.00001')
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址', default='D:/save_for_hipnet', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='416', type=str)
    parser.add_argument('--epoch', dest='epochs', help='模型训练轮数', default='2', type=str)  # 20,40,90
    parser.add_argument('--sleep', dest='sleep', help='睡眠时间', default='1', type=str)
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='20', type=str)

    return parser.parse_args()


class BaseNet(nn.Module):
    def __init__(self):
        super(BaseNet, self).__init__()
        self.vars = nn.ParameterList()  # 存储所有可训练参数的列表
        self.vars_bn = nn.ParameterList()  # 存储批处理归一化层的运行时参数

        # 第1个conv2d
        # in_channels = 1, out_channels = 64, kernel_size = (3,3), padding = 2, stride = 2
        weight = nn.Parameter(torch.ones(64, 1, 3, 3))
        nn.init.kaiming_normal_(weight)
        bias = nn.Parameter(torch.zeros(64))
        self.vars.extend([weight, bias])

        # 第1个BatchNorm层
        # weight = nn.Parameter(torch.ones(64))
        # bias = nn.Parameter(torch.zeros(64))
        # self.vars.extend([weight, bias])
        #
        # running_mean = nn.Parameter(torch.zeros(64), requires_grad=False)
        # running_var = nn.Parameter(torch.zeros(64), requires_grad=False)
        # self.vars_bn.extend([running_mean, running_var])

        # 第2个conv2d
        # in_channels = 1, out_channels = 64, kernel_size = (3,3), padding = 2, stride = 2
        weight = nn.Parameter(torch.ones(64, 64, 3, 3))
        nn.init.kaiming_normal_(weight)
        bias = nn.Parameter(torch.zeros(64))
        self.vars.extend([weight, bias])

        # 第2个BatchNorm层
        # weight = nn.Parameter(torch.ones(64))
        # bias = nn.Parameter(torch.zeros(64))
        # self.vars.extend([weight, bias])
        #
        # running_mean = nn.Parameter(torch.zeros(64), requires_grad=False)
        # running_var = nn.Parameter(torch.zeros(64), requires_grad=False)
        # self.vars_bn.extend([running_mean, running_var])

        # 第3个conv2d
        # in_channels = 1, out_channels = 64, kernel_size = (3,3), padding = 2, stride = 2
        weight = nn.Parameter(torch.ones(64, 64, 3, 3))
        nn.init.kaiming_normal_(weight)
        bias = nn.Parameter(torch.zeros(64))
        self.vars.extend([weight, bias])

        # 第3个BatchNorm层
        # weight = nn.Parameter(torch.ones(64))
        # bias = nn.Parameter(torch.zeros(64))
        # self.vars.extend([weight, bias])
        #
        # running_mean = nn.Parameter(torch.zeros(64), requires_grad=False)
        # running_var = nn.Parameter(torch.zeros(64), requires_grad=False)
        # self.vars_bn.extend([running_mean, running_var])

        # 第4个conv2d
        # in_channels = 1, out_channels = 64, kernel_size = (3,3), padding = 2, stride = 2
        weight = nn.Parameter(torch.ones(64, 64, 3, 3))
        nn.init.kaiming_normal_(weight)
        bias = nn.Parameter(torch.zeros(64))
        self.vars.extend([weight, bias])

        # 第4个BatchNorm层
        # weight = nn.Parameter(torch.ones(64))
        # bias = nn.Parameter(torch.zeros(64))
        # self.vars.extend([weight, bias])
        #
        # running_mean = nn.Parameter(torch.zeros(64), requires_grad=False)
        # running_var = nn.Parameter(torch.zeros(64), requires_grad=False)
        # self.vars_bn.extend([running_mean, running_var])

        ##linear
        weight = nn.Parameter(torch.ones([10, 64]))
        bias = nn.Parameter(torch.zeros(10))
        self.vars.extend([weight, bias])

    def forward(self, x, params=None, bn_training=True):
        '''
        定义模型的前向传播
        :param x: 输入数据
        :param params: 外部传入的参数列表，用于一些特定情境
        :param bn_training: 是否在训练模式下运行批处理归一化
        :return: 模型的输出
        '''
        if params is None:
            params = self.vars

        weight, bias = params[0], params[1]  # 第1个CONV层
        x = F.conv2d(x, weight, bias, stride=2, padding=2)

        # weight, bias = params[2], params[3]  # 第1个BN层
        # running_mean, running_var = self.vars_bn[0], self.vars_bn[1]
        # x = F.batch_norm(x, running_mean, running_var, weight=weight, bias=bias, training=bn_training)
        x = F.max_pool2d(x, kernel_size=2)  # 第1个MAX_POOL层
        x = F.relu(x, inplace=[True])  # 第1个relu

        weight, bias = params[2], params[3]  # 第2个CONV层
        x = F.conv2d(x, weight, bias, stride=2, padding=2)

        # weight, bias = params[6], params[7]  # 第2个BN层
        # running_mean, running_var = self.vars_bn[2], self.vars_bn[3]
        # x = F.batch_norm(x, running_mean, running_var, weight=weight, bias=bias, training=bn_training)
        x = F.max_pool2d(x, kernel_size=2)  # 第2个MAX_POOL层
        x = F.relu(x, inplace=[True])  # 第2个relu

        weight, bias = params[4], params[5]  # 第3个CONV层
        x = F.conv2d(x, weight, bias, stride=2, padding=2)

        # weight, bias = params[10], params[11]  # 第3个BN层
        # running_mean, running_var = self.vars_bn[4], self.vars_bn[5]
        # x = F.batch_norm(x, running_mean, running_var, weight=weight, bias=bias, training=bn_training)
        x = F.max_pool2d(x, kernel_size=2)  # 第3个MAX_POOL层
        x = F.relu(x, inplace=[True])  # 第3个relu

        weight, bias = params[6], params[7]  # 第4个CONV层
        x = F.conv2d(x, weight, bias, stride=2, padding=2)
        x = F.relu(x, inplace=[True])  # 第4个relu
        # weight, bias = params[14], params[15]  # 第4个BN层
        # running_mean, running_var = self.vars_bn[6], self.vars_bn[7]
        # x = F.batch_norm(x, running_mean, running_var, weight=weight, bias=bias, training=bn_training)
        x = F.max_pool2d(x, kernel_size=2)  # 第4个MAX_POOL层

        x = x.view(x.size(0), -1)  ## flatten
        weight, bias = params[8], params[9]  # linear
        x = F.linear(x, weight, bias)

        output = x

        return output

    def parameters(self):
        return self.vars


# MAML算法
class MAML:
    def __init__(self, model):
        self.model = model
        self.meta_optimizer = optim.Adam(model.parameters(), lr=0.0001)  # 元优化器

    def inner_update(self, model, data, lr_inner=0.0001, num_updates=1):
        optimizer = optim.SGD(model.parameters(), lr=lr_inner)
        x, y = data

        for _ in range(num_updates):
            optimizer.zero_grad()
            loss = nn.MSELoss()(model(x), torch.tensor([y]).to(torch.float32))
            # loss = nn.CrossEntropyLoss()(model(x), torch.tensor([y]))  # 损失计算.to(torch.float32)
            # loss = torch.tensor(loss, dtype=float, requires_grad=True)
            print(loss.item())
            loss.backward()
            optimizer.step()

    def meta_update(self, tasks, iterations=100, num_updates=1):
        for _ in range(iterations):
            for task in tasks:
                data = task
                cloned_model = self.clone_model()  # 克隆模型
                self.inner_update(cloned_model, data, lr_inner=0.001, num_updates=num_updates)  # 内部更新

                for p, cloned_p in zip(self.model.parameters(), cloned_model.parameters()):
                    # 更新原始模型的参数
                    if p.grad is None:
                        p.grad = cloned_p.grad.clone()
                    else:
                        p.grad += cloned_p.grad.clone()
                self.meta_optimizer.step()

    def clone_model(self):
        # 克隆模型的参数
        model_clone = BaseNet()
        model_clone.load_state_dict(self.model.state_dict())
        return model_clone


def train(data, network, optimizer, loss_function, epochs=7, sleep=1, class_num=10):
    y_list = []
    # network.train()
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

            x = x.to(dtype=torch.float32)
            # x=x.cuda()
            # y = y.cuda()
            # output = network(x)
            network.meta_update(zip(x.unsqueeze(0), y), iterations=100, num_updates=40)

            # l_regularization = torch.tensor(0.).cuda()
            # for param in network.parameters():
            #     l_regularization += torch.norm(param, 1)

            # loss_function_ = torch.nn.CrossEntropyLoss()
            # CEloss = loss_function_(output, y)  # 用交叉熵作为衡量
            # ce_loss.append(CEloss.item())
            #
            # optimizer.zero_grad()
            # CEloss.backward()
            # optimizer.step()
            #
            # del x, y, y_, output
            # torch.cuda.empty_cache()

    ce_loss = torch.tensor(ce_loss)
    torch.save(ce_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ce_loss_resnet')
    print(y_list)


def save_model():
    savename = f'model_{time.time()}.pth'
    savepath = os.path.join(args.savefile, savename)
    torch.save(net.state_dict(), savepath)


def test(data, network):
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

        x = x.to(dtype=torch.float32)
        # x = x.cuda()
        # y = y.cuda()
        with torch.no_grad():
            output = network(x)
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


if __name__ == '__main__':
    args = arg_init()
    # device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # assert torch.cuda.is_available()
    # 1.加载数据集
    # traindata = train_data_load(args.train_datafile)
    # traindata = one_shot_data(args.train_datafile)
    traindata = few_shot_data(args.train_datafile, k=int(args.shotnum))
    testdata = test_data_load(args.test_datafile)
    # 2.加载网络
    # 初始化MAML和模型
    model = BaseNet()
    # model.cuda()
    net = MAML(model)
    loss_function = torch.nn.MSELoss()
    # optimizer = torch.optim.Adam(net.parameters(), lr=float(args.lr))
    optimizer = None
    # optimizer = torch.optim.SGD(hipnet.parameters(), lr=float(args.lr))
    epochs = int(args.epochs)
    # 3.训练海马网络
    if args.train_datafile == 'FashionMNIST':
        class_num = 10
    else:
        class_num = 1000
    train(traindata, net, optimizer, loss_function, epochs, int(args.sleep), class_num)
    # 4.保存模型参数
    # save_model()
    # 5.验证模型效果
    test(testdata, model)
