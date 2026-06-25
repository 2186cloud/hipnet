import torch.nn as nn
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from tqdm import trange
import sys
import copy
# from other_modules import Hopfield
import sys
from tqdm.auto import trange
import torch.nn.functional as F

from .unet_parts import *

from einops import rearrange, reduce, repeat

sys.path.append(r'C:\Users\TPG\Desktop\hipnet\demo\hopfield-layers-master\hflayers')
from hflayers import Hopfield, HopfieldPooling, HopfieldLayer

'''
EC全部是全连接层，CA1、下托也是全连接层
'''

# 超参数设置
# 主要特征尺寸(EC3)
main_size = 18 * 18 * 9  # 1728(16);13824(64)

cc_num = 1568  # todo：暂定类脑皮质10000,实验1暂定5000,显存不够2500
# EC
ec2_projection = 192
ec2_neural_num = 11664  # 起始神经元数量，其他神经元大小以此展开设置
ec3_neural_num = 768
ec4_neural_num = 0
ec5_neural_num = 4096
ec6_neural_num = 0
# DG
dg_input = main_size // 9
neural_num = 90 * 20  # DG的神经元数量,fuzzy:90*10
# CA3--暂定Y为DG，R为EC
# ca3_r_size = main_size // 4 // 9  # 查询R投射的维度
ca3_r_size = main_size // 4  # 查询R投射的维度
ca3_y_size = neural_num  # 模式Y投射的维度
ca3_size = main_size + 10  # CA3神经元数量
ca3_in_size = main_size
# CA1
ca1_num = ca3_size  # CA1神经元数量
# SUB

sub_neural_num = 4096

patch_s = 6  # patch_size


def cosine_similarity(tensor_1, tensor_2):
    normalized_tensor_1 = F.normalize(tensor_1, p=2, dim=0)
    normalized_tensor_2 = F.normalize(tensor_2, p=2, dim=0)
    cosine_sim = torch.sum(normalized_tensor_1 * normalized_tensor_2)
    return cosine_sim


class dg2ca3_net():
    def __init__(self):
        self.W1 = torch.zeros((neural_num, ca3_size)).cuda()
        self.W2 = torch.zeros((neural_num, ca3_size)).cuda()
        self.W3 = torch.zeros((neural_num, ca3_size)).cuda()
        self.W4 = torch.zeros((neural_num, ca3_size)).cuda()
        self.W5 = torch.zeros((neural_num, ca3_size)).cuda()
        self.memory = None
        self.inhibition = 2  # 抑制率

    def learn(self, dg_index, feature_flatten_frequency):
        if self.memory is None:  # 以第一个模式作为初始记忆
            self.memory = feature_flatten_frequency
            return 0
        for i in range(3):  # 3张特征图
            # 如果是通用模式，则该特征图对应的DG2CA3的权重增加
            if torch.sum(torch.abs(feature_flatten_frequency[0][i * patch_s ** 2:(i + 1) * patch_s ** 2] -
                                   self.memory[0][i * patch_s ** 2:(i + 1) * patch_s ** 2])) < 1:
                self.W1[dg_index, i * patch_s ** 2:(i + 1) * patch_s ** 2] += self.inhibition
            if torch.sum(torch.abs(feature_flatten_frequency[1][i * patch_s ** 2:(i + 1) * patch_s ** 2] -
                                   self.memory[1][i * patch_s ** 2:(i + 1) * patch_s ** 2])) < 1:
                self.W2[dg_index, i * patch_s ** 2:(i + 1) * patch_s ** 2] += self.inhibition
            if torch.sum(torch.abs(feature_flatten_frequency[2][i * patch_s ** 2:(i + 1) * patch_s ** 2] -
                                   self.memory[2][i * patch_s ** 2:(i + 1) * patch_s ** 2])) < 1:
                self.W3[dg_index, i * patch_s ** 2:(i + 1) * patch_s ** 2] += self.inhibition
            if torch.sum(torch.abs(feature_flatten_frequency[3][i * patch_s ** 2:(i + 1) * patch_s ** 2] -
                                   self.memory[3][i * patch_s ** 2:(i + 1) * patch_s ** 2])) < 1:
                self.W4[dg_index, i * patch_s ** 2:(i + 1) * patch_s ** 2] += self.inhibition
            if torch.sum(torch.abs(feature_flatten_frequency[4][i * patch_s ** 2:(i + 1) * patch_s ** 2] -
                                   self.memory[4][i * patch_s ** 2:(i + 1) * patch_s ** 2])) < 1:
                self.W5[dg_index, i * patch_s ** 2:(i + 1) * patch_s ** 2] += self.inhibition

    def mature(self, dg_index):
        result = torch.tensor([]).cuda()
        result = torch.cat([result, self.W1[dg_index, :]], dim=0)
        result = torch.cat([result, self.W2[dg_index, :]], dim=0)
        result = torch.cat([result, self.W3[dg_index, :]], dim=0)
        result = torch.cat([result, self.W4[dg_index, :]], dim=0)
        result = torch.cat([result, self.W5[dg_index, :]], dim=0)
        return result


class EntorhinalCortex1(nn.Module):
    def __init__(self):
        super(EntorhinalCortex1, self).__init__()
        ...


class EntorhinalCortex2(nn.Module):
    def __init__(self):
        super(EntorhinalCortex2, self).__init__()
        self.in_f = cc_num + 0
        self.ec2 = nn.Sequential(
            nn.Linear(self.in_f, ec2_neural_num),
            nn.ReLU()
        )
        print('EC2加载完成')

    def forward(self, x_cc, x_ec1=None):
        if x_ec1 == None:
            x = x_cc
        else:
            x = torch.cat([x_cc, x_ec1], dim=2)
        output = self.ec2(x)
        return output


class EntorhinalCortex3(nn.Module):
    def __init__(self):
        super(EntorhinalCortex3, self).__init__()
        self.ec3 = nn.Sequential(
            nn.Linear(ec2_neural_num, ec3_neural_num),
            nn.ReLU()
        )
        print('EC3加载完成', f'输入{ec2_neural_num},输出{ec3_neural_num}')

    def forward(self, x):
        output = self.ec3(x)
        return output


class EntorhinalCortex4(nn.Module):
    def __init__(self):
        super(EntorhinalCortex4, self).__init__()
        ...


class EntorhinalCortex5(nn.Module):
    def __init__(self):
        super(EntorhinalCortex5, self).__init__()
        self.in_f = ec3_neural_num + ca1_num + sub_neural_num
        self.ec5 = nn.Sequential(
            nn.Linear(self.in_f, ec5_neural_num),
            nn.ReLU()
        )
        print('EC5加载完成')

    def forward(self, x_ec3, x_ca1, x_sub):
        x_ec3 = x_ec3.unsqueeze(0)
        x = torch.cat([x_ec3, x_ca1], dim=1)
        x = torch.cat([x, x_sub], dim=1)
        output = self.ec5(x)
        return output


def EntorhinalCortex5_cat(x_ec3, ca1_label_out, sub_out):
    ca1_label_out = ca1_label_out.squeeze(0)
    # ca1_label_out = ca1_label_out
    x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
    label_ec3 = label_ec3.unsqueeze(0)
    x_ec3 = x_ec3.unsqueeze(0)
    ec5_label = torch.cat([ca1_label_out, label_ec3], dim=1)
    ec5_x = torch.cat([sub_out, x_ec3], dim=1)
    assert -100 < ec5_x.max()
    return ec5_label, ec5_x


class EntorhinalCortex5_(nn.Module):
    def __init__(self):
        super(EntorhinalCortex5_, self).__init__()
        self.in_f = ec4_neural_num + ca1_num + sub_neural_num
        self.ec5 = nn.Sequential(
            nn.Linear(self.in_f, ec5_neural_num),
            nn.ReLU()
        )
        print('EC5_加载完成')

    def forward(self, x_ec3, x_ca1, x_sub, x_ec4=None):
        if x_ec4 == None:
            x = x_ca1
            x = torch.cat([x, x_sub], dim=1)
        else:
            x = x_ca1
            x = torch.cat([x, x_sub], dim=1)
            x = torch.cat([x, x_ec4], dim=1)
        output = self.ec5(x)
        return output


class EntorhinalCortex6(nn.Module):
    def __init__(self):
        super(EntorhinalCortex6, self).__init__()
        ...


class DentateGyrus():
    """
    一个自组织特征映射网络，接收（自组织）来自EC2的投射（一维）
    """

    def __init__(self):
        self.M = 1  # 每个数据迭代次数
        self.n = 0  # 迭代计数
        self.t = 40  # 时间常数
        self.r0 = neural_num / 2  # 初始半径
        self.l0 = 0.1  # 初始学习率
        self.neural_num = neural_num  # todo:神经元数量
        self.input_num = ec2_neural_num  # todo:输入维度
        self.weights = self.init_weights()  # 初始化权重
        self.grid = self.init_grid()
        print('DG加载完成')

    # 输出层网格的初始化（每个节点制定网格中的坐标）
    def init_grid(self):
        k = 0
        grid = np.zeros((self.neural_num, 1))
        for i in range(self.neural_num):
            grid[k, :] = [i]
            k = k + 1
        # print(grid)
        return grid

    # 网络权值的初始化,权值向量的维度和向量的维度是相等的
    def init_weights(self):
        # 随机初始化
        # weights = np.random.uniform(-0.1, 0.1, (self.neural_num, self.input_num))
        # 统一初始化
        torch.set_default_tensor_type(torch.FloatTensor)
        weights = [[0.1 for i in range(self.input_num)] for _ in range(self.neural_num)]
        # weights = np.array(weights)
        weights = torch.tensor(weights)
        return weights

    def train(self, x, n):
        self.n = n
        r = self.radius(self.n)
        # print(r, n)
        rate = self.learn_rate(self.n)

        # 计算每个权值向量与x的欧几里得距离,根据最距离小化原则,找到获胜神经元
        dists = self.distEclud(x)
        # print(dists)
        # index = dists.argmin()
        # 找到前r或10个神经元的均值坐标作为获胜神经元
        index_list = np.argsort(dists)
        # print(index_list)
        index_win = index_list[:int(r)]
        # print(index_win)
        index = torch.sum(index_win) / r
        index = int(torch.ceil(index))
        # print(index)

        # 获胜神经元在输出网格中的位置（坐标）
        d1 = 1
        d2 = index
        # 计算网格中其他神经元到激活神经元的侧向距离
        dist2 = self.distEclud_(np.array([d1, d2]), self.grid)
        # 获取拓扑邻域有效半径内的神经元索引
        # dist2 < r,得到一个布尔值数组
        # nonzero()返回数组中为真的索引
        index2 = (torch.tensor(dist2).cuda() < r).nonzero()[0]

        # 更新拓扑邻域，有效半径内神经元的权值
        self.weights = self.weights.cuda()
        for j in index2:
            self.weights[j, :] = self.weights[j, :] + rate * (x - self.weights[j, :])
            # print(self.weights[j, :])

        # 约束权值在-1,1之间(失败)
        # for i in range(len(self.weights)):
        #     max_weight = np.max(self.weights[i, :])
        #     print(i, ":", self.weights[i, :])
        #     self.weights[i, :] = self.weights[i, :] / max_weight
        #     print(i, ":", self.weights[i, :])

        # 计算输出向量
        output = []
        for i in range(len(self.weights)):
            # oi = np.array(x) * self.weights[i, :].T
            oi = x @ self.weights[i, :]
            output.append(oi)
            # print("oi:",oi)

        return torch.tensor(output)

    def test(self, x):
        # 计算输出向量
        output = []
        for i in range(len(self.weights)):
            # oi = np.array(x) * self.weights[i, :].T
            oi = x @ self.weights[i, :]
            # oi=np.dot(np.array(x),self.weights[i, :])
            output.append(oi)
            # print("oi:",oi)

        return torch.tensor(output)

    # 拓扑邻域半径衰减函数
    def radius(self, n):
        """
        :param n: n是迭代的次数
        :return: 衰减后的半径
        """
        return torch.tensor(self.r0) * torch.exp(-n / (torch.tensor(self.t) / torch.log(torch.tensor(self.r0))))

    # 学习效率的衰减函数
    def learn_rate(self, n):
        """
        :param n: 迭代的次数
        :return: 学习率
        """
        return torch.tensor(self.l0) * torch.exp(-n / (torch.tensor(self.t) / torch.log(torch.tensor(5.0))))

    # 计算输入与权重之间的欧式距离，返回一个数组
    def distEclud(self, x):
        dist = []
        for w in self.weights:
            w = torch.tensor(w).cuda()
            d = torch.norm(x - w)
            dist.append(d)
        # result=np.array(dist)
        result = torch.tensor(dist)
        return result

    # 计算一组向量y到向量x的欧式距离，返回一个数组
    def distEclud_(self, x, y):
        dist = []
        for w in y:
            # print(x,"-",w)
            d = np.linalg.norm(x[1] - w)
            # print("d:",d)
            dist.append(d)
        return np.array(dist)

    def save(self, path):  # 保存权重。path使用后缀.pth文件
        torch.save(self.weights.to(torch.device('cpu')), path)

    def load(self, path):  # 加载权重.pth文件
        self.weights = torch.load(path)


class DentateGyrus_1step():
    """
    一个一步完成（自带多次迭代的）自组织特征映射网络，接收（自组织）来自EC2的投射（一维）
    """

    def __init__(self, re=100, weight_init='eq', win_num=10):
        self.win_num = win_num  # 获胜神经元数量
        self.weight_init = weight_init  # 权重初始化方式
        self.M = 1  # 每个数据迭代次数
        self.n = 0  # 迭代计数
        self.t = 40  # todo:时间常数 合理？
        self.r0 = neural_num / 2  # 初始半径
        self.l0 = 0.1  # 初始学习率
        self.neural_num = neural_num  # 神经元数量
        self.input_num = dg_input  # 输入维度
        self.weights = self.init_weights()  # 初始化权重
        self.grid = self.init_grid()
        self.re = re  # 自循环次数（暂时不用）
        print('DG加载完成')

    # 输出层网格的初始化（每个节点制定网格中的坐标）
    def init_grid(self):
        k = 0
        grid = np.zeros((self.neural_num, 1))
        for i in range(self.neural_num):
            grid[k, :] = [i]
            k = k + 1
        # print(grid)
        return grid

    # 网络权值的初始化,权值向量的维度和向量的维度是相等的
    def init_weights(self):
        torch.set_default_tensor_type(torch.FloatTensor)
        if self.weight_init == 'ra':  # 随机初始化
            weights = np.random.uniform(0, 1.0 / self.input_num, (self.neural_num, self.input_num))
            weights = weights.astype(np.float32)
        elif self.weight_init == 'eq':  # 统一初始化
            weights = [[1.0 / self.input_num for i in range(self.input_num)] for _ in range(self.neural_num)]
        else:  # 统一初始化
            weights = [[1.0 / self.input_num for i in range(self.input_num)] for _ in range(self.neural_num)]
        # weights = np.array(weights)
        weights = torch.tensor(weights)
        return weights

    def train(self, x, epoch):  #
        self.weights = self.weights.cuda()
        # x = torch.zeros_like(sample)
        # 半径与学习率
        self.n = epoch
        r = self.radius(self.n)
        # print("r:", r)
        rate = self.learn_rate(self.n)
        # print(rate)

        # x归一化
        # x = F.normalize(x, p=1)
        x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))

        # 计算每个权值向量与x的欧几里得距离,根据最距离小化原则,找到获胜神经元
        dists = self.distEclud(x)
        # print(dists)
        # index = dists.argmin()
        # 找到前r个神经元的均值坐标作为获胜神经元
        index_list = torch.argsort(dists)
        index_win = index_list[:int(r)]
        # print(r, ':', index_win)
        index = torch.sum(index_win) / r
        index = int(torch.ceil(index))
        # print('index:', index)

        # 获胜神经元在输出网格中的位置（坐标）
        d1 = 1
        d2 = index
        # 计算网格中其他神经元到激活神经元的侧向距离
        dist2 = self.distEclud_(torch.tensor([d1, d2]), self.grid)
        # 获取拓扑邻域有效半径内的神经元索引
        # dist2 < r,得到一个布尔值数组
        # nonzero()返回数组中为真的索引
        index2 = (torch.tensor(dist2).cuda() < r).nonzero()
        # print('index2:',len(index2))

        # 更新拓扑邻域，有效半径内神经元的权值
        self.weights = self.weights.cuda()
        for j in index2:
            self.weights[j, :] = self.weights[j, :] + rate * (x - self.weights[j, :])

        # todo：约束权值在-1,1之间(归一化),显存增加发生在此处
        # self.weights = self.weights / torch.max(self.weights)
        # self.weights = F.normalize(self.weights, p=1)
        # for i in range(len(self.weights)):
        #     # print(i, ":", self.weights[i, :])
        #     self.weights[i, :] = self.weights[i, :] / torch.max(self.weights[i, :])
        #     # print(i, ":", self.weights[i, :])

        # 计算输出向量
        # output = []
        output = torch.matmul(self.weights, x)
        # for i in range(len(self.weights)):
        #     oi = x @ self.weights[i, :]
        #     output.append(oi)
        return output

    def test(self, x):
        self.weights = self.weights.cuda()
        x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))
        # 计算输出向量
        # output = []
        output = torch.matmul(self.weights, x)
        # for i in range(len(self.weights)):
        #     oi = x @ self.weights[i, :]
        #     output.append(oi)
        #     # print("oi:",oi)
        return output

    # 拓扑邻域半径衰减函数
    def radius(self, n):
        """
        :param n: n是迭代的次数
        :return: 衰减后的半径
        """
        return torch.tensor(self.r0) * torch.exp(-n / (torch.tensor(self.t) / torch.log(torch.tensor(self.r0))))

    # 学习效率的衰减函数
    def learn_rate(self, n):
        """
        :param n: 迭代的次数
        :return: 学习率
        """
        return torch.tensor(self.l0) * torch.exp(-n / (torch.tensor(self.t) / torch.log(torch.tensor(5.0))))

    # 计算输入与权重之间的欧式距离，返回一个数组
    def distEclud(self, x):
        # result = torch.tensor([]).cuda()
        result = torch.norm(x - self.weights, dim=1)
        # for w in self.weights:
        #     w = w.cuda()
        #     d = torch.norm(x - w)
        #     result = torch.cat([result.clone(), d.unsqueeze(0)], dim=0)
        # # result = torch.tensor(dist)
        return result

    # 计算一组向量y到向量x的欧式距离，返回一个数组
    def distEclud_(self, x, y):
        # dist = []
        dist = torch.norm(x[1] - y, dim=1)
        # for w in y:
        #     d = np.linalg.norm(x[1] - w)
        #     dist.append(d)
        return dist  # np.array(dist)

    def save(self, path):  # 保存权重。path使用后缀.pth文件
        torch.save(self.weights.to(torch.device('cpu')), path)

    def load(self, path):  # 加载权重.pth文件
        self.weights = torch.load(path)


class DentateGyrus_fuzzy():
    """
    一个一步完成（自带多次迭代的）自组织特征映射网络，接收（自组织）来自EC2的投射（一维）
    """

    def __init__(self, re=100, weight_init='eq', win_num=10):
        self.win_num = win_num  # 获胜神经元数量
        self.weight_init = weight_init  # 权重初始化方式
        self.M = 1  # 每个数据迭代次数
        self.n = 0  # 迭代计数
        self.t = 40  # todo:时间常数 合理？
        self.r0 = neural_num / 2  # 初始半径
        self.l0 = 0.1  # 初始学习率
        self.neural_num = neural_num  # 神经元数量
        self.input_num = dg_input  # 输入维度
        self.weights = self.init_weights()  # 初始化权重
        self.grid = self.init_grid()
        self.re = re  # 自循环次数（暂时不用）
        self.peak_list = torch.zeros((10, 9))
        self.c = 0  # 计数
        self.class_num = 10
        print('DG加载完成')

    # 输出层网格的初始化（每个节点制定网格中的坐标）
    def init_grid(self):
        k = 0
        grid = np.zeros((self.neural_num, 1))
        for i in range(self.neural_num):
            grid[k, :] = [i]
            k = k + 1
        # print(grid)
        return grid

    # 网络权值的初始化,权值向量的维度和向量的维度是相等的
    def init_weights(self):
        torch.set_default_tensor_type(torch.FloatTensor)
        if self.weight_init == 'ra':  # 随机初始化
            weights = np.random.uniform(0, 1.0 / self.input_num, (self.neural_num, self.input_num))
            weights = weights.astype(np.float32)
        elif self.weight_init == 'eq':  # 统一初始化
            weights = [[1.0 / self.input_num for i in range(self.input_num)] for _ in range(self.neural_num)]
        else:  # 统一初始化
            weights = [[1.0 / self.input_num for i in range(self.input_num)] for _ in range(self.neural_num)]
        # weights = np.array(weights)
        weights = torch.tensor(weights)
        return weights

    def train(self, x, epoch, class_i, major_i):  #
        self.weights = self.weights.cuda()
        for i in range(len(self.weights)):
            if self.weights[i].max() == self.weights[i].min():
                self.weights[i] = self.weights[i]
            else:
                self.weights[i] = (self.weights[i] - torch.min(self.weights[i])) / (
                        torch.max(self.weights[i]) - torch.min(self.weights[i]))
        # x = torch.zeros_like(sample)
        # 半径与学习率
        self.n = epoch
        r = self.radius(self.n)
        # print("r:", r)
        # rate = self.learn_rate(self.n)
        # print(rate)

        # x归一化
        # x = F.normalize(x, p=1)
        if x.max() == x.min():
            x = x
        else:
            x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))
        # assert x.min() > -1000

        # 计算每个权值向量与x的欧几里得距离,根据最距离小化原则,找到获胜神经元
        dists = self.distEclud(x)
        rate = self.learn_rate(self.n, dists.min())
        # print(rate)
        # print(dists)
        # index = dists.argmin()
        # 找到前1个神经元的坐标作为获胜神经元
        index_list = torch.argsort(dists)
        index_win = index_list[0]
        # print(r, ':', index_win)
        index = index_win
        # index = int(torch.ceil(index))
        # print('index:', index)
        pi = class_i
        pj = major_i
        self.peak_list[pi, pj] = index  #
        # self.c = self.c + 1

        # 获胜神经元在输出网格中的位置（坐标）
        d1 = 1
        d2 = index
        # 计算网格中其他神经元到激活神经元的侧向距离
        dist2 = self.distEclud_(torch.tensor([d1, d2]), self.grid)
        # 获取拓扑邻域有效半径内的神经元索引
        # dist2 < r,得到一个布尔值数组
        # nonzero()返回数组中为真的索引
        index2 = (torch.tensor(dist2).cuda() < r).nonzero()
        # print('index2:',len(index2))

        # 更新拓扑邻域，有效半径内神经元的权值
        self.weights = self.weights.cuda()
        for j in index2:
            self.weights[j, :] = self.weights[j, :] + rate * (x - self.weights[j, :])
            if self.weights[j].max() == self.weights[j].min():
                self.weights[j] = self.weights[j]
            else:
                self.weights[j] = (self.weights[j] - torch.min(self.weights[j])) / (
                        torch.max(self.weights[j]) - torch.min(self.weights[j]))
        # assert self.weights.min() > -1000

        # todo：约束权值在-1,1之间(归一化),显存增加发生在此处
        # self.weights = self.weights / torch.max(self.weights)
        # self.weights = F.normalize(self.weights, p=1)
        # for i in range(len(self.weights)):
        #     # print(i, ":", self.weights[i, :])
        #     self.weights[i, :] = self.weights[i, :] / torch.max(self.weights[i, :])
        #     # print(i, ":", self.weights[i, :])

        # 计算输出向量
        # output = []
        # output = torch.matmul(self.weights, x)
        output = torch.cosine_similarity(self.weights, x)
        # for i in range(len(self.weights)):
        #     oi = x @ self.weights[i, :]
        #     output.append(oi)
        # assert output.max() > 0, x
        return output, self.weights, self.peak_list

    def test(self, x):
        self.weights = self.weights.cuda()
        x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))
        # if x.max() == x.min():
        #     x = x
        # else:
        #     x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))
        # assert x.min() > -1000
        # 计算输出向量
        # output = []
        # output = torch.matmul(self.weights, x)
        output = torch.cosine_similarity(self.weights, x)
        # for i in range(len(self.weights)):
        #     oi = x @ self.weights[i, :]
        #     output.append(oi)
        #     # print("oi:",oi)
        # assert self.weights.min() > -1000
        return output, self.weights, self.peak_list

    # 拓扑邻域半径衰减函数
    def radius(self, n):
        """
        :param n: n是迭代的次数
        :return: 衰减后的半径
        """
        # return torch.tensor(self.r0) * torch.exp(-n / (torch.tensor(self.t) / torch.log(torch.tensor(self.r0))))
        return torch.tensor(40) * torch.exp(-n / (torch.tensor(self.t) / torch.log(torch.tensor(self.r0))))

    # 学习效率的衰减函数
    def learn_rate(self, n, dists):
        """
        :param n: 迭代的次数
        :return: 学习率
        """
        n = 5 / dists  # n和dists应该是反比
        return torch.tensor(self.l0) * torch.exp(-n / (torch.tensor(self.t) / torch.log(torch.tensor(5.0))))
        # return torch.tensor(d) * torch.exp(-n / (torch.tensor(self.t) / torch.log(torch.tensor(5.0))))

    # 计算输入与权重之间的欧式距离，返回一个数组
    def distEclud(self, x):
        # result = torch.tensor([]).cuda()
        result = torch.norm(x - self.weights, dim=1)
        # for w in self.weights:
        #     w = w.cuda()
        #     d = torch.norm(x - w)
        #     result = torch.cat([result.clone(), d.unsqueeze(0)], dim=0)
        # # result = torch.tensor(dist)
        return result

    # 计算一组向量y到向量x的欧式距离，返回一个数组
    def distEclud_(self, x, y):
        # dist = []
        dist = torch.norm(x[1] - y, dim=1)
        # for w in y:
        #     d = np.linalg.norm(x[1] - w)
        #     dist.append(d)
        return dist  # np.array(dist)

    def save(self, path):  # 保存权重。path使用后缀.pth文件
        torch.save(self.weights.to(torch.device('cpu')), path)

    def load(self, path):  # 加载权重.pth文件
        self.weights = torch.load(path)


class CA3_DHNN:
    def __init__(self):
        self.node_nums = ca3_size
        self.W = torch.zeros((self.node_nums, self.node_nums)).cuda()
        self.W_derta = torch.zeros((self.node_nums, self.node_nums)).cuda()

    # method 1: calculate the weights directly
    def learn(self, Vs_in):  # [[pattern],[]]
        Vs = Vs_in.unsqueeze(0)
        Vs_ = Vs.transpose(0, 1)
        Vs = 2 * Vs - 1
        Vs_ = 2 * Vs_ - 1
        self.W_derta = Vs_ * Vs
        for i in range(self.node_nums):
            self.W_derta[i, i] = 0
        self.W = self.W + self.W_derta
        # print(self.W)
        return Vs_in

    # self.learnW(Vs) # method 2: learn weights by Hebb rule
    def learnW(self, Vs):
        for i in range(100):
            for j in range(len(Vs)):
                for c in range(len(Vs[j])):
                    for r in range(len(Vs[j])):
                        if c != r:
                            if Vs[j][c] == Vs[j][r]:
                                self.W[c, r] += 0.1
                            else:
                                self.W[c, r] -= 0.1
        print(self.W)
        return Vs

    def fit(self, v, bias, freq):
        """

        :param v: 输入的查询编码
        :param bias:
        :return:
        """
        bias = bias[freq * 1738:(freq + 1) * 1738]
        new_v = torch.zeros(len(v)).cuda()
        indexs = range(len(v))
        while torch.sum(torch.abs(new_v - v)) != 0:  # 检查是否已经收敛到模式，将本次的v与上一次的v作比较
            new_v = copy.deepcopy(v)  # 记录上次的v
            # new_v = v  # 这里需要时深拷贝
            for i in indexs:
                temp = torch.matmul(v, self.W[:, i]) + bias[i]  # i神经元的全部输入加偏置
                if temp > 0:
                    v[i] = 1
                elif temp < 0:
                    v[i] = 0
                elif temp == 0:
                    v[i] = v[i]
        return v


class CA3(nn.Module):
    def __init__(self):
        super(CA3, self).__init__()
        self.object = nn.Linear(in_features=ca3_y_size, out_features=ca3_r_size)
        self.hop = Hopfield(input_size=ca3_r_size, output_size=ca3_size)
        # , hidden_size=90, pattern_size=ca3_y_size
        print('CA3加载完成')

    def forward(self, y, r, v):
        y = (y - torch.min(y)) / (torch.max(y) - torch.min(y))
        r = (r - torch.min(r)) / (torch.max(r) - torch.min(r))
        v = (v - torch.min(v)) / (torch.max(v) - torch.min(v))
        y = y.unsqueeze(0).unsqueeze(0)
        r = r.unsqueeze(0).unsqueeze(0)
        v = v.unsqueeze(0).unsqueeze(0)
        # input:(stored pattern(tensor),state pattern(tensor),pattern_projection(tensor)(label))
        y = self.object(y)
        v = self.object(v)
        input = tuple([y, r, v])
        # print('input:', input)
        # data = data.cuda()
        output = self.hop(input=input)
        # output = output / torch.max(output)
        return output


class CA3_HL(nn.Module):
    def __init__(self):
        super(CA3_HL, self).__init__()
        self.object = nn.Linear(in_features=ca3_y_size, out_features=ca3_r_size)
        self.hop = HopfieldLayer(input_size=ca3_r_size, output_size=ca3_size)
        # , hidden_size=90, pattern_size=ca3_y_size
        print('CA3加载完成')

    def forward(self, y, r, v):
        y = (y - torch.min(y)) / (torch.max(y) - torch.min(y))
        # r = (r - torch.min(r)) / (torch.max(r) - torch.min(r))
        # v = (v - torch.min(v)) / (torch.max(v) - torch.min(v))
        y = y.unsqueeze(0).unsqueeze(0)
        # r = r.unsqueeze(0).unsqueeze(0)
        # v = v.unsqueeze(0).unsqueeze(0)
        y = self.object(y)
        # v = self.object(v)
        # input = tuple([y, r, v])
        # print('input:', input)
        # data = data.cuda()
        output = self.hop(input=y)
        output = output / torch.max(output)
        return output


class CA3_HP(nn.Module):
    def __init__(self):
        super(CA3_HP, self).__init__()
        self.object = nn.Linear(in_features=ca3_y_size, out_features=ca3_r_size)
        self.hop = HopfieldPooling(input_size=ca3_r_size, output_size=ca3_size)
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax()
        # , hidden_size=90, pattern_size=ca3_y_size
        print('CA3加载完成')

    def forward(self, y, r, v):
        # y = (y - torch.min(y)) / (torch.max(y) - torch.min(y))
        if r.max() == r.min():
            r = r
        else:
            r = (r - torch.min(r)) / (torch.max(r) - torch.min(r))
        # assert r.max() > -10000, f"{r.max()}"
        # v = (v - torch.min(v)) / (torch.max(v) - torch.min(v))
        # y = y.unsqueeze(0).unsqueeze(0)
        r = r.unsqueeze(0).unsqueeze(0)
        # v = v.unsqueeze(0).unsqueeze(0)
        # y = self.object(y)
        # v = self.object(v)
        # input = tuple([y, r, v])
        # print('input:', input)
        # data = data.cuda()
        output = self.hop(input=r)
        # output = self.softmax(output)
        # output = output / torch.max(output)
        # assert output.max() > -100000, f"output.max():{output.max()}"
        return output


class CA1(nn.Module):
    def __init__(self):
        super(CA1, self).__init__()
        self.in_f = ca3_size + ec3_neural_num
        self.ca1 = nn.Sequential(
            nn.Linear(self.in_f, ca1_num),
            nn.ReLU()
        )
        print('CA1加载完成')

    def forward(self, x_ca3, x_ec3):
        x_ca3 = x_ca3.squeeze(0)
        x = torch.cat([x_ca3, x_ec3], dim=1)
        output = self.ca1(x)
        return output


class CA1_(nn.Module):  # 无EC3输入的CA1
    def __init__(self):
        super(CA1_, self).__init__()
        self.in_f = ca3_size
        self.ca1 = nn.Sequential(
            nn.Linear(self.in_f, ca1_num),
            nn.ReLU()
        )
        print('CA1_加载完成')

    def forward(self, x_ca3, x_ec3):
        x_ca3 = x_ca3.squeeze(0)
        x = x_ca3
        output = self.ca1(x)
        return output


class CA1_Attention(nn.Module):
    def __init__(self, emb_size=16, num_heads=1, dropout=0):
        super(CA1_Attention, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.kv = nn.Linear(emb_size, emb_size * 2)  # 将输入a1234...映射为qkv1234...,一个patch是16*16*3个像素信息
        self.q = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)  # 以dropout的概率将元素置为0
        self.projection = nn.Linear(emb_size, emb_size)
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=1, padding=1)  # 保持原特征尺寸的池化
        self.flatten = nn.Flatten()
        print(f'CA1加载完成, emb size:{self.emb_size}')

    def pool_att(self, x, fbox):
        x_2D = x.reshape((1, -1, fbox, fbox))
        x_pooling_ = self.pooling(x_2D)
        x_pooling = x_pooling_[:, :, :fbox, :fbox]
        x_pooling = x_pooling.reshape(1, -1, fbox * fbox)
        return x_pooling

    def forward(self, x_ca3, x_ec3, fbox=None, mask=None):
        x_ca3, label_ca3 = x_ca3[:, :, :-10], x_ca3[:, :, -10:]
        x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
        x_ca3 = torch.reshape(x_ca3, (1, -1, self.emb_size))
        x_ec3 = x_ec3.unsqueeze(0)
        x_ec3 = torch.reshape(x_ec3, (1, -1, self.emb_size))
        # kv = self.kv(x_ca3)
        # q = self.q(x_ec3)
        v = x_ca3
        # 转换成二维池化
        k = self.pool_att(x_ca3, fbox)
        q = self.pool_att(x_ec3, fbox)

        # 在此处计算对位相似度
        # 计算对位数量
        att_out = torch.tensor([]).cuda()
        step = len(q[0])
        for i in range(step):
            k_i = k[0][i]
            q_i = q[0][i]
            v_i = v[0][i]
            if torch.sum(k_i) == 0:
                k_i = k_i
            else:
                k_i = k_i / torch.sum(k_i)
            if torch.sum(q_i) == 0:
                q_i_ = q_i
            else:
                q_i_ = q_i / torch.sum(q_i)
            assert -100 < q_i_.max()
            att_score = cosine_similarity(k_i, q_i_)
            v_out = v_i * att_score
            assert -100 < v_out.max()
            att_out = torch.cat([att_out, v_out], dim=0)
        att_out = torch.reshape(att_out, (1, -1))

        # 处理label
        if torch.sum(label_ec3) < 1:  # 在测试中翻转0为1
            label_ec3 = torch.ones(label_ec3.shape)
        label_ca1 = label_ec3 * label_ca3
        assert -100 < att_out.max()
        return att_out, label_ca1


class CA1_Attention_4(nn.Module):  # 适用于main4的CA1
    def __init__(self, emb_size=7 * 7, num_heads=1, dropout=0):
        super(CA1_Attention_4, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.kv = nn.Linear(emb_size, emb_size * 2)  # 将输入a1234...映射为qkv1234...,一个patch是16*16*3个像素信息
        self.k = nn.Linear(emb_size, emb_size)
        self.q = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)  # 以dropout的概率将元素置为0
        self.projection = nn.Linear(emb_size, emb_size)
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=1, padding=1)  # 保持原特征尺寸的池化
        self.flatten = nn.Flatten()
        print(f'CA1加载完成, emb size:{self.emb_size}')

    def pool_att(self, x, fbox):
        x_2D = x.reshape((1, -1, fbox, fbox))
        x_pooling_ = self.pooling(x_2D)
        x_pooling = x_pooling_[:, :, :fbox, :fbox]
        x_pooling = x_pooling.reshape(1, -1, fbox * fbox)
        return x_pooling

    def forward(self, x_ca3, x_ec3, fbox=None, mask=None):
        x_ca3, label_ca3 = x_ca3[:, :, :-10], x_ca3[:, :, -10:]  # 注意维度变换
        x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
        x_ca3 = torch.reshape(x_ca3, (1, -1, self.emb_size))
        x_ec3 = x_ec3.unsqueeze(0)
        x_ec3 = torch.reshape(x_ec3, (1, -1, self.emb_size))
        k = self.k(x_ca3)
        q = self.q(x_ec3)
        v = x_ca3
        # 转换成二维池化
        k = self.pool_att(k, fbox)
        q = self.pool_att(q, fbox)

        # 在此处计算对位相似度
        # 计算对位数量
        att_out = torch.tensor([]).cuda()
        step = len(q[0])
        for i in range(step):
            k_i = k[0][i]
            q_i = q[0][i]
            v_i = v[0][i]
            # 对kq做归一化
            if torch.sum(k_i) == 0:
                k_i = k_i
            else:
                k_i = k_i / torch.sum(k_i)
            if torch.sum(q_i) == 0:
                q_i_ = q_i
            else:
                q_i_ = q_i / torch.sum(q_i)
            att_score = cosine_similarity(k_i, q_i_)
            v_out = v_i * att_score
            att_out = torch.cat([att_out, v_out], dim=0)
        att_out = torch.reshape(att_out, (1, -1))

        # 处理label
        if torch.sum(label_ec3) < 1:  # 在测试中翻转0为1
            label_ec3 = torch.ones(label_ec3.shape)
        label_ca1 = label_ec3 * label_ca3
        return att_out, label_ca1


class CA1_Attention_5(nn.Module):  # 适用于main4的CA1
    def __init__(self, emb_size=7 * 7, num_heads=1, dropout=0):
        super(CA1_Attention_5, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.kv = nn.Linear(emb_size, emb_size * 2)  # 将输入a1234...映射为qkv1234...,一个patch是16*16*3个像素信息
        self.k = nn.Linear(emb_size, emb_size)
        self.q = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)  # 以dropout的概率将元素置为0
        self.projection = nn.Linear(emb_size, emb_size)
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=1, padding=1)  # 保持原特征尺寸的池化
        self.flatten = nn.Flatten()
        print(f'CA1加载完成, emb size:{self.emb_size}')

    def pool_att(self, x, fbox):
        x_2D = x.reshape((1, -1, fbox, fbox))
        x_pooling_ = self.pooling(x_2D)
        x_pooling = x_pooling_[:, :, :fbox, :fbox]
        x_pooling = x_pooling.reshape(1, -1, fbox * fbox)
        return x_pooling

    def forward(self, x_ca3, x_ec3, fbox=None, mask=None):
        x_ca3, label_ca3 = x_ca3[:, :, :-10], x_ca3[:, :, -10:]  # 注意维度变换
        x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
        x_ca3 = torch.reshape(x_ca3, (1, -1, self.emb_size))
        x_ec3 = x_ec3.unsqueeze(0)
        x_ec3 = torch.reshape(x_ec3, (1, -1, self.emb_size))
        # k = self.k(x_ca3)
        # q = self.q(x_ec3)
        k = x_ca3
        q = x_ec3
        v = x_ca3
        # 转换成二维池化
        k = self.pool_att(k, fbox)
        q = self.pool_att(q, fbox)

        # 在此处计算对位相似度
        # 计算对位数量
        att_out = torch.tensor([]).cuda()
        step = len(q[0])
        for i in range(step):
            k_i = k[0][i]
            q_i = q[0][i]
            v_i = v[0][i]
            # 对kq做归一化
            if torch.sum(k_i) == 0:
                k_i = k_i
            else:
                k_i = k_i / torch.sum(k_i)
            if torch.sum(q_i) == 0:
                q_i_ = q_i
            else:
                q_i_ = q_i / torch.sum(q_i)
            # att_score = cosine_similarity(k_i, q_i_)  # 余弦相似度
            att_score = torch.sqrt(torch.sum((k_i - q_i_) ** 2, dim=0, keepdim=True))  # 欧式距离
            # print(att_score)
            if att_score < 0.03:  # 相似
                v_out = v_i * (1 - att_score) + q_i_ * att_score
            else:
                v_out = q_i_
            att_out = torch.cat([att_out, v_out], dim=0)
        att_out = torch.reshape(att_out, (1, -1))

        # 处理label
        if torch.sum(label_ec3) < 1:  # 在测试中翻转0为1
            label_ec3 = torch.ones(label_ec3.shape)
        label_ca1 = label_ec3 * label_ca3
        return att_out, label_ca1


class CA1_Attention_6(nn.Module):  # 适用于main9的CA1
    def __init__(self, emb_size=7 * 7, num_heads=1, dropout=0):
        super(CA1_Attention_6, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.kv = nn.Linear(emb_size, emb_size * 2)  # 将输入a1234...映射为qkv1234...,一个patch是16*16*3个像素信息
        self.k = nn.Linear(emb_size, emb_size)
        self.q = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)  # 以dropout的概率将元素置为0
        self.projection = nn.Linear(emb_size, emb_size)
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=1, padding=1)  # 保持原特征尺寸的池化
        self.flatten = nn.Flatten()
        print(f'CA1加载完成, emb size:{self.emb_size}')

    def pool_att(self, x, fbox):
        x_2D = x.reshape((1, -1, fbox, fbox))
        x_pooling_ = self.pooling(x_2D)
        x_pooling = x_pooling_[:, :, :fbox, :fbox]
        x_pooling = x_pooling.reshape(1, -1, fbox * fbox)
        return x_pooling

    def forward(self, x_ca3, x_ec3, fbox=None):
        x_ca3, label_ca3 = x_ca3[:, :, :-10], x_ca3[:, :, -10:]  # 注意维度变换
        x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
        x_ca3 = torch.reshape(x_ca3, (1, -1, self.emb_size))
        x_ec3 = x_ec3.unsqueeze(0)
        x_ec3 = torch.reshape(x_ec3, (1, -1, self.emb_size))
        # k = self.k(x_ca3)
        # q = self.q(x_ec3)
        k = x_ca3
        q = x_ec3
        v = x_ca3
        # 转换成二维池化
        k = self.pool_att(k, fbox)
        q = self.pool_att(q, fbox)
        #
        k = k.unsqueeze(0)
        q = q.unsqueeze(0)
        v = v.unsqueeze(0)
        energy = torch.einsum('bhqd, bhkd -> bhqk', q, k)  # 爱因斯坦求和约定表示的q*kT
        scaling = self.emb_size ** (1 / 2)
        att = F.softmax(energy, dim=-1) / scaling  # todo
        # att = F.softmax(energy / scaling, dim=-1)
        att = self.att_drop(att)  #
        out = torch.einsum('bhal, bhlv -> bhav', att, v)  # att*v得到最终结果
        out = rearrange(out, 'b h n d -> b n (h d)')
        att_out = self.projection(out)  # FC
        # 处理label
        if torch.sum(label_ec3) < 1:  # 在测试中翻转0为1
            label_ec3 = torch.ones(label_ec3.shape)
        label_ca1 = label_ec3 * label_ca3
        att_out = att_out.reshape((1, -1))
        return att_out, label_ca1


class CA1_Attention_7(nn.Module):  #
    def __init__(self, emb_size=7 * 7, num_heads=1, dropout=0):
        super(CA1_Attention_7, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.kv = nn.Linear(emb_size, emb_size * 2)  # 将输入a1234...映射为qkv1234...,一个patch是16*16*3个像素信息
        self.k = nn.Linear(emb_size, emb_size)
        self.q = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)  # 以dropout的概率将元素置为0
        self.projection = nn.Linear(emb_size, emb_size)
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=1, padding=1)  # 保持原特征尺寸的池化
        self.flatten = nn.Flatten()
        print(f'CA1加载完成, emb size:{self.emb_size}')

    def pool_att(self, x, fbox):
        x_2D = x.reshape((1, -1, fbox, fbox))
        x_pooling_ = self.pooling(x_2D)
        x_pooling = x_pooling_[:, :, :fbox, :fbox]
        x_pooling = x_pooling.reshape(1, -1, fbox * fbox)
        return x_pooling

    def forward(self, x_ca3, x_ec3, fbox=None, mask=None):
        x_ca3, label_ca3 = x_ca3[:, :, :-10], x_ca3[:, :, -10:]  # 注意维度变换
        x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
        x_ca3 = torch.reshape(x_ca3, (1, -1, self.emb_size))
        x_ec3 = x_ec3.unsqueeze(0)
        x_ec3 = torch.reshape(x_ec3, (1, -1, self.emb_size))
        k = self.k(x_ca3)
        q = self.q(x_ec3)
        v = x_ca3
        # 转换成二维池化
        k = self.pool_att(k, fbox)
        q = self.pool_att(q, fbox)

        # 在此处计算对位相似度
        # 计算对位数量
        att_out = torch.tensor([]).cuda()
        step = len(q[0])
        for i in range(step):
            k_i = k[0][i]
            q_i = q[0][i]
            v_i = v[0][i]
            # 对kq做归一化
            if torch.sum(k_i) == 0:
                k_i = k_i
            else:
                k_i = k_i / torch.sum(k_i)
            if torch.sum(q_i) == 0:
                q_i_ = q_i
            else:
                q_i_ = q_i / torch.sum(q_i)
            att_score = cosine_similarity(k_i, q_i_)
            v_out = v_i * att_score
            att_out = torch.cat([att_out, v_out], dim=0)
        att_out = torch.reshape(att_out, (1, -1))

        # 处理label
        if torch.sum(label_ec3) < 1:  # 在测试中翻转0为1
            label_ec3 = torch.ones(label_ec3.shape)
        label_ca1 = label_ec3 * label_ca3
        return att_out, label_ca1


class CA1_mlp(nn.Module):
    def __init__(self):
        super(CA1_mlp, self).__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_channels=9, out_channels=16, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels=32, out_channels=9, kernel_size=3, stride=1, padding=1),
        )
        self.relu = nn.ReLU()

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = out + identity
        out = self.relu(out)
        return out


class CA1_UNet(nn.Module):
    def __init__(self, n_channels=9, n_classes=9, bilinear=False):
        super(CA1_UNet, self).__init__()
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.bilinear = bilinear

        self.inc = (DoubleConv(n_channels, 64))
        self.down1 = (Down(64, 128))
        self.down2 = (Down(128, 256))
        self.down3 = (Down(256, 512))
        factor = 2 if bilinear else 1
        self.down4 = (Down(512, 1024 // factor))
        self.up1 = (Up(1024, 512 // factor, bilinear))
        self.up2 = (Up(512, 256 // factor, bilinear))
        self.up3 = (Up(256, 128 // factor, bilinear))
        self.up4 = (Up(128, 64, bilinear))
        self.outc = (OutConv(64, n_classes))

    def forward(self, x):
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)
        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        logits = self.outc(x)
        return logits

    def use_checkpointing(self):
        self.inc = torch.utils.checkpoint(self.inc)
        self.down1 = torch.utils.checkpoint(self.down1)
        self.down2 = torch.utils.checkpoint(self.down2)
        self.down3 = torch.utils.checkpoint(self.down3)
        self.down4 = torch.utils.checkpoint(self.down4)
        self.up1 = torch.utils.checkpoint(self.up1)
        self.up2 = torch.utils.checkpoint(self.up2)
        self.up3 = torch.utils.checkpoint(self.up3)
        self.up4 = torch.utils.checkpoint(self.up4)
        self.outc = torch.utils.checkpoint(self.outc)


class CA1_CNN(nn.Module):
    def __init__(self):
        super(CA1_CNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels=9, out_channels=32, kernel_size=3),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3),
            nn.ReLU(),
            nn.Conv2d(64, 16, 3),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(2304, 2048),
            nn.ReLU(),
            # nn.Dropout(0.5),  #
            nn.Linear(2048, 2048),
            nn.ReLU(),
            # nn.Dropout(0.5),  #
            nn.Linear(2048, 9)
        )

    def forward(self, x):
        out = self.cnn(x)
        return out


class Subiculum(nn.Module):
    def __init__(self):
        super(Subiculum, self).__init__()
        self.in_f = ca1_num + ec3_neural_num
        self.sub = nn.Sequential(
            nn.Linear(self.in_f, sub_neural_num),
            nn.ReLU()
        )
        print('SUB加载完成', f'输入{self.in_f},输出{sub_neural_num}')

    def forward(self, x_ca1, x_ec3):
        # x_ca1 = torch.reshape(x_ca1, ((1, -1)))
        x_ec3 = torch.reshape(x_ec3, (1, -1))
        x = torch.cat([x_ca1, x_ec3], dim=1)
        output = self.sub(x)
        return output


def Subiculum_add(x_ca1, ca1_label, x_ec3):
    x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
    x_sub = x_ca1 + x_ec3
    label_sub = ca1_label + label_ec3
    assert -10000 < x_sub.max(), f"{x_sub.max()}"
    return x_sub, label_sub


class Subiculum_(nn.Module):
    def __init__(self):
        super(Subiculum_, self).__init__()
        self.in_f = ca1_num
        self.sub = nn.Sequential(
            nn.Linear(self.in_f, sub_neural_num),
            nn.ReLU()
        )
        print('SUB_加载完成')

    def forward(self, x_ca1, x_ec3):
        output = self.sub(x_ca1)
        return output


class Subiculum_att(nn.Module):
    def __init__(self):
        super(Subiculum_att, self).__init__()
        self.in_f = ca1_num
        self.sub = nn.Sequential(
            nn.Linear(self.in_f, sub_neural_num),
            nn.ReLU()
        )
        print('SUB_加载完成')

    def forward(self, x_ca1, x_ec3):
        output = self.sub(x_ca1)
        return output


def Subiculum_ther(x_ca1, ca1_label, x_ec3):
    x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
    x_sub = x_ca1 + x_ec3
    label_sub = ca1_label + label_ec3
    assert -10000 < x_sub.max(), f"{x_sub.max()}"
    return x_sub, label_sub


def put_colour(txt, color=None):
    if color == 'red':
        result = f"\033[31m{txt}\033[0m"
    elif color == 'green':
        result = f"\033[32m{txt}\033[0m"
    elif color == 'yellow':
        result = f"\033[33m{txt}\033[0m"
    elif color == 'blue':
        result = f"\033[34m{txt}\033[0m"
    elif color == 'violet':
        result = f"\033[35m{txt}\033[0m"
    elif color == 'cyan':
        result = f"\033[36m{txt}\033[0m"
    elif color == 'gray':
        result = f"\033[37m{txt}\033[0m"
    elif color == 'black':
        result = f"\033[30m{txt}\033[0m"
    else:
        result = txt
    return result


class SUB_mmatt(nn.Module):  #
    def __init__(self, emb_size=18 * 18, num_heads=1, dropout=0):
        super(SUB_mmatt, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.kv = nn.Linear(emb_size, emb_size * 2)  # 将输入a1234...映射为qkv1234...,一个patch是16*16*3个像素信息
        self.k = nn.Linear(emb_size, emb_size)
        self.q = nn.Linear(emb_size, emb_size)
        self.att_drop = nn.Dropout(dropout)  # 以dropout的概率将元素置为0
        self.projection = nn.Linear(emb_size, emb_size)
        self.pooling = nn.AvgPool2d(kernel_size=2, stride=1, padding=1)  # 保持原特征尺寸的池化
        self.flatten = nn.Flatten()
        print(f'CA1加载完成, emb size:{self.emb_size}')

    def pool_att(self, x, fbox):
        x_2D = x.reshape((1, -1, fbox, fbox))
        x_pooling_ = self.pooling(x_2D)
        x_pooling = x_pooling_[:, :, :fbox, :fbox]
        x_pooling = x_pooling.reshape(1, -1, fbox * fbox)
        return x_pooling

    def forward(self, x_ca1, x_ec3, fbox=None, mask=None):
        x_ca1 = x_ca1  # 注意维度变换
        x_ec3 = x_ec3
        x_ca1 = torch.reshape(x_ca1, (1, -1, self.emb_size))
        x_ec3 = x_ec3.unsqueeze(0)
        x_ec3 = torch.reshape(x_ec3, (1, -1, self.emb_size))
        # k = self.k(x_ca3)
        # q = self.q(x_ec3)
        k = x_ca1
        q = x_ec3
        v = x_ca1
        # 转换成二维池化
        k = self.pool_att(k, fbox)
        q = self.pool_att(q, fbox)

        # 在此处计算对位相似度
        # 计算对位数量
        att_out = torch.tensor([]).cuda()
        att_out_ = torch.tensor([]).cuda()
        att_sc_list = []
        step = len(q[0])
        site_fea = [-1, None, 10000]
        for i in range(step):
            k_i = k[0][i]
            q_i = q[0][i]
            v_i = v[0][i]
            # 对kq做归一化
            if torch.sum(k_i) == 0:
                k_i = k_i
            else:
                k_i = k_i / torch.sum(k_i)
            if torch.sum(q_i) == 0:
                q_i_ = q_i
            else:
                q_i_ = q_i / torch.sum(q_i)
            att_score = cosine_similarity(k_i, q_i_)  # 余弦相似度
            # att_score = torch.sqrt(torch.sum((k_i - q_i_) ** 2, dim=0, keepdim=True))  # 欧式距离
            att_sc_list.append(att_score)
            att_out_ = torch.cat(
                [att_out_, q_i_.reshape((1, 324)) * (1 - att_score) + k_i.reshape((1, 324)) * att_score], dim=0)
            # print(att_score)
            if att_score < 0.6:  # 不相似的特征替换为EC3
                att_out = torch.cat([att_out, q_i_.reshape((1, 324))], dim=0)
                # print('<<$$$>>', att_score, i)
                # print(put_colour(f'<<$$$>> {att_score} {i}', color='blue'))
            else:
                att_out = torch.cat([att_out, k_i.reshape((1, 324))], dim=0)
                # print('<<***>>', att_score, i)
            # print(att_score)
            if site_fea[2] > att_score:
                # if torch.sum(site_fea[1]) == 1:
                #     continue
                site_fea[0] = i
                site_fea[1] = v_i
                site_fea[2] = att_score
        q[0][site_fea[0]] = site_fea[1]  # 将记忆对感觉的影响替换到EC3的输出上作为SUB输出
        att_out = att_out.unsqueeze(0)
        att_sc_tensor = torch.tensor(att_sc_list)
        return att_out, att_sc_tensor  # q,att_out


class EC5_CC(nn.Module):
    def __init__(self):
        super(EC5_CC, self).__init__()
        self.ec5_in = 27 * 18 * 18
        self.ec5_out = ec5_neural_num
        self.ec5 = nn.Sequential(
            nn.Linear(self.ec5_in, self.ec5_out),
            nn.ReLU(),
            # nn.Dropout(0.5)
        )
        self.cc2_in = 4096 + 9 * 18 * 18
        self.cc2_out = 4096
        self.cc1_out = 10
        self.cc = nn.Sequential(
            nn.Linear(self.cc2_in, self.cc2_out),
            nn.ReLU(),
            # nn.Dropout(0.5),
            nn.Linear(self.cc2_out, self.cc1_out)
        )

    def forward(self, x_ec3, x_ca1, x_sub):
        x_ec5_in = torch.cat([x_ec3, x_ca1], dim=1)
        x_ec5_in = torch.cat([x_ec5_in, x_sub.reshape(1, 9, 18, 18)], dim=1).reshape((1, 27 * 18 * 18))
        x_ec5 = self.ec5(x_ec5_in.squeeze(0))  # EC5 is MLP
        x_cc_in = torch.cat([x_ec5.unsqueeze(0), x_sub.reshape(1, -1)], dim=1)
        out = self.cc(x_cc_in)
        return out


class EC5_CC_2(nn.Module):
    def __init__(self):
        super(EC5_CC_2, self).__init__()
        self.ec5_in = 9 * 18 * 18
        self.ec5_out = ec5_neural_num
        self.ec5 = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.ec5_in, self.ec5_out),
            nn.ReLU()
        )
        self.cc2_in = self.ec5_out
        self.cc2_out = 4096
        self.cc1_out = 10
        self.cc = nn.Sequential(
            nn.Linear(self.cc2_in, self.cc2_out),
            nn.ReLU(),
            nn.Linear(self.cc2_out, self.cc1_out)
        )

    def forward(self, x_ec3, x_ca1, x_sub):
        # EC3
        x_ec5_1 = self.ec5(x_ec3)  # EC5 is MLP
        out_1 = self.cc(x_ec5_1)
        # SUB
        x_ec5_2 = self.ec5(x_sub)  # EC5 is MLP
        out_2 = self.cc(x_ec5_2)
        return out_1, out_2


class SUB_EC5_CC(nn.Module):
    def __init__(self):
        super(SUB_EC5_CC, self).__init__()
        self.sub_in = (ca1_num - 10) * 2
        self.sub_out = sub_neural_num
        self.sub = nn.Sequential(
            nn.Linear(self.sub_in, self.sub_out),
            nn.ReLU()
        )
        self.ec5_in = self.sub_in + self.sub_out
        self.ec5_out = ec5_neural_num
        self.ec5 = nn.Sequential(
            nn.Linear(self.ec5_in, self.ec5_out),
            nn.ReLU()
        )
        self.cc2_in = self.sub_out + self.ec5_out + 10
        self.cc2_out = 4096
        self.cc1_out = 10
        self.cc = nn.Sequential(
            nn.Linear(self.cc2_in, self.cc2_out),
            nn.ReLU(),
            nn.Linear(self.cc2_out, self.cc1_out)
        )

    def forward(self, x_ca1, x_ec3, label_ca1):
        x1 = torch.cat([x_ca1, x_ec3[:-10].unsqueeze(0)], dim=1)  # todo:dim
        sub_out = self.sub(x1)
        x2 = torch.cat([x1, sub_out], dim=1)  # todo
        ec5_out = self.ec5(x2)
        x3 = torch.cat([sub_out, ec5_out, label_ca1.squeeze(0)], dim=1)  # todo
        output = self.cc(x3)
        return output


if __name__ == "__main__":
    DG = DentateGyrus()
    x1 = [5.0, 5, 5, 4, 5, 0, 0, 0, 0, 0, 0]
    x1 = torch.tensor(x1)
    for i in tqdm(range(10)):
        result = DG.train(x1, i)
        # print("result:", result)
        # fig = plt.figure()
        # axis = [i for i in range(len(result))]
        # plt.bar(axis, result)
        # plt.savefig(f'C:/Users/TPG/Desktop/hipnet/results/DG/1_{i}.png')
    x2 = [0.0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 5]
    x2 = torch.tensor(x2)
    for i in tqdm(range(10)):
        result = DG.train(x2, i)
        # print("result:", result)
        # fig = plt.figure()
        # axis = [i for i in range(len(result))]
        # plt.bar(axis, result)
        # plt.savefig(f'C:/Users/TPG/Desktop/hipnet/results/DG/2_{i}.png')

    # plt.show()
    x = [5.0, 5, 5, 4, 5, 0, 0, 0, 0, 0, 0]
    # x = [0, 0, 0, 0, 0, 0, 5, 5, 5, 5, 5]
    x = torch.tensor(x)
    result_test = DG.test(x)
    fig = plt.figure()
    axis = [i for i in range(len(result_test))]
    plt.bar(axis, result_test)
    # plt.show()
    print(result_test)
    # print(np.array(x) @ net.weights[4, :])
    # print(np.array(x) @ net.weights[40, :])
    # print(np.array(x) @ net.weights[80, :])
    x = np.array(x, dtype=np.float32)
    torch.set_default_tensor_type(torch.FloatTensor)  #
    x_tensor = torch.tensor([[x]]).cuda()
    y_tensor = torch.tensor([[result_test]], dtype=torch.float).cuda()
    device = torch.device(r'cuda:0' if torch.cuda.is_available() else r'cpu')
    ca3 = CA3().to(device=device)
    output = ca3(y_tensor, x_tensor, y_tensor)
    print(output)
