import torch.nn as nn
import torch
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import sys
import torch.nn.functional as F
from torch.optim import AdamW, Adam

sys.path.append(r'C:\Users\TPG\Desktop\hipnet\demo\hopfield-layers-master\hflayers')
from hflayers import Hopfield, HopfieldPooling, HopfieldLayer

'''
EC全部是全连接层，CA1、下托也是全连接层
'''

# 超参数设置
# 主要特征尺寸
main_size = 1728  # 1728(16);13824(64)

cc_num = 1568  # todo：暂定类脑皮质10000,实验1暂定5000,显存不够2500
# EC
ec2_projection = 192
ec2_neural_num = 11664  # 起始神经元数量，其他神经元大小以此展开设置
ec3_neural_num = 768
ec4_neural_num = 0
ec5_neural_num = 1024
ec6_neural_num = 0
# DG
dg_input = main_size
neural_num = 10 * dg_input  # DG的神经元数量,一般为EC2数量的10倍
# CA3--暂定Y为DG，R为EC
ca3_r_size = 4  # 查询R投射的维度
ca3_y_size = 6  # 模式Y投射的维度
ca3_size = 3  # CA3神经元数量
ca3_in_size = main_size
# CA1
ca1_num = ca3_size  # CA1神经元数量
# SUB
sub_neural_num = 1024


def cosine_similarity(tensor_1, tensor_2):
    normalized_tensor_1 = F.normalize(tensor_1, p=2, dim=0)
    normalized_tensor_2 = F.normalize(tensor_2, p=2, dim=0)
    cosine_sim = torch.sum(normalized_tensor_1 * normalized_tensor_2)
    return cosine_sim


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
        # y = self.object(y)
        # v = self.object(v)
        input = tuple([y, r, v])
        # print('input:', input)
        # data = data.cuda()
        output = self.hop(input=input)
        output = output / torch.max(output)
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


def Subiculum_add(x_ca1, ca1_label, x_ec3):
    x_ec3, label_ec3 = x_ec3[:-10], x_ec3[-10:]
    x_sub = x_ca1 + x_ec3
    label_sub = ca1_label + label_ec3
    assert -100 < x_sub.max()
    return x_sub, label_sub


if __name__ == "__main__":
    x1 = [0.0, 0, 0, 1]
    y1 = [5.0, 0, 0, 0]
    z1 = [1.0, 0, 0]
    x2 = [0.0, 0, 1, 0]
    y2 = [0.0, 5, 0, 0]
    z2 = [0.0, 1, 0]
    x3 = [0.0, 1, 0, 0]
    y3 = [0.0, 0, 5, 0]
    z3 = [0.0, 0, 1]

    x_1 = [0.0, 0, 0, 2]
    y_1 = [5.0, 5, 0, 0]
    x_2 = [0.0, 0, 0.1, 0]
    y_2 = [0.0, 0, 5, 0.5]

    torch.set_default_tensor_type(torch.FloatTensor)  #
    x1 = torch.tensor(x1)
    x2 = torch.tensor(x2)
    x3 = torch.tensor(x3)
    y1 = torch.tensor(y1)
    y2 = torch.tensor(y2)
    y3 = torch.tensor(y3)
    z1 = torch.tensor(z1)
    z2 = torch.tensor(z2)
    z3 = torch.tensor(z3)
    x_1 = torch.tensor(x_1)
    y_1 = torch.tensor(y_1)
    x_2 = torch.tensor(x_2)
    y_2 = torch.tensor(y_2)

    data = [[x1, y1, z1], [x2, y2, z2], [x3, y3, z3]]
    # x_tensor = torch.tensor([[x1]]).cuda()
    # y_tensor = torch.tensor([[y1]], dtype=torch.float).cuda()

    device = torch.device(r'cuda:0' if torch.cuda.is_available() else r'cpu')
    ca3 = CA3().to(device=device)
    # output = ca3(y_tensor, x_tensor, y_tensor)
    # print(output)

    optimiser = Adam(params=ca3.parameters(), lr=1e-3)
    loss_function1 = torch.nn.MSELoss()
    loss_function2 = torch.nn.CrossEntropyLoss()
    # train
    loss_l = []
    ca3.train()
    for epoch in tqdm(range(200)):
        for i, (x, y, z) in enumerate(data):
            x = x.cuda()
            y = y.cuda()
            z = z.cuda()
            output = ca3(y, x, y)
            loss = loss_function1(output, z)
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            loss_l.append(loss.item())

    # test
    ca3.eval()
    x = x1.cuda()  # 1
    y = y1.cuda()
    output = ca3(y, x, y)
    print(output.detach())
    x = x2.cuda()  # 2
    y = y2.cuda()
    output = ca3(y, x, y)
    print(output.detach())
    x = x3.cuda()  # 3
    y = y3.cuda()
    output = ca3(y, x, y)
    print(output.detach())
    x = x_1.cuda()  # t1
    y = y_1.cuda()
    output = ca3(y, x, y)
    print(output.detach())
    x = x_2.cuda()  # t2
    y = y_2.cuda()
    output = ca3(y, x, y)
    print(output.detach())

    x = [i for i in range(len(loss_l))]
    plt.plot(x, loss_l)
    plt.show()
