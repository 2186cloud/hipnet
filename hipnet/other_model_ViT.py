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
from einops import rearrange, reduce, repeat
from einops.layers.torch import Rearrange, Reduce
from torch import Tensor
import torch.nn.functional as F

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='FashionMNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址',
                        default='FashionMNIST', type=str)
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.0001')
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址', default='D:/save_for_hipnet', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='416', type=str)
    parser.add_argument('--epoch', dest='epochs', help='模型训练轮数', default='200', type=str)  # 20,40,90
    parser.add_argument('--sleep', dest='sleep', help='睡眠时间', default='1', type=str)
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='2', type=str)

    return parser.parse_args()


class PatchEmbedding(nn.Module):
    def __init__(self, in_channel: int = 3, patch_size: int = 16, emb_size: int = 768, img_size: int = 224):
        super(PatchEmbedding, self).__init__()
        self.patch_size = patch_size
        self.projection = nn.Sequential(
            nn.Conv2d(in_channel, emb_size, kernel_size=patch_size, stride=patch_size),  # 通过768个卷积核使每个patch有768个值表示
            Rearrange('b e h w -> b (h w) e'),  # 重新指定维度,(b,14*14个token,768个h_dim)
            # nn.Linear(patch_size * patch_size * in_channel, emb_size)

        )
        self.cls_token = nn.Parameter(torch.randn(1, 1, emb_size))
        # 位置编码信息，随机初始化，然后让模型自己去学习
        self.positions = nn.Parameter(torch.randn((img_size // patch_size) ** 2 + 1, emb_size))

    def forward(self, x: Tensor):
        b = x.shape[0]
        x = self.projection(x)
        cls_tokens = repeat(self.cls_token, '() n e -> b n e', b=b)
        x = torch.cat([cls_tokens, x], dim=1)  # 不理会batch的合并，196块patch加1个cls token=197个维度来描述输入图像信息
        x += self.positions  # 每个batch上都加了一个位置编码
        return x


class MultiHeadAttention(nn.Module):
    def __init__(self, emb_size=768, num_heads=8, dropout=0):
        super(MultiHeadAttention, self).__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        self.qkv = nn.Linear(emb_size, emb_size * 3)  # 将输入a1234...映射为qkv1234...,一个patch是16*16*3个像素信息
        self.att_drop = nn.Dropout(dropout)  # 以dropout的概率将元素置为0
        self.projection = nn.Linear(emb_size, emb_size)

    def forward(self, x, mask=None):
        qkv = self.qkv(x)  # QKV矩阵，x:(b,n,16*16*3)->qkv:(b,n,16*16*3*3)->(b,n,8*96*3)
        qkv = rearrange(qkv, 'b n (h d qkv) -> (qkv) b h n d', h=self.num_heads,  # (1，197，8*96*3)->(3,1,8,197,96)
                        qkv=3)  # qkv在前面便于下一步分开它们，n为信息编码长度,d应该是2304分成qkv三份，随后分成head8份后的剩余数而已
        q, k, v = qkv[0], qkv[1], qkv[2]  # (b,h,n,d) h在前因为h是仅次于b的不相关计算划分
        energy = torch.einsum('bhqd, bhkd -> bhqk', q, k)  # 爱因斯坦求和约定表示的q*kT
        if mask is not None:
            fill_value = torch.finfo(torch.float32).min  # 一个非常大的float32型负数
            energy.mask_fill(~mask, fill_value)  # ?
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
        x += res
        return x


class FeedForwardBlock(nn.Sequential):  # 继承sequential类，可以避免重写forward方法
    def __init__(self, emb_size, expansion=4, drop_p=0.):
        super(FeedForwardBlock, self).__init__(
            nn.Linear(emb_size, expansion * emb_size),
            nn.GELU(),
            nn.Dropout(drop_p),
            nn.Linear(expansion * emb_size, emb_size)
        )


# 完整的transformer encoder块
class TransformerEncoderBlock(nn.Sequential):
    def __init__(self, emb_size=768, drop_p=0., forward_expansion=4, forward_drop_p=0., **kwargs):
        super(TransformerEncoderBlock, self).__init__(
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                MultiHeadAttention(emb_size, **kwargs),
                nn.Dropout(drop_p)
            )),
            ResidualAdd(nn.Sequential(
                nn.LayerNorm(emb_size),
                FeedForwardBlock(emb_size, expansion=forward_expansion, drop_p=forward_drop_p),
                nn.Dropout(drop_p)
            ))
        )


class TransformerEncoder(nn.Sequential):
    def __init__(self, depth=12, **kwargs):
        super(TransformerEncoder, self).__init__(*[TransformerEncoderBlock(**kwargs) for _ in range(depth)])


# 最终分类的全连接层
class ClassificationHead(nn.Sequential):
    def __init__(self, emb_size=768, n_class=10):
        super(ClassificationHead, self).__init__(
            Reduce('b n e -> b e', reduction='mean'),
            nn.LayerNorm(emb_size),
            nn.Linear(emb_size, n_class)
        )


# 将前面的class整合为一个ViT
class ViT(nn.Sequential):
    def __init__(self, in_channel=1, patch_size=16, emb_size=768, img_size=224, depth=24, n_class=10, **kwargs):
        super(ViT, self).__init__(
            PatchEmbedding(in_channel, patch_size, emb_size, img_size),
            TransformerEncoder(depth, emb_size=emb_size, **kwargs),
            ClassificationHead(emb_size, n_class)
        )


def train(data, network, optimizer, loss_function, epochs=7, sleep=1, class_num=10):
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

            # l_regularization = torch.tensor(0.).cuda()
            # for param in network.parameters():
            #     l_regularization += torch.norm(param, 1)

            loss_function_ = torch.nn.CrossEntropyLoss()
            CEloss = loss_function_(output, y)  # 用交叉熵作为衡量
            ce_loss.append(CEloss.item())

            optimizer.zero_grad()
            CEloss.backward()
            optimizer.step()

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

        x = x.to(dtype=torch.float32).cuda()
        y = y.cuda()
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert torch.cuda.is_available()
    # 1.加载数据集
    # traindata = train_data_load(args.train_datafile)
    # traindata = one_shot_data(args.train_datafile)
    traindata = few_shot_data(args.train_datafile, k=int(args.shotnum))
    testdata = test_data_load(args.test_datafile)
    # 2.加载网络
    net = ViT()
    net.cuda()
    loss_function = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(net.parameters(), lr=float(args.lr))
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
    test(testdata, net)
