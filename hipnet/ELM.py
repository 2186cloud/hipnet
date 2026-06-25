import torch
from torch import nn
from d2l import torch as d2l
import cv2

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
    parser.add_argument('--epoch', dest='epochs', help='模型训练轮数', default='50', type=str)
    parser.add_argument('--sleep', dest='sleep', help='睡眠时间', default='1', type=str)
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='3', type=str)

    return parser.parse_args()


def train(data, network, mlp, optimizer, loss_function, epochs=7, sleep=1, class_num=10):
    y_list = []
    network.train()
    ce_loss = []
    vis = OpticNerve_V1()
    for epoch in tqdm(range(epochs), colour='#FF6699', position=0):
        process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
        for i, (x, y) in enumerate(process):
            if epoch == 0:
                y_list.append(y)
            process.set_description(f'第{epoch + 1}/{epochs}轮训练第{i}/{class_num}类')
            y = torch.tensor([y])
            x = frame_handle(x, input_dim=224)
            x = torch.tensor(x).unsqueeze(0)
            x = x.to(dtype=torch.float32).cuda()
            y = y.cuda()

            x = vis.get_edge_V1(x)  # 提取边缘
            x = torch.tensor(x).unsqueeze(0).unsqueeze(0).cuda().to(torch.float32)
            output, _ = network(x)
            output = output.clone().detach()
            out = mlp(output)

            # l_regularization = torch.tensor(0.).cuda()
            # for param in network.parameters():
            #     l_regularization += torch.norm(param, 1)

            loss_function_ = torch.nn.CrossEntropyLoss()
            CEloss = loss_function_(out, y)  # 用交叉熵作为衡量
            ce_loss.append(CEloss.item())

            optimizer.zero_grad()
            CEloss.backward()
            optimizer.step()

            torch.cuda.empty_cache()

    ce_loss = torch.tensor(ce_loss)
    torch.save(ce_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ce_loss_resnet')
    print(y_list)


def save_model():
    savename = f'model_{time.time()}.pth'
    savepath = os.path.join(args.savefile, savename)
    torch.save(net.state_dict(), savepath)


def test(data, network, mlp):
    network.eval()
    predict_list = []
    process = process_tqdm(data)
    vis = OpticNerve_V1()
    for i, (x, y_) in enumerate(process):
        fsave = []
        # if i == 400:  # 只放前4个简单调试
        #     break
        y = onehot(y_)
        y = torch.tensor(y)

        x = x.squeeze(0)
        x = np.array(x)
        x = frame_handle(x, input_dim=224)
        x = torch.tensor(x).unsqueeze(0)

        x = x.to(dtype=torch.float32).cuda()
        y = y.cuda()
        with torch.no_grad():
            x = vis.get_edge_V1(x)  # 提取边缘
            x = torch.tensor(x).unsqueeze(0).unsqueeze(0).cuda().to(torch.float32)
            output, conv = network(x)
            output = mlp(output)
            if not y_ in fsave:
                torch.save(conv, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/AlexNet/conv_{y_}')
                fsave.append(y_)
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
        # plt.imshow(x)
        # plt.show()
        # 高斯降噪
        src1 = cv2.GaussianBlur(x, (25, 25), 0, 0)
        # plt.imshow(src1)
        # plt.show()
        # 灰度处理
        # if src1.shape[2] == 3:
        #     src2 = cv2.cvtColor(src1, cv2.COLOR_BGR2GRAY)
        #     cv2.imshow('preg', src2)
        # 边缘检测
        src1 = src1.astype(np.uint8)
        lthrehlod = 50
        hthrehlod = 100
        src2 = cv2.Canny(src1, lthrehlod, hthrehlod)
        # plt.imshow(src2)
        # plt.show()
        return src2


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
        )

    def forward(self, X):
        X1 = self.model_1(X)
        X2 = self.model_2(X1)
        return X2, X1


class MLP(nn.Module):
    def __init__(self):
        super(MLP, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(6400, 4096), nn.ReLU(),
            nn.Linear(4096, 4096), nn.ReLU(),
            # 最后是输出层。由于这⾥使⽤Fashion-MNIST，所以⽤类别数为10，⽽⾮论⽂中的1000
            nn.Linear(4096, 10),
        )

    def forward(self, x):
        out = self.mlp(x)
        return out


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
    net = AlexNet()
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
