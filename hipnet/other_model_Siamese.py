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
    test_data_load, few_shot_data, few_shot_data_siamese
import torch, gc
import argparse
import time
import os
from modules.utils import onehot, process_tqdm, frame_handle
from tqdm import tqdm
import numpy as np
from collections import OrderedDict
import torch.nn.functional as F
from torchsummary import summary
from networks import EmbeddingNet, SiameseNet

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='FashionMNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址',
                        default='FashionMNIST', type=str)
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.001')
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址', default='D:/save_for_hipnet', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='416', type=str)
    parser.add_argument('--epoch', dest='epochs', help='模型训练轮数', default='40', type=str)  # 20,40,90
    parser.add_argument('--sleep', dest='sleep', help='睡眠时间', default='1', type=str)
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='5', type=str)

    return parser.parse_args()


def train(data, network, optimizer, loss_function, epochs=7, sleep=1, class_num=10):
    y_list = []
    network.train()
    ce_loss = []
    for epoch in tqdm(range(epochs), colour='#FF6699', position=0):
        process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
        for i, (x1, x2, y) in enumerate(process):
            if epoch == 0:
                y_list.append(y)
            process.set_description(f'第{epoch + 1}/{epochs}轮训练第{i}/{class_num}类')
            y_ = onehot(y, class_num)
            y_ = torch.tensor(y_)
            y = torch.tensor([y])

            x1 = frame_handle(x1, input_dim=224)
            x1 = torch.tensor(x1).unsqueeze(0)
            x2 = frame_handle(x2, input_dim=224)
            x2 = torch.tensor(x2).unsqueeze(0)

            x1 = x1.to(dtype=torch.float32).cuda()
            x2 = x2.to(dtype=torch.float32).cuda()
            y = y.cuda()
            output = network(x1, x2)

            # l_regularization = torch.tensor(0.).cuda()
            # for param in network.parameters():
            #     l_regularization += torch.norm(param, 1)

            loss_function_ = torch.nn.CrossEntropyLoss()
            CEloss = loss_function_(output[0], y)  # 用交叉熵作为衡量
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
            output = network(x, x)
        predict_list.append([output[0], y])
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
    traindata = few_shot_data_siamese(args.train_datafile, k=int(args.shotnum))
    testdata = test_data_load(args.test_datafile)
    # 2.加载网络
    # Step 2
    embedding_net = EmbeddingNet()
    # Step 3
    net = SiameseNet(embedding_net)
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
