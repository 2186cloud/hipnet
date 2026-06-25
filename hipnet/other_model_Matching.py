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
import unittest
from collections import OrderedDict
import torch.nn.functional as F
from Classifier import Classifier
from BidirectionalLSTM import BidirectionalLSTM
from DistanceNetwork import DistanceNetwork
from AttentionalClassify import AttentionalClassify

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


class MatchingNetwork(nn.Module):
    def __init__(self, keep_prob, \
                 batch_size=100, num_channels=1, learning_rate=0.001, fce=False, num_classes_per_set=5, \
                 num_samples_per_class=1, nClasses=10, image_size=28):
        super(MatchingNetwork, self).__init__()

        """
        Builds a matching network, the training and evaluation ops as well as data augmentation routines.
        :param keep_prob: A tf placeholder of type tf.float32 denotes the amount of dropout to be used
        :param batch_size: The batch size for the experiment
        :param num_channels: Number of channels of the images
        :param is_training: Flag indicating whether we are training or evaluating
        :param rotate_flag: Flag indicating whether to rotate the images
        :param fce: Flag indicating whether to use full context embeddings (i.e. apply an LSTM on the CNN embeddings)
        :param num_classes_per_set: Integer indicating the number of classes per set
        :param num_samples_per_class: Integer indicating the number of samples per class
        :param nClasses: total number of classes. It changes the output size of the classifier g with a final FC layer.
        :param image_input: size of the input image. It is needed in case we want to create the last FC classification 
        """
        self.batch_size = batch_size
        self.fce = fce
        self.g = Classifier(layer_size=64, num_channels=num_channels,
                            nClasses=nClasses, image_size=image_size)
        if fce:
            self.lstm = BidirectionalLSTM(layer_sizes=[32], batch_size=self.batch_size, vector_dim=self.g.outSize)
        self.dn = DistanceNetwork()
        self.classify = AttentionalClassify()
        self.keep_prob = keep_prob
        self.num_classes_per_set = num_classes_per_set
        self.num_samples_per_class = num_samples_per_class
        self.learning_rate = learning_rate

    def forward(self, support_set_images, support_set_labels_one_hot, target_image, target_label):
        """
        Builds graph for Matching Networks, produces losses and summary statistics.
        :param support_set_images: A tensor containing the support set images [batch_size, sequence_size, n_channels, 28, 28]
        :param support_set_labels_one_hot: A tensor containing the support set labels [batch_size, sequence_size, n_classes]
        :param target_image: A tensor containing the target image (image to produce label for) [batch_size, n_channels, 28, 28]
        :param target_label: A tensor containing the target label [batch_size, 1]
        :return:
        """
        # produce embeddings for support set images
        encoded_images = []
        for i in np.arange(support_set_images.size(1)):
            gen_encode = self.g(support_set_images[:, i, :, :, :])
            encoded_images.append(gen_encode)

        # produce embeddings for target images
        for i in np.arange(target_image.size(1)):
            gen_encode = self.g(target_image[:, i, :, :, :])
            encoded_images.append(gen_encode)
            outputs = torch.stack(encoded_images)

            if self.fce:
                outputs, hn, cn = self.lstm(outputs)

            # get similarity between support set embeddings and target
            similarities = self.dn(support_set=outputs[:-1], input_image=outputs[-1])
            similarities = similarities.t()

            # produce predictions for target probabilities
            preds = self.classify(similarities, support_set_y=support_set_labels_one_hot)
            preds = preds.unsqueeze(0)

            # calculate accuracy and crossentropy loss
            values, indices = preds.max(1)
            # values, indices = preds.unsqueeze(0).max(1)
            if i == 0:
                accuracy = torch.mean((indices.squeeze() == target_label[:, i]).float())
                crossentropy_loss = F.cross_entropy(preds, target_label[:, i].long())
            else:
                accuracy = accuracy + torch.mean((indices.squeeze() == target_label[:, i]).float())
                crossentropy_loss = crossentropy_loss + F.cross_entropy(preds, target_label[:, i].long())

            # delete the last target image encoding of encoded_images
            encoded_images.pop()

        return accuracy / target_image.size(1), crossentropy_loss / target_image.size(1), preds


class MatchingNetwork_(nn.Module):
    def __init__(self, keep_prob, batch_size=1, num_channels=1, learning_rate=0.001, fce=False, num_classes_per_set=5,
                 num_samples_per_class=1, nClasses=10, image_size=28):
        super(MatchingNetwork_, self).__init__()

        """
        Builds a matching network, the training and evaluation ops as well as data augmentation routines.
        :param keep_prob: A tf placeholder of type tf.float32 denotes the amount of dropout to be used
        :param batch_size: The batch size for the experiment
        :param num_channels: Number of channels of the images
        :param is_training: Flag indicating whether we are training or evaluating
        :param rotate_flag: Flag indicating whether to rotate the images
        :param fce: Flag indicating whether to use full context embeddings (i.e. apply an LSTM on the CNN embeddings)
        :param num_classes_per_set: Integer indicating the number of classes per set
        :param num_samples_per_class: Integer indicating the number of samples per class
        :param nClasses: total number of classes. It changes the output size of the classifier g with a final FC layer.
        :param image_input: size of the input image. It is needed in case we want to create the last FC classification 
        """
        self.batch_size = batch_size
        self.fce = fce
        self.g = Classifier(layer_size=64, num_channels=num_channels,
                            nClasses=nClasses, image_size=image_size)
        if fce:
            self.lstm = BidirectionalLSTM(layer_sizes=[32], batch_size=self.batch_size, vector_dim=self.g.outSize)
        self.dn = DistanceNetwork()
        self.classify = AttentionalClassify()
        self.keep_prob = keep_prob
        self.num_classes_per_set = num_classes_per_set
        self.num_samples_per_class = num_samples_per_class
        self.learning_rate = learning_rate

    def forward(self, support_set_images, support_set_labels_one_hot, target_image, target_label):
        """
        Builds graph for Matching Networks, produces losses and summary statistics.
        :param support_set_images: A tensor containing the support set images [batch_size, sequence_size, n_channels, 28, 28]
        :param support_set_labels_one_hot: A tensor containing the support set labels [batch_size, sequence_size, n_classes]
        :param target_image: A tensor containing the target image (image to produce label for) [batch_size, n_channels, 28, 28]
        :param target_label: A tensor containing the target label [batch_size, 1]
        :return:
        """
        # produce embeddings for support set images
        encoded_images = []
        # for i in np.arange(support_set_images.size(1)):
        gen_encode = self.g(support_set_images[:, 0, :, :, :])
        encoded_images.append(gen_encode)

        # produce embeddings for target images
        # for i in np.arange(target_image.size(1)):
        gen_encode = self.g(target_image[:, 0, :, :, :])
        encoded_images.append(gen_encode)
        outputs = torch.stack(encoded_images)

        # if self.fce:
        outputs, hn, cn = self.lstm(outputs)

        # get similarity between support set embeddings and target
        similarities = self.dn(support_set=outputs[:-1], input_image=outputs[-1])
        similarities = similarities.t()

        # produce predictions for target probabilities
        preds = self.classify(similarities, support_set_y=support_set_labels_one_hot)

        # calculate accuracy and crossentropy loss
        # values, indices = preds.unsqueeze(0).max(1)
        # if i == 0:
        #     accuracy = torch.mean((indices.squeeze() == target_label[:, i]).float())
        #     crossentropy_loss = F.cross_entropy(preds.unsqueeze(0), target_label[:, i].long())
        # else:
        #     accuracy = accuracy + torch.mean((indices.squeeze() == target_label[:, i]).float())
        #     crossentropy_loss = crossentropy_loss + F.cross_entropy(preds.unsqueeze(0), target_label[:, i].long())

        # delete the last target image encoding of encoded_images
        # encoded_images.pop()

        # return accuracy / target_image.size(1), crossentropy_loss / target_image.size(1), preds
        # return accuracy / target_image.size(1), crossentropy_loss, preds
        return preds


def train(data, network, optimizer, loss_function, epochs=7, sleep=1, class_num=10):
    y_list = []
    network.train()
    ce_loss = []
    for epoch in tqdm(range(epochs), colour='#FF6699', position=0):
        spt_x = torch.tensor([]).cuda()
        spt_y = torch.tensor([]).cuda()
        q_x = torch.tensor([]).cuda()
        q_y = torch.tensor([]).cuda()
        # process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
        for i, (x, y) in enumerate(data):
            if epoch == 0:
                y_list.append(y)
            # process.set_description(f'第{epoch + 1}/{epochs}轮训练第{i}/{class_num}类')
            y_ = onehot(y, class_num)
            y_ = torch.tensor(y_)
            y = torch.tensor([y])

            x = frame_handle(x, input_dim=224)
            x = torch.tensor(x).unsqueeze(0)

            x = x.to(dtype=torch.float32).cuda()
            y = y.cuda()
            y_ = y_.cuda()
            if i < 10:
                spt_x = torch.cat([spt_x, x.unsqueeze(0)], dim=0)
                spt_y = torch.cat([spt_y, y_.unsqueeze(0).to(torch.float32)], dim=0)
            else:
                q_x = torch.cat([q_x, x.unsqueeze(0)], dim=0)
                q_y = torch.cat([q_y, y.unsqueeze(0)], dim=0)
            # acc, CEloss, output = network(x.unsqueeze(0), y_.unsqueeze(0).to(torch.float32), x.unsqueeze(0), y.unsqueeze(0))
        spt_x = spt_x.transpose(0, 1)
        spt_y = spt_y.transpose(0, 1)
        q_x = q_x.transpose(0, 1)
        q_y = q_y.transpose(0, 1)

        acc, CEloss, output = network(spt_x, spt_y, q_x, q_y)
        # loss_function_ = torch.nn.CrossEntropyLoss()
        # CEloss = loss_function_(output.unsqueeze(0), y)  # 用交叉熵作为衡量

        optimizer.zero_grad()
        CEloss.backward()
        optimizer.step()
        # ce_loss.append(CEloss.item())
        ce_loss.append(acc.item())

    ce_loss = torch.tensor(ce_loss)
    torch.save(ce_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ce_loss_resnet')
    print(y_list)


def save_model():
    savename = f'model_{time.time()}.pth'
    savepath = os.path.join(args.savefile, savename)
    torch.save(net.state_dict(), savepath)


def test(sptdata, data, network):
    network.eval()
    predict_list = []
    process = process_tqdm(data)
    spt_x = torch.tensor([]).cuda()
    spt_y = torch.tensor([]).cuda()
    q_x = torch.tensor([]).cuda()
    q_y = torch.tensor([]).cuda()
    for i, (x, y) in enumerate(sptdata):
        y_ = onehot(y, class_num)
        y_ = torch.tensor(y_)
        y = torch.tensor([y])
        x = frame_handle(x, input_dim=224)
        x = torch.tensor(x).unsqueeze(0)
        x = x.to(dtype=torch.float32).cuda()
        y = y.cuda()
        y_ = y_.cuda()
        spt_x = torch.cat([spt_x, x.unsqueeze(0)], dim=0)
        spt_y = torch.cat([spt_y, y_.unsqueeze(0).to(torch.float32)], dim=0)
    spt_x = spt_x.transpose(0, 1)
    spt_y = spt_y.transpose(0, 1)
    acc_sum = []
    for i, (x, y) in enumerate(process):
        # if i == 400:  # 只放前4个简单调试
        #     break
        y_ = onehot(y)
        y_ = torch.tensor(y_)

        x = x.squeeze(0)
        x = np.array(x)
        x = frame_handle(x, input_dim=224)
        x = torch.tensor(x).unsqueeze(0)

        x = x.to(dtype=torch.float32).cuda()
        y = y.cuda()
        y_ = y_.cuda()

        q_x = torch.cat([q_x, x.unsqueeze(0)], dim=0)
        q_y = torch.cat([q_y, y.unsqueeze(0)], dim=0)
        if (i + 1) % 100 == 0:
            # spt_x = spt_x.transpose(0, 1)
            # spt_y = spt_y.transpose(0, 1)
            q_x = q_x.transpose(0, 1)
            q_y = q_y.transpose(0, 1)
            with torch.no_grad():
                acc, CEloss, output = network(spt_x, spt_y, q_x, q_y)
            # spt_x = torch.tensor([]).cuda()
            # spt_y = torch.tensor([]).cuda()
            q_x = torch.tensor([]).cuda()
            q_y = torch.tensor([]).cuda()
            print(f'acc:{acc}')
            acc_sum.append(acc)
    print("final acc: ", sum(acc_sum) / len(acc_sum))
    # spt_x = spt_x.transpose(0, 1)
    # spt_y = spt_y.transpose(0, 1)
    # q_x = q_x.transpose(0, 1)
    # q_y = q_y.transpose(0, 1)
    # with torch.no_grad():
    #     acc, CEloss, output = network(spt_x, spt_y, q_x, q_y)
    # _, _, output = network(x.unsqueeze(0), y_.unsqueeze(0).to(torch.float32), x.unsqueeze(0), y.unsqueeze(0))
    # output = network(x.unsqueeze(0), y_.unsqueeze(0).to(torch.float32), x.unsqueeze(0), y.unsqueeze(0))
    #     predict_list.append([output, y])
    # accuracy = test_acc(predict_list)
    # print(f'acc:{acc}')
    # predict_list = [[y.cpu() for y in x] for x in predict_list]
    # pre_np = np.array(predict_list)
    # # torch.save(pre_torch, r'C:\Users\TPG\Desktop\hipnet\results\test/output_y')
    # np.save(r'C:\Users\TPG\Desktop\hipnet\results\test/output_y_resnet', pre_np)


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
    net = MatchingNetwork(batch_size=1, keep_prob=torch.FloatTensor(1), num_channels=1, fce=True,
                          num_classes_per_set=10,
                          num_samples_per_class=10,
                          nClasses=10, image_size=224)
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
    test(traindata, testdata, net)
