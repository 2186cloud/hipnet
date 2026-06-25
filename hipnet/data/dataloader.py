import torch, math
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import torchvision.datasets as dsets
from torch.utils.data import Dataset, DataLoader
from d2l import torch as d2l
import torch.nn.functional as F
import torch.nn as NN
from torch.utils import data
import torchvision


class FashionMNISTDataset(Dataset):
    def __init__(self, csv_file, transform=None):
        data = pd.read_csv(csv_file)
        self.X = np.array(data.iloc[:, 1:]).reshape(-1, 1, 28, 28).astype(float)
        self.Y = np.array(data.iloc[:, 0])
        del data  # 结束data对数据的引用,节省空间
        self.len = len(self.X)

    def __len__(self):
        # return len(self.X)
        return self.len

    def __getitem__(self, idx):
        item = self.X[idx]
        label = self.Y[idx]
        return (item, label)


train_dataset = FashionMNISTDataset(csv_file=r'C:\Users\TPG\Desktop\hipnet\data\archive\fashion-mnist_train.csv')
test_dataset = FashionMNISTDataset(csv_file=r'C:\Users\TPG\Desktop\hipnet\data\archive\fashion-mnist_test.csv')
FashionMNIST_train_loader = torch.utils.data.DataLoader(dataset=train_dataset,  # test_dataset
                                                        batch_size=1,
                                                        shuffle=False)

FashionMNIST_test_loader = torch.utils.data.DataLoader(dataset=test_dataset,
                                                       batch_size=1,
                                                       shuffle=False)

train_dataset_MNIST = torchvision.datasets.MNIST(
    root='MNIST',
    train=True,
    transform=torchvision.transforms.ToTensor(),
    download=True
)
test_dataset_MNIST = torchvision.datasets.MNIST(
    root='MNIST',
    train=False,
    transform=torchvision.transforms.ToTensor(),
    download=True
)
MNIST_train_loader = torch.utils.data.DataLoader(dataset=train_dataset_MNIST,  # test_dataset
                                                 batch_size=1,
                                                 shuffle=False)

MNIST_test_loader = torch.utils.data.DataLoader(dataset=test_dataset_MNIST,
                                                batch_size=1,
                                                shuffle=False)


train_dataset_CIFAR10 = torchvision.datasets.CIFAR10(
    root='CIFAR10',
    train=True,
    transform=torchvision.transforms.ToTensor(),
    download=True
)
test_dataset_CIFAR10 = torchvision.datasets.CIFAR10(
    root='CIFAR10',
    train=False,
    transform=torchvision.transforms.ToTensor(),
    download=True
)
CIFAR10_train_loader = torch.utils.data.DataLoader(dataset=train_dataset_CIFAR10,  # test_dataset
                                                 batch_size=1,
                                                 shuffle=False)

CIFAR10_test_loader = torch.utils.data.DataLoader(dataset=test_dataset_CIFAR10,
                                                batch_size=1,
                                                shuffle=False)


def train_data_load(dataset):
    if dataset == 'FashionMNIST':
        return FashionMNIST_train_loader


def test_data_load(dataset):
    if dataset == 'FashionMNIST':
        return FashionMNIST_test_loader  #
    elif dataset == 'MNIST':
        return MNIST_test_loader  #
    elif dataset == 'CIFAR10':
        return CIFAR10_test_loader  #


def get_fashion_mnist_labels(labels):  # @save
    """返回Fashion-MNIST数据集的⽂本标签"""
    text_labels = ['t-shirt', 'trouser', 'pullover', 'dress', 'coat', 'sandal', 'shirt', 'sneaker', 'bag', 'ankle boot']
    return [text_labels[int(i)] for i in labels]


def show_images(imgs, num_rows, num_cols, titles=None, scale=1.5):  # @save
    """绘制图像列表"""
    figsize = (num_cols * scale, num_rows * scale)
    _, axes = d2l.plt.subplots(num_rows, num_cols, figsize=figsize)
    axes = axes.flatten()
    for i, (ax, img) in enumerate(zip(axes, imgs)):
        if torch.is_tensor(img):
            # 图⽚张量
            ax.imshow(img.numpy())
        else:
            # PIL图⽚
            ax.imshow(img)
            ax.axes.get_xaxis().set_visible(False)
            ax.axes.get_yaxis().set_visible(False)
        if titles:
            ax.set_title(titles[i])
    return axes


def one_shot_data(dataset_type):  # 每个类别只有一个数据
    one_shot = []
    data_Y = []
    if dataset_type == 'FashionMNIST':
        for data in train_dataset:
            if data[1] not in data_Y:
                one_shot.append(data)
                data_Y.append(data[1])
    one_shot = np.array(one_shot)
    return one_shot


def one_shot_data_seq(dataset_type):  # 每个类别只有一个数据,且有指定顺序
    one_shot = []
    data_Y = []
    if dataset_type == 'FashionMNIST':
        seq = [2, 6, 0, 4, 3, 1, 9, 5, 7, 8]
        for i in range(len(seq)):
            for data in train_dataset:
                if data[1] == seq[i]:
                    one_shot.append(data)
                    data_Y.append(data[1])
                    break
        assert len(one_shot) == 10
    one_shot = np.array(one_shot)
    return one_shot


def few_shot_data_seq(dataset_type, k):  # 每个类别只有k个数据,且有指定顺序
    one_shot = []
    data_Y = []
    if dataset_type == 'FashionMNIST':
        seq = [2, 6, 0, 4, 3, 1, 9, 5, 7, 8]
        for i in range(len(seq)):
            for data in train_dataset:
                if data[1] == seq[i]:
                    one_shot.append(data)
                    data_Y.append(data[1])
                    break
        assert len(one_shot) == 10
    one_shot = np.array(one_shot)
    return one_shot


def few_shot_data(dataset_type, k):
    few_shot = []
    one_shot = []
    data_Y = []
    if dataset_type == 'FashionMNIST':
        for data in train_dataset:  # train_dataset
            if data[1] not in data_Y:
                one_shot.append(data)
                data_Y.append(data[1])
                if len(one_shot) == 10:
                    few_shot.append(one_shot)
                    one_shot = []
                    data_Y = []
                    if len(few_shot) == k:
                        result = []
                        for shot in few_shot:
                            result = result + shot
                        result = np.array(result)
                        return result
    elif dataset_type == 'MNIST':
        for data in train_dataset_MNIST:  # train_dataset
            if data[1] not in data_Y:
                one_shot.append(data)
                data_Y.append(data[1])
                if len(one_shot) == 10:
                    few_shot.append(one_shot)
                    one_shot = []
                    data_Y = []
                    if len(few_shot) == k:
                        result = []
                        for shot in few_shot:
                            result = result + shot
                        result = np.array(result)
                        return result
    elif dataset_type == 'CIFAR10':
        for data in train_dataset_CIFAR10:  # train_dataset
            if data[1] not in data_Y:
                one_shot.append(data)
                data_Y.append(data[1])
                if len(one_shot) == 10:
                    few_shot.append(one_shot)
                    one_shot = []
                    data_Y = []
                    if len(few_shot) == k:
                        result = []
                        for shot in few_shot:
                            result = result + shot
                        result = np.array(result)
                        return result


def few_shot_data_siamese(dataset_type, k):
    few_shot = []
    one_shot = []
    data_Y = []
    if dataset_type == 'FashionMNIST':
        for data in train_dataset:  # train_dataset
            if data[1] not in data_Y:
                one_shot.append(data)
                data_Y.append(data[1])
                if len(one_shot) == 10:
                    few_shot.append(one_shot)
                    one_shot = []
                    data_Y = []
                    if len(few_shot) == k:
                        result = []
                        for shot in few_shot:
                            result = result + shot
                        result = np.array(result)
                        res_siam = []
                        for i in range(k - 1):
                            for j1 in range(i * 10, (i + 1) * 10):
                                for j2 in range((i + 1) * 10, (i + 2) * 10):
                                    if result[j1][1] == result[j2][1]:
                                        res_siam.append([result[j1][0], result[j2][0], result[j1][1]])
                        res_siam = np.array(res_siam)
                        return res_siam


if __name__ == '__main__':
    train_loader = one_shot_data('FashionMNIST')
    # train_loader = FashionMNIST_train_loader
    for i, (x, y) in enumerate(train_loader):
        print(i, x, y)
