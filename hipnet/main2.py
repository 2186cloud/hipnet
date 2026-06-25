"""
image classification training
"""
from integration import Brain1, Brain2
from data.dataloader import train_data_load, FashionMNIST_train_loader, FashionMNIST_test_loader, one_shot_data, \
    test_data_load, one_shot_data_seq
import torch, gc
import argparse
import time
import os
from modules.utils import onehot, process_tqdm
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    # parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='FashionMNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址', default='', type=str)
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.00001')
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址', default='D:/save_for_hipnet', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='416', type=str)
    parser.add_argument('--epoch', dest='epochs', help='模型训练轮数', default='90', type=str)
    parser.add_argument('--sleep', dest='sleep', help='睡眠时间', default='1', type=str)
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)

    return parser.parse_args()


def train(data, network, optimizer, loss_function, epochs=7, sleep=1, class_num=10):
    y_list = []
    network.train()
    train_loss = []
    train_class_loss = []
    ce_loss = []
    all_loss = []
    predict_list = []  # 记录预测与标签
    for epoch in tqdm(range(epochs), colour='#FF6699', position=0):
        process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
        for i, (x, y) in enumerate(process):
            if epoch == 0:
                y_list.append(y)
                # plt.imshow(x[0], cmap='gray')
                # plt.title(y)
                # plt.show()
            process.set_description(f'第{epoch + 1}/{epochs}轮训练第{i}/{class_num}类')
            y_ = onehot(y, class_num)
            # y_0 = [[0 for _ in range(len(y_[0]))]]

            y_ = torch.tensor(y_)
            # y_0 = torch.tensor(y_0)
            y = torch.tensor([y])

            x = torch.tensor(x).unsqueeze(0)

            x = x.to(dtype=torch.float32).cuda()
            y_ = y_.cuda()
            y = y.cuda()
            # y_0 = y_0.cuda()
            output, cc1_input = network(x, torch.tensor(epoch).cuda(), is_train=True, y_=y_)

            # L12正则化
            l_regularization = torch.tensor(0.).cuda()
            for param in network.parameters():
                l_regularization += torch.norm(param, 1)

            loss = loss_function(output[0][:1567], cc1_input[0][1567])  # 图像784
            # class_loss = loss_function(output[:, -10:], y_)
            loss_function_ = torch.nn.CrossEntropyLoss()
            CEloss = loss_function_(output[:, -10:], y)  # 用交叉熵作为衡量
            predict_list.append([output[:, -10:], y])
            loss_all = CEloss + 0.000001 * l_regularization  # 新的模型在训练之前要重新看一下！！！！！！！！！！
            train_loss.append(loss.item())
            # train_class_loss.append(class_loss.item())
            ce_loss.append(CEloss.item())
            all_loss.append(loss_all.item())

            optimizer.zero_grad()
            loss_all.backward()
            optimizer.step()
            # break  # 调试1个睡眠

            # gc.collect()
            del x, y, y_, output, cc1_input, loss, CEloss, loss_all
            torch.cuda.empty_cache()
    train_loss = torch.tensor(train_loss)
    torch.save(train_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/train_loss')
    # train_class_loss = torch.tensor(train_class_loss)
    # torch.save(train_class_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/train_class_loss')
    ce_loss = torch.tensor(ce_loss)
    torch.save(ce_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ce_loss')
    all_loss = torch.tensor(all_loss)
    torch.save(all_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/all_loss')
    print(y_list)

    # predict_list = [[y.cpu() for y in x] for x in predict_list]
    # pre_np = np.array(predict_list)
    # np.save(r'C:\Users\TPG\Desktop\hipnet\results\train/output_y', pre_np)


def save_model():
    savename = f'model_{time.time()}.pth'
    savepath = os.path.join(args.savefile, savename)
    torch.save(hipnet.state_dict(), savepath)


def test(data, network):
    network.eval()
    predict_list = []
    process = process_tqdm(data)
    for i, (x, y) in enumerate(process):
        if i == 400:  # 只放前4个简单调试
            break
        y = onehot(y)
        # y_0 = [[0 for _ in range(len(y[0]))]]
        # y_0 = torch.tensor(y_0)
        y = torch.tensor(y)
        # x = torch.tensor(x).unsqueeze(0)  # 如果数据集是自己处理的一般要加上这句话转换
        x = x.to(dtype=torch.float32).cuda()
        y = y.cuda()
        # y_0 = y_0.cuda()
        with torch.no_grad():
            output, cc1_input = network(x, torch.tensor(1).cuda(), is_train=False)
        predict_list.append([output[:, -10:], y])
    accuracy = test_acc(predict_list)
    print(f'acc:{accuracy}')
    predict_list = [[y.cpu() for y in x] for x in predict_list]
    pre_np = np.array(predict_list)
    # torch.save(pre_torch, r'C:\Users\TPG\Desktop\hipnet\results\test/output_y')
    np.save(r'C:\Users\TPG\Desktop\hipnet\results\test/output_y', pre_np)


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
    traindata = one_shot_data_seq(args.train_datafile)
    # testdata = one_shot_data(args.train_datafile)  # 检查有无代码问题
    testdata = test_data_load(args.train_datafile)  # 真正的测试集
    # 2.加载海马网络
    hipnet = Brain2()
    hipnet.cuda()
    loss_function = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(hipnet.parameters(), lr=float(args.lr))
    # optimizer = torch.optim.SGD(hipnet.parameters(), lr=float(args.lr))
    epochs = int(args.epochs)
    # 3.训练海马网络
    if args.train_datafile == 'FashionMNIST':
        class_num = 10
    else:
        class_num = 1000
    train(traindata, hipnet, optimizer, loss_function, epochs, int(args.sleep), class_num)
    # 4.保存模型参数
    # save_model()
    # 5.验证模型效果
    test(testdata, hipnet)
