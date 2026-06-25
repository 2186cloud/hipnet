"""
image classification training
"""
from integration import Vision_part, Fast_learning_part1, Fast_learning_part2, Slowly_learning_part, Vission_part_major9
from data.dataloader import train_data_load, FashionMNIST_train_loader, FashionMNIST_test_loader, one_shot_data, \
    test_data_load, one_shot_data_seq, few_shot_data
import torch, gc
import argparse
import time
import os
from modules.utils import onehot, process_tqdm, frame_handle
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torchvision import transforms
import time
import torch.nn.functional as F

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    # parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='MNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址', default='', type=str)
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.0001')  # 0.00001
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='224', type=str)
    parser.add_argument('--epoch1', dest='epochs1', help='vision训练轮数', default='40', type=str)  # 40
    parser.add_argument('--epoch2', dest='epochs2', help='DG训练轮数', default='80', type=str)  # 80
    parser.add_argument('--epoch3', dest='epochs3', help='CA3训练轮数', default='30', type=str)  # 30
    parser.add_argument('--epoch4', dest='epochs4', help='缓慢学习训练轮数', default='200', type=str)  # 200
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='2', type=str)
    parser.add_argument('--vision_state', dest='vstate', help='视觉网络权重地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state\vision_1711819664.1764154_1.0_3shot.pth',
                        type=str)

    return parser.parse_args()


def ca3_label(dg, ec2, fmap_size):
    '''
    dg处理后直接拼接ec2的向量
    '''
    dg = (dg - torch.min(dg)) / (torch.max(dg) - torch.min(dg))
    step = fmap_size ** 2  # 每段长度
    num_part = int(len(dg) / step)  # 将DG分成多少段

    dg_list = []
    for i in range(num_part):  # 将DG分段
        dg_list.append(torch.max(dg[(i * step):(i * step + step)]))
    result = torch.tensor(dg_list).cuda()
    result = torch.cat([result, ec2], dim=0)

    return result


def Feature_extraction(fmap, epoch=10, y=None, y_=None):
    error = 0
    result = torch.tensor([]).cuda()
    result2 = torch.tensor([]).cuda()
    pool_2 = torch.nn.AvgPool2d(kernel_size=4, stride=4)  # 37->18
    pool_3 = torch.nn.AvgPool2d(kernel_size=2)  # 56->18
    # 1.确定特征框尺寸
    fmap_size = min(fmap.size(2), fmap.size(3))  # 默认使用224*224-->112*112
    fbox_1 = int(fmap_size // 4)  #
    fbox_2 = int(fmap_size // 1)  # 原图
    fbox_3 = int(fmap_size // 2)  #
    num_channel = fmap.size(1)
    if epoch == 0:
        print(f'特征图原始尺寸：{fmap_size},关键特征尺寸：{fbox_1},通道数{num_channel}')
    conv1 = torch.ones(1, 1, fbox_1, fbox_1).cuda()
    conv2 = torch.ones(1, 1, fbox_2, fbox_2).cuda()
    conv3 = torch.ones(1, 1, fbox_3, fbox_3).cuda()

    for k in range(num_channel):
        fmap_i = fmap[0][k]
        if fmap[0][k].max() == 0:
            fmap_i = fmap_i
        else:
            fmap_i = (fmap_i - torch.min(fmap_i)) / (torch.max(fmap_i) - torch.min(fmap_i))  # 按照每个通道归一化
        a = torch.flatten(fmap_i)  # 18*18*8*3=7776
        result2 = torch.cat([result2, a], dim=0)

        conv_res1 = F.conv2d(input=fmap[0][k].unsqueeze(0).unsqueeze(0), weight=conv1, stride=1)
        conv_res1 = conv_res1.squeeze(0).squeeze(0)
        index = torch.argmax(conv_res1)
        i = index // len(conv_res1)
        j = index % len(conv_res1)
        fea1 = fmap[0][k][i:i + fbox_1, j:j + fbox_1]
        f = torch.flatten(fea1)
        result = torch.cat([result, f], dim=0)
        if epoch == 0:
            torch.save(fea1, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box1_type{y}_channel{k}')

        conv_res2 = F.conv2d(input=fmap[0][k].unsqueeze(0).unsqueeze(0), weight=conv2, stride=1)
        conv_res2 = conv_res2.squeeze(0).squeeze(0)
        index = torch.argmax(conv_res2)
        i = index // len(conv_res2)
        j = index % len(conv_res2)
        fea2 = fmap[0][k][i:i + fbox_2, j:j + fbox_2]
        print(i, j)
        fea2 = pool_2(fea2.unsqueeze(0)).squeeze(0)
        f = torch.flatten(fea2)
        result = torch.cat([result, f], dim=0)
        if epoch == 0:  # 没有epoch=0也就不需要输入y
            torch.save(fea2, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box2_type{y}_channel{k}')

        conv_res3 = F.conv2d(input=fmap[0][k].unsqueeze(0).unsqueeze(0), weight=conv3, stride=1)
        conv_res3 = conv_res3.squeeze(0).squeeze(0)
        index = torch.argmax(conv_res3)
        i = index // len(conv_res3)
        j = index % len(conv_res3)
        fea3 = fmap[0][k][i:i + fbox_3, j:j + fbox_3]
        fea3 = pool_3(fea3.unsqueeze(0)).squeeze(0)
        f = torch.flatten(fea3)
        result = torch.cat([result, f], dim=0)
        if epoch == 0:
            torch.save(fea3, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box3_type{y}_channel{k}')

    result = torch.cat([result, y_.squeeze(0)], dim=0)  # 将label也加入
    return result, result2, fbox_1, error


def train(data, vision, fastpart1, fastpart2, slowlypart, optimizer1, optimizer2, optimizer3, loss_function1,
          loss_function2, epochs=(10, 10, 10, 10), class_num=10, vision_state=None):
    y_list = []  # 记录训练集类别
    vision.train()
    fastpart2.train()
    slowlypart.train()
    train_loss = []
    ce_loss = []
    ca3_loss = []
    vision_loss = []
    predict_list = []  # 记录预测与标签
    # 1.得到视觉
    if vision_state == None:  # 如果加载卷积权重就不再重新训练
        for epoch in tqdm(range(epochs[0])):
            process = process_tqdm(data, colour='#40E0D0', position=0)
            for i, (x, y) in enumerate(process):
                if epoch == 0:
                    y_list.append(y)
                    torch.save(x, f'C:/Users/TPG/Desktop/hipnet/data/fashionMNIST10/type{y}')
                process.set_description(f'vision基础特征训练-第{epoch + 1}/{epochs[0]}轮训练第{i}/{class_num}类')
                y = torch.tensor([y])
                x = np.array(x)
                x = frame_handle(x, input_dim=224)
                x = torch.tensor(x).unsqueeze(0)
                x = x.to(dtype=torch.float32).cuda()
                y = y.cuda()
                normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
                x = normalize_transform(x)
                # x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))

                _, output = vision(x)  # 这里训练用于对比的原型网络
                CEloss1 = loss_function2(output, y)
                optimizer1.zero_grad()
                CEloss1.backward()
                optimizer1.step()

                vision_loss.append(CEloss1.item())

            torch.cuda.empty_cache()
        print(vision_loss)


def save_model(net, net_name):
    savename = f'{net_name}_{time.time()}.pth'
    savepath = os.path.join(args.savefile, savename)
    torch.save(net.state_dict(), savepath)


class FmapSave():
    def __init__(self):
        self.class_include = []
        self.pic = []
        self.conv_fmap = []
        self.ec2_feature = []
        self.ca3_feature = []
        self.ca1_input = []
        self.ca1_output = []
        self.cc1_output = []
        self.sub_output = []


def test(data, vision, fastpart1, fastpart2, slowlypart):
    vision.eval()
    fastpart2.eval()
    slowlypart.eval()
    predict_list = []
    fsave = FmapSave()
    process = process_tqdm(data)
    for i, (x, y) in enumerate(process):
        # if i>400:
        #     break
        process.set_description(f'测试')
        # if i == num:  # 只放前4个简单调试
        #     break
        y_ = onehot(y)
        y_ = torch.tensor(y_)
        # y__ = y_  # 调试用
        y__ = torch.tensor([1 for i in range(class_num)])

        x = x.squeeze(0)
        x = np.array(x)
        x = frame_handle(x, input_dim=224)
        # x = frame_handle(x.reshape((1, 28, 28)), input_dim=224)  # 使用few shot时启用
        x = torch.tensor(x).unsqueeze(0)  # 如果数据集是自己处理的一般要加上这句话转换
        x = x.to(dtype=torch.float32).cuda()
        # if not y in fsave.pic:
        #     torch.save(x, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/picture/pic_{y}.fmap')
        #     fsave.pic.append(y)
        y_ = y_.cuda()
        y__ = y__.cuda()
        normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
        x = normalize_transform(x)
        with torch.no_grad():
            major, out = vision(x)

        predict_list.append([out, y_])
    accuracy = test_acc(predict_list)
    print(f'acc:{accuracy}')
    predict_list = [[y.cpu() for y in x] for x in predict_list]
    pre_np = np.array(predict_list)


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
    # traindata = one_shot_data_seq(args.train_datafile)
    traindata = few_shot_data(args.train_datafile, k=int(args.shotnum))
    # testdata = one_shot_data(args.train_datafile)  # 检查有无代码问题
    testdata = test_data_load(args.train_datafile)  # 真正的测试集
    # 2.加载海马网络
    vision = Vission_part_major9()
    vision.cuda()
    fast_part1 = Fast_learning_part1()
    fast_part1.cuda()
    fast_part2 = Fast_learning_part2()
    fast_part2.cuda()
    slowly_part = Slowly_learning_part()
    slowly_part.cuda()

    loss_function1 = torch.nn.MSELoss()
    loss_function2 = torch.nn.CrossEntropyLoss()
    optimizer1 = torch.optim.Adam(vision.parameters(), lr=0.00001)  # 0.00001
    optimizer2 = torch.optim.Adam(fast_part2.parameters(), lr=float(args.lr))
    optimizer3 = torch.optim.Adam(slowly_part.parameters(), lr=float(args.lr))
    # optimizer = torch.optim.SGD(hipnet.parameters(), lr=float(args.lr))
    epochs1 = int(args.epochs1)
    epochs2 = int(args.epochs2)
    epochs3 = int(args.epochs3)
    epochs4 = int(args.epochs4)
    epochs = (epochs1, epochs2, epochs3, epochs4)
    # 3.训练海马网络
    if args.train_datafile == 'FashionMNIST':
        class_num = 10
    else:
        class_num = 10
    train(traindata, vision, fast_part1, fast_part2, slowly_part, optimizer1, optimizer2, optimizer3, loss_function1,
          loss_function2, epochs, class_num)
    # 4.保存模型参数
    # save_model()
    # 5.验证模型效果
    test(testdata, vision, fast_part1, fast_part2, slowly_part)
