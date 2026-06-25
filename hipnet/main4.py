"""
image classification training
"""
from integration import Vision_part, Fast_learning_part1, Fast_learning_part2, Slowly_learning_part, \
    Fast_learning_parts2_Pseudo_frequency
from data.dataloader import train_data_load, FashionMNIST_train_loader, FashionMNIST_test_loader, one_shot_data, \
    test_data_load, one_shot_data_seq, few_shot_data
from modules.Hippocampus import dg2ca3_net
import torch, gc
import argparse
import time
import os
from modules.utils import onehot, process_tqdm, frame_handle
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt
import time
import torch.nn.functional as F

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    # parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='FashionMNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址', default='', type=str)
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.00001')
    parser.add_argument('--learning_rate2', dest='lr2', help='CA3学习率', default='0.000001')
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='224', type=str)
    parser.add_argument('--epoch1', dest='epochs1', help='vision训练轮数', default='40', type=str)  # 20
    parser.add_argument('--epoch2', dest='epochs2', help='DG训练轮数', default='80', type=str)  # 80
    parser.add_argument('--epoch3', dest='epochs3', help='CA3训练轮数', default='1', type=str)  # -
    parser.add_argument('--epoch4', dest='epochs4', help='缓慢学习训练轮数', default='400', type=str)  # 400
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='1', type=str)
    parser.add_argument('--vision_state', dest='vstate', help='视觉网络权重地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state\vision_1715647063.8510776.pth',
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
    pool_2 = torch.nn.MaxPool2d(kernel_size=4, stride=4)  # 37->18
    pool_3 = torch.nn.MaxPool2d(kernel_size=2)  # 56->18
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

        conv_res1 = F.conv2d(input=fmap_i.unsqueeze(0).unsqueeze(0), weight=conv1, stride=1)
        conv_res1 = conv_res1.squeeze(0).squeeze(0)
        index = torch.argmax(conv_res1)
        i = index // len(conv_res1)
        j = index % len(conv_res1)
        fea1 = fmap_i[i:i + fbox_1, j:j + fbox_1]
        f = torch.flatten(fea1)
        result = torch.cat([result, f], dim=0)
        if epoch == 0:
            torch.save(fea1, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box1_type{y}_channel{k}')

        conv_res2 = F.conv2d(input=fmap_i.unsqueeze(0).unsqueeze(0), weight=conv2, stride=1)
        conv_res2 = conv_res2.squeeze(0).squeeze(0)
        index = torch.argmax(conv_res2)
        i = index // len(conv_res2)
        j = index % len(conv_res2)
        fea2 = fmap_i[i:i + fbox_2, j:j + fbox_2]
        fea2 = pool_2(fea2.unsqueeze(0)).squeeze(0)
        f = torch.flatten(fea2)
        result = torch.cat([result, f], dim=0)
        if epoch == 0:  # 没有epoch=0也就不需要输入y
            torch.save(fea2, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box2_type{y}_channel{k}')

        conv_res3 = F.conv2d(input=fmap_i.unsqueeze(0).unsqueeze(0), weight=conv3, stride=1)
        conv_res3 = conv_res3.squeeze(0).squeeze(0)
        index = torch.argmax(conv_res3)
        i = index // len(conv_res3)
        j = index % len(conv_res3)
        fea3 = fmap_i[i:i + fbox_3, j:j + fbox_3]
        fea3 = pool_3(fea3.unsqueeze(0)).squeeze(0)
        f = torch.flatten(fea3)
        result = torch.cat([result, f], dim=0)
        if epoch == 0:
            torch.save(fea3, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box3_type{y}_channel{k}')

    # fea_list = []
    # all_list = []  # 用于将归一化展平
    # box1 = torch.ones(fbox_1, fbox_1).cuda()
    # box2 = torch.ones(fbox_2, fbox_2).cuda()
    # box3 = torch.ones(fbox_3, fbox_3).cuda()

    # all_list.append(fmap_i)
    # error = 0
    # try:
    #     fea1 = None
    #     fea2 = None
    #     fea3 = None
    #     max_fv1 = -1000
    #     max_fv2 = -1000
    #     max_fv3 = -1000
    #
    #     for i in range(fmap.size(2) - fbox_1):  # 找第一个最大特征
    #         for j in range(fmap.size(3) - fbox_1):
    #             fv = torch.sum(fmap_i[i:i + fbox_1, j:j + fbox_1] * box1)
    #             if fv > max_fv1:
    #                 fea1 = fmap_i[i:i + fbox_1, j:j + fbox_1]
    #                 max_fv1 = fv
    #             else:
    #                 fv_tmp = fv
    #
    #     # todo：是否在此处加一次池化？不加也不大，加了可以抗噪
    #     f = torch.flatten(fea1)
    #     result = torch.cat([result, f], dim=0)
    #     # fea_list.append(fea1)
    #     if epoch == 0:
    #         torch.save(fea1, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box1_type{y}_channel{k}')
    #
    #     for i in range(fmap.size(2) - fbox_2):  # 找第二个最大特征
    #         for j in range(fmap.size(3) - fbox_2):
    #             fv = torch.sum(fmap_i[i:i + fbox_2, j:j + fbox_2] * box2)
    #             if fv > max_fv2:
    #                 fea2 = fmap_i[i:i + fbox_2, j:j + fbox_2]
    #                 max_fv2 = fv
    #     # todo：加池化
    #     fea2 = pool_2(fea2.unsqueeze(0)).squeeze(0)  #
    #     f = torch.flatten(fea2)
    #     result = torch.cat([result, f], dim=0)
    #     # fea_list.append(fea2)
    #     if epoch == 0:  # 没有epoch=0也就不需要输入y
    #         torch.save(fea2, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box2_type{y}_channel{k}')
    #
    #     for i in range(fmap.size(2) - fbox_3):  # 找第三个最大特征
    #         for j in range(fmap.size(3) - fbox_3):
    #             fv = torch.sum(fmap_i[i:i + fbox_3, j:j + fbox_3] * box3)
    #             if fv > max_fv3:
    #                 fea3 = fmap_i[i:i + fbox_3, j:j + fbox_3]
    #                 max_fv3 = fv
    #     # todo：加池化
    #     fea3 = pool_3(fea3.unsqueeze(0)).squeeze(0)  #
    #     f = torch.flatten(fea3)
    #     result = torch.cat([result, f], dim=0)
    #     # fea_list.append(fea3)
    #     if epoch == 0:
    #         torch.save(fea3, f'C:/Users/TPG/Desktop/hipnet/results/EC2/fmap/box3_type{y}_channel{k}')
    # except:
    #     error = 1
    #     print('Fe部分检测到None')
    result = torch.cat([result, y_.squeeze(0)], dim=0)  # 将label也加入
    return result, result2, fbox_1, error


def sparse(dg):
    index = torch.argmax(dg)
    return index


def Frequency_decomposition(x, max_f=5):
    x_frequency = [[] for _ in range(max_f)]
    # 1.将x归一到0-5
    x_fmap = x[:-10]
    x_label = x[-10:]
    for i in range(len(x_fmap)):
        if x_fmap[i] <= 0:
            x_frequency[0].append(0)
            x_frequency[1].append(0)
            x_frequency[2].append(0)
            x_frequency[3].append(0)
            x_frequency[4].append(0)
        elif 0 < x_fmap[i] <= 0.2:
            x_frequency[0].append(1)
            x_frequency[1].append(0)
            x_frequency[2].append(0)
            x_frequency[3].append(0)
            x_frequency[4].append(0)
        elif 0.2 < x_fmap[i] <= 0.4:
            x_frequency[0].append(1)
            x_frequency[1].append(1)
            x_frequency[2].append(0)
            x_frequency[3].append(0)
            x_frequency[4].append(0)
        elif 0.4 < x_fmap[i] <= 0.6:
            x_frequency[0].append(1)
            x_frequency[1].append(1)
            x_frequency[2].append(1)
            x_frequency[3].append(0)
            x_frequency[4].append(0)
        elif 0.6 < x_fmap[i] <= 0.8:
            x_frequency[0].append(1)
            x_frequency[1].append(1)
            x_frequency[2].append(1)
            x_frequency[3].append(1)
            x_frequency[4].append(0)
        else:
            x_frequency[0].append(1)
            x_frequency[1].append(1)
            x_frequency[2].append(1)
            x_frequency[3].append(1)
            x_frequency[4].append(1)
    x_frequency[0] = torch.cat([torch.tensor(x_frequency[0]).cuda(), x_label], dim=0).unsqueeze(0)
    x_frequency[1] = torch.cat([torch.tensor(x_frequency[1]).cuda(), x_label], dim=0).unsqueeze(0)
    x_frequency[2] = torch.cat([torch.tensor(x_frequency[2]).cuda(), x_label], dim=0).unsqueeze(0)
    x_frequency[3] = torch.cat([torch.tensor(x_frequency[3]).cuda(), x_label], dim=0).unsqueeze(0)
    x_frequency[4] = torch.cat([torch.tensor(x_frequency[4]).cuda(), x_label], dim=0).unsqueeze(0)
    result = x_frequency[0]
    result = torch.cat([result, x_frequency[1]], dim=0)
    result = torch.cat([result, x_frequency[2]], dim=0)
    result = torch.cat([result, x_frequency[3]], dim=0)
    result = torch.cat([result, x_frequency[4]], dim=0)
    return result


def train(data, vision, fastpart1, fastpart2, slowlypart, optimizer1, optimizer2, optimizer3, loss_function1,
          loss_function2, epochs=(10, 10, 10, 10), class_num=10, vision_state=None):
    y_list = []  # 记录训练集类别
    vision.train()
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
                process.set_description(f'vision训练-第{epoch + 1}/{epochs[0]}轮训练第{i}/{class_num}类')
                y = torch.tensor([y])
                x = frame_handle(x, input_dim=224)
                x = torch.tensor(x).unsqueeze(0)
                x = x.to(dtype=torch.float32).cuda()
                y = y.cuda()
                output, _, _ = vision(x)
                CEloss1 = loss_function2(output, y)
                optimizer1.zero_grad()
                CEloss1.backward()
                optimizer1.step()

                vision_loss.append(CEloss1.item())
        save_model(vision, 'vision')
    else:
        state_dict = torch.load(vision_state)
        vision.load_state_dict(state_dict)
    # 2.快速学习（快速理解事物的关联）
    vision.eval()
    for epoch in tqdm(range(epochs[1]), colour='#FF6699', position=0):  # 训练DG
        process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
        for i, (x, y) in enumerate(process):
            process.set_description(f'快速学习DG-第{epoch + 1}/{epochs[1]}轮训练第{i}/{class_num}类')
            y_ = onehot(y, class_num)
            y_ = torch.tensor(y_)
            x = frame_handle(x, input_dim=224)
            x = torch.tensor(x).unsqueeze(0)
            x = x.to(dtype=torch.float32).cuda()
            y_ = y_.cuda()
            _, cc1_out, on_output = vision(x)
            feature_flatten, all_flatten, fea_size, error = Feature_extraction(on_output, torch.tensor(epoch).cuda(),
                                                                               y, y_=y_)  # 此特征输入DG和CA3，即用于快速学习
            dg_out = fastpart1(feature_flatten[:-10], torch.tensor(epoch).cuda(), is_train=True, y_=y_)

    # 训练CA3
    for i, (x, y) in enumerate(data):
        y_ = onehot(y, class_num)
        y_ = torch.tensor(y_)
        # y = torch.tensor([y])
        x = frame_handle(x, input_dim=224)
        x = torch.tensor(x).unsqueeze(0)
        x = x.to(dtype=torch.float32).cuda()
        y_ = y_.cuda()
        # y = y.cuda()

        _, cc1_out, on_output = vision(x)
        feature_flatten, all_flatten, fea_size, error = Feature_extraction(on_output, y_=y_)
        dg_out = fastpart1(feature_flatten[:-10], is_train=False)
        dg_out = dg_out.clone().detach()
        dg_index = sparse(dg_out)
        feature_flatten = feature_flatten.clone().detach()

        feature_flatten_frequency = Frequency_decomposition(feature_flatten)
        dg2ca3_out = dg2ca3.learn(dg_index, feature_flatten_frequency)
        ca3_out = fastpart2(feature_flatten_frequency, is_train=True)

        torch.save(ca3_out, f'C:/Users/TPG/Desktop/hipnet/results/CA3/fmap/label_epoch_{epoch}_type{y}')
        ca3_out = ca3_out.unsqueeze(0)  # ^^

    # 3.缓慢学习（指导皮层建立关联）
    vision.eval()
    for epoch in tqdm(range(epochs[3]), colour='#FF6699', position=0):
        process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
        for i, (x, y) in enumerate(process):
            process.set_description(f'缓慢学习-第{epoch + 1}/{epochs[3]}轮训练第{i}/{class_num}类')
            y_ = onehot(y, class_num)
            y_ = torch.tensor(y_)
            y = torch.tensor([y])
            x = frame_handle(x, input_dim=224)
            x = torch.tensor(x).unsqueeze(0)
            x = x.to(dtype=torch.float32).cuda()
            y_ = y_.cuda()
            y = y.cuda()

            _, cc1_out, on_output = vision(x)
            feature_flatten, all_flatten, fbox_1, error = Feature_extraction(on_output, y_=y_)
            dg_out = fastpart1(feature_flatten[:-10], is_train=False)
            dg_index = sparse(dg_out)
            feature_flatten_frequency = Frequency_decomposition(feature_flatten)
            dg2ca3_out = dg2ca3.mature(dg_index)
            feature_flatten_frequency = feature_flatten_frequency.clone().detach()
            # print('time2:', time.time())
            ca3_out = fastpart2(feature_flatten_frequency, is_train=False, bias=dg2ca3_out)
            # print('time3', time.time())
            ca3_out = ca3_out.unsqueeze(0)  # ^^
            ca3_out = ca3_out.clone().detach()
            feature_flatten = feature_flatten.clone().detach()
            fea_out, label_out, _, _, _ = slowlypart(ca3_out, feature_flatten, fbox_1)

            # L12正则化
            l_regularization = torch.tensor(0.).cuda()
            for param in slowlypart.parameters():
                l_regularization += torch.norm(param, 1)

            # loss = loss_function(output[0][:1567], cc1_input[0][1567])  # 图像损失暂时不用
            CEloss3 = loss_function2(label_out, y) + 0.000001 * l_regularization
            optimizer3.zero_grad()
            CEloss3.backward()
            optimizer3.step()

            ce_loss.append(CEloss3.item())

            torch.cuda.empty_cache()

    # train_loss = torch.tensor(train_loss)
    # torch.save(train_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/train_loss')
    # train_class_loss = torch.tensor(train_class_loss)
    # torch.save(train_class_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/train_class_loss')
    ce_loss = torch.tensor(ce_loss)
    torch.save(ce_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ce_loss')
    ca3_loss = torch.tensor(ca3_loss)
    torch.save(ca3_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ca3_loss')
    vision_loss = torch.tensor(vision_loss)
    torch.save(vision_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/vision_loss')
    print(y_list)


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
    slowlypart.eval()
    predict_list = []
    fsave = FmapSave()
    process = process_tqdm(data)
    for i, (x, y) in enumerate(process):
        process.set_description(f'测试')
        if i == 400:  # 只放前4个简单调试
            break
        y_ = onehot(y)
        y_ = torch.tensor(y_)
        # y__ = y_  # 调试用
        y__ = torch.tensor([1 for i in range(class_num)])

        x = x.squeeze(0)
        x = np.array(x)
        x = frame_handle(x, input_dim=224)
        x = torch.tensor(x).unsqueeze(0)  # 如果数据集是自己处理的一般要加上这句话转换
        x = x.to(dtype=torch.float32).cuda()
        if not y in fsave.pic:
            torch.save(x, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/picture/pic_{y}.fmap')
            fsave.pic.append(y)
        y_ = y_.cuda()
        y__ = y__.cuda()
        with torch.no_grad():
            _, cc1_out, on_output = vision(x)
            if not y in fsave.conv_fmap:
                torch.save(on_output, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/conv/conv_{y}')
                fsave.conv_fmap.append(y)
            feature_flatten, all_flatten, fbox_1, error = Feature_extraction(on_output, y_=y__)  # 作为EC2
            if error:
                print(f'{i}发生error,已跳过')
                continue
            if not y in fsave.ec2_feature:
                torch.save(feature_flatten, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ec2/ec2_{y}')
                fsave.ec2_feature.append(y)
            dg_out = fastpart1(feature_flatten[:-10], is_train=False)
            dg_index = sparse(dg_out)
            feature_flatten_frequency = Frequency_decomposition(feature_flatten)
            dg2ca3_out = dg2ca3.mature(dg_index)
            ca3_out = fastpart2(feature_flatten_frequency, is_train=False, bias=dg2ca3_out)
            ca3_out = ca3_out.unsqueeze(0)  # ^^
            if not y in fsave.ca3_feature:
                torch.save(ca3_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca3/ca3_{y}')
                torch.save(feature_flatten_frequency, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/fff/fff_{y}')
                fsave.ca3_feature.append(y)
            if i > 60 and y == 0:
                torch.save(feature_flatten, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ec2/ec22_{y}')
                torch.save(ca3_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca3/ca32_{y}')
                torch.save(feature_flatten_frequency, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/fff/fff2_{y}')
            fea_out, label_out, ca1_out, sub_out, ec5_out = slowlypart(ca3_out, feature_flatten, fbox_1)
            if not y in fsave.ca1_output:
                torch.save(ca1_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca1_1/ca1_{y}')
                torch.save(sub_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/sub/sub_{y}')
                torch.save(ec5_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ec5/ec5_{y}')
            if i > 60 and y == 0:
                torch.save(ca1_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca1_2/ca12_{y}')
                torch.save(sub_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/sub/sub2_{y}')
                torch.save(ec5_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ec5/ec52_{y}')
            fea_out, label_out, ca1_out, sub_out, ec5_out = slowlypart(ca3_out, feature_flatten, fbox_1)
            fsave.ca1_output.append(y)
        predict_list.append([label_out, y_])
    accuracy = test_acc(predict_list)
    print(f'acc:{accuracy}')
    predict_list = [[y.cpu() for y in x] for x in predict_list]
    pre_np = np.array(predict_list)
    # torch.save(pre_torch, r'C:\Users\TPG\Desktop\hipnet\results\test/output_y')
    np.save(r'C:\Users\TPG\Desktop\hipnet\results\test/output_y', pre_np)
    np.save(r'C:\Users\TPG\Desktop\hipnet\results\test/accuracy', accuracy)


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
    vision = Vision_part()
    vision.cuda()
    fast_part1 = Fast_learning_part1()
    fast_part1.cuda()
    dg2ca3 = dg2ca3_net()
    # dg2ca3.cuda()
    fast_part2 = Fast_learning_parts2_Pseudo_frequency()
    fast_part2.cuda()
    slowly_part = Slowly_learning_part()
    slowly_part.cuda()

    loss_function1 = torch.nn.MSELoss()
    loss_function2 = torch.nn.CrossEntropyLoss()
    optimizer1 = torch.optim.Adam(vision.parameters(), lr=float(args.lr))
    optimizer2 = None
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
        class_num = 1000
    train(traindata, vision, fast_part1, fast_part2, slowly_part, optimizer1, optimizer2, optimizer3, loss_function1,
          loss_function2, epochs, class_num, args.vstate)
    # 4.保存模型参数
    # save_model()
    # 5.验证模型效果
    test(testdata, vision, fast_part1, fast_part2, slowly_part)
