"""
image classification training
"""
from integration import Vision_part, Fast_learning_part1, Fast_learning_part2, Slowly_learning_part, \
    Vision_part_resnet_freeze, Vision_part_resnet_1, Vision_part_resnet_2, Vision_part_unet, Vision_part_att_2, \
    Vission_part_major9, Fast_learning_part1_fuzzy, Slowly_learning_part_2, Slowly_learning_part_3, Slowly_learning_ca1, \
    Slowly_learning_sub_ec5_cc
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
import time
import torch.nn.functional as F
from PIL import Image
import cv2
import random
import torchvision.transforms as f
from torchvision import transforms
from PIL import Image
from ELM_RES import resnet18, MLP

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    # parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='FashionMNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址', default='', type=str)
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='224', type=str)

    # parser.add_argument('--learning_rate_freeze', dest='lr_freeze', help='学习率', default='0.001')  # freeze
    parser.add_argument('--learning_rate_v_1', dest='lr_v_1', help='学习率', default='0.00001')  # v1
    # parser.add_argument('--learning_rate_v_2', dest='lr_v_2', help='学习率', default='0.0005')  # v2
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.0001')  # CC
    parser.add_argument('--learning_rate_ca1', dest='lr_ca1', help='学习率', default='0.0001')  # CA1
    parser.add_argument('--learning_rate2', dest='lr2', help='CA3学习率', default='0.000001')  # 0.000001 CA3

    parser.add_argument('--epochs_v1', dest='epochs_v1', help='vision训练轮数', default='35', type=str)  # 35
    parser.add_argument('--epoch2', dest='epochs2', help='DG训练轮数', default='90', type=str)  # 90
    parser.add_argument('--epoch3', dest='epochs3', help='CA3训练轮数', default='10000', type=str)  # 1100,3000,1000
    parser.add_argument('--epoch1', dest='epochs1', help='CA1训练轮数', default='1', type=str)  # 100,200,300,80
    parser.add_argument('--epoch4', dest='epochs4', help='CC学习训练轮数', default='1', type=str)  # 200,60,30
    parser.add_argument('--epoch_t', dest='epochst', help='test样本数', default='1', type=str)  # 10，400

    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='2', type=str)

    state_path = 'C:/Users/TPG/Desktop/hipnet/Visualization/save/net_state/'
    parser.add_argument('--vision_state', dest='vstate', help='纹状体网络权重地址',
                        default=state_path + 'v1_main10.pth',
                        type=str)
    parser.add_argument('--dg_state', dest='dgstate', help='DG权重地址',
                        default=state_path + 'dg_main10.pth',
                        type=str)
    parser.add_argument('--ca3_state', dest='ca3state', help='ca3权重地址',
                        default=state_path + 'ca3_main10.pth',
                        type=str)
    parser.add_argument('--ca1_state', dest='ca1state', help='ca1权重地址',
                        default=state_path + 'ca1_main10.pth',
                        type=str)
    parser.add_argument('--cc_state', dest='ccstate', help='cc权重地址',
                        default=state_path + 'cc_main10.pth',
                        type=str)

    return parser.parse_args()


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


def loss_sim(pre, y, lf, sim=0.7):
    loss_list = []
    for i in range(64):
        loss = lf(pre[:, i, :, :], y[:, i, :, :])
        loss_list.append(loss)
    loss_num = int(len(loss_list) * sim)
    loss_list_ = sorted(loss_list, key=lambda x: x.data)
    loss_list_sim = loss_list_[:loss_num]
    loss_out = sum(loss_list_sim)
    return loss_out


def cal_kl_loss(ca3_out, memory, channel_size):
    kl = 0
    for i in range(9):
        ca3_smi = F.log_softmax(ca3_out[0][:, i * channel_size:(i + 1) * channel_size], dim=-1)
        mm_smi = F.softmax(memory[i * channel_size:(i + 1) * channel_size].unsqueeze(0), dim=-1)
        # 若想用Y指导X，则第一个参数X，第二个参数Y
        kl_divergence_i = F.kl_div(ca3_smi, mm_smi, reduction='sum')  # 还可以是sum,batchmean
        kl = kl + kl_divergence_i
    return kl


def cal_kl_loss_ca1(ca1_out, major, channel_size):
    kl = 0
    ca1_out = ca1_out.reshape((1, 1, -1))
    major = major.reshape((-1))
    for i in range(9):
        ca1_smi = F.log_softmax(ca1_out[0][:, i * channel_size:(i + 1) * channel_size], dim=-1)
        mm_smi = F.softmax(major[i * channel_size:(i + 1) * channel_size].unsqueeze(0), dim=-1)
        # 若想用Y指导X，则第一个参数X，第二个参数Y
        kl_divergence_i = F.kl_div(ca1_smi, mm_smi, reduction='sum')  # 还可以是sum,batchmean
        kl = kl + kl_divergence_i
    return kl


def cal_ce_loss(ca3_out, memory, channel_size):
    for i in range(len(ca3_out[0])):
        ...


def major_handle(major):  # 将major中零特征的特征处理掉
    for i in range(len(major[0])):
        if major[0][i].max() == major[0][i].min():
            # print('出现0特征')
            major[0][i][0][0] = 1  # 在第一像素位置置一
    return major


def Position_transformation(img, ratio):
    img = img.reshape(224, 224, 1)
    pos_0 = cv2.imread(r'C:\Users\TPG\Desktop\hipnet\data\pos_0.png')
    pos_0 = cv2.cvtColor(pos_0, cv2.COLOR_BGR2GRAY)  # 如果需要，RGB->灰度
    pos_0 = cv2.resize(pos_0, (224, 224))
    # 获取图像的高度和宽度
    rows, cols, ch = img.shape
    # 定义平移矩阵，tx和ty是x和y方向的平移量
    tx = random.randint(0, ratio // 2)
    ty = random.randint(0, ratio // 2)
    # 创建平移矩阵 M，这里我们使用了numpy的float32类型
    # 注意OpenCV的warpAffine函数需要这个数据类型
    M = np.float32([[1, 0, tx], [0, 1, ty]])
    # 进行仿射变换，使用线性插值（INTER_LINEAR）
    # 注意这里dsize参数指定了输出图像的大小，这里我们简单地使用原图像的大小
    # 如果你想让图像在平移后填充一些空白区域，你需要调整这个参数
    translated = cv2.warpAffine(img, M, (cols, rows))
    pos_0_translated = cv2.warpAffine(pos_0, M, (cols, rows))
    # 显示平移后的图像
    # cv2.imshow('Translated Image', translated)
    # plt.imshow(translated)
    # plt.show()
    return translated, pos_0_translated


def Size_transformation(image):
    image = image.clone().detach().cpu()
    size_0 = cv2.imread(r'C:\Users\TPG\Desktop\hipnet\data\size_0.png')
    size_0 = cv2.cvtColor(size_0, cv2.COLOR_BGR2GRAY)  # 如果需要，RGB->灰度
    size_0 = cv2.resize(size_0, (224, 224))

    # random_integer = random.randint(0, 112)
    random_integer = 56  # todo：固定缩放吧还是56
    if not random_integer % 2 == 0:
        random_integer += 1
    new_width = 224 - random_integer
    new_height = 224 - random_integer
    # 缩小图片
    resized_image = cv2.resize(image.squeeze(0).permute(1, 2, 0).numpy(), (new_width, new_height),
                               interpolation=cv2.INTER_AREA)
    size_0_resized_image = cv2.resize(size_0, (new_width, new_height), interpolation=cv2.INTER_AREA)

    # 填充图片
    border_type = cv2.BORDER_CONSTANT
    constant_value = 0  # 选择填充颜色，0表示黑色
    padded_image = cv2.copyMakeBorder(resized_image, random_integer // 2, random_integer // 2, random_integer // 2,
                                      random_integer // 2, border_type, None, constant_value)
    size_0_trans = cv2.copyMakeBorder(size_0_resized_image, random_integer // 2, random_integer // 2,
                                      random_integer // 2,
                                      random_integer // 2, border_type, None, constant_value)

    # plt.imshow(padded_image)
    # plt.show()
    return padded_image, size_0_trans, random_integer


def Color_transformation(img):
    color_0 = cv2.imread(r'C:\Users\TPG\Desktop\hipnet\data\color_0.png')
    color_0 = cv2.cvtColor(color_0, cv2.COLOR_BGR2GRAY)  # 如果需要，RGB->灰度
    color_0 = cv2.resize(color_0, (224, 224))
    color_0 = Image.fromarray(color_0.reshape(224, 224).astype(np.uint8))
    # 随机改变图像亮度、对比度、饱和度和色调
    trans = f.ColorJitter(brightness=0.6, contrast=0.7, saturation=0.5, hue=0.1)
    img = Image.fromarray(img.reshape(224, 224).astype(np.uint8))
    image = trans(img)
    color_0_trans = trans(color_0)
    # image.show()
    return image, color_0_trans


def FeaCat(fea):
    obj_fea = torch.tensor([]).cuda()
    obj_fea_size = len(fea[0][0]) // 2
    step = obj_fea_size // 2
    # 局部特征
    for i in range(9):
        ij = i % 3  # i位于9的第几列
        ii = i // 3  # i位于9的第几行
        tmp = torch.zeros_like(fea[0][0][:obj_fea_size, :obj_fea_size]).cuda()
        for j in range(len(fea[0])):  # 对于每个通道的确定位置
            fea_j = fea[0][j]
            if torch.sum(fea_j) == 0:
                fea_j = fea_j
            else:
                fea_j = (fea_j - torch.min(fea_j)) / (torch.max(fea_j) - torch.min(fea_j))
            tmp = tmp + fea_j[ii * step:(ii * step + obj_fea_size), ij * step:(ij * step + obj_fea_size)]
        obj_fea = torch.cat([obj_fea, tmp.unsqueeze(0)], dim=0)

    # 全局特征
    tmp = torch.zeros_like(fea[0][0][:obj_fea_size, :obj_fea_size]).cuda()
    for j in range(len(fea[0])):  # 对于每个通道的确定位置
        fea_j = fea[0][j]
        if torch.sum(fea_j) == 0:
            fea_j = fea_j
        else:
            fea_j = (fea_j - torch.min(fea_j)) / (torch.max(fea_j) - torch.min(fea_j))
        fea_j = F.max_pool2d(fea_j.unsqueeze(0), kernel_size=2, stride=2, padding=0).squeeze(0)
        tmp = tmp + fea_j
    obj_fea = torch.cat([obj_fea, tmp.unsqueeze(0)], dim=0)
    obj_fea = obj_fea.unsqueeze(0)

    # 可视化
    for i in range(10):
        fo = obj_fea[0][i].cpu().numpy()
        plt.imshow(fo)
        plt.title(f'{i}')
        plt.show()
    return obj_fea


def get_Membership(dg, peak_list):  # 对当前major特征的DG输出，peak_list
    membership_all = []
    membership_class = []
    for peaks in peak_list:  # 10类,peaks为每类的9个峰
        peaks_max = []  # 保存每类9个峰中最大的一个峰值
        for x in dg:  # 求每个major特征在9个峰上的值
            peak_l = []  # 用于记录在每类的9个峰上的隶属度值
            for k in peaks:  # 9个峰
                peak_l.append(float(x[int(k)]))  # 将该特征的隶属度存储起来
            peaks_max.append(max(peak_l))  # 将9个峰中的最大值保存
        # 计算全部特征对于此类的隶属度
        # ms_each_class = 0.9 * peaks_max[-1] + (1 / (2 * (len(peaks_max) - 1))) * sum(peaks_max[:len(peaks_max) - 1])
        ms_each_class = max(peaks_max)  # 该类的最大隶属度峰值
        membership_class.append(ms_each_class)  # 保存每个类的最大隶属度峰值

    max_class = membership_class.index(max(membership_class))  # 找到隶属度最大的类
    tmp = []
    for peak in peak_list[max_class]:  # 对于隶属度最大类的9个峰
        peak_max = []
        for x in dg:
            peak_max.append(float(x[int(peak)]))
        tmp.append(max(peak_max))  # 保存9个特征在此峰下最大值
    tmp_index = tmp.index(max(tmp))  # 求出tmp中，使峰值最大的下标
    res = peak_list[max_class][tmp_index]
    max_ms = max(tmp)
    return res, max_ms  # 最佳的峰，最大的隶属度


def get_clue(dg_weight, x):
    # 按照x指定的权重得到线索特征
    # assert dg_weight.max() > -10000
    # assert x > -10000
    clue = dg_weight[int(x)]
    return clue


def get_major_Membership(dg_out, peak_list, major, major_max):
    for peaks in peak_list:
        mi = 0
        for k in peaks:
            peak_max = []
            for x in dg_out:
                peak_max.append(float(x[int(k)]))
            ms_i = max(peak_max)
            # assert ms_i > -10000
            if ms_i >= major_max[mi][1]:
                # print(mi)
                major_max[mi][1] = ms_i
                major_max[mi][0] = major[:, mi, :, :]
            mi += 1
    # assert major_max[1][0].max() > -10000
    return major_max


def get_major(major_max):
    res = torch.tensor([]).cuda()
    for m in major_max:
        tmp = m[0]
        res = torch.cat([res, tmp.unsqueeze(0)], dim=1)
    return res


def cosine_similarity(tensor_1, tensor_2):
    normalized_tensor_1 = F.normalize(tensor_1, p=2, dim=0)
    normalized_tensor_2 = F.normalize(tensor_2, p=2, dim=0)
    cosine_sim = torch.sum(normalized_tensor_1 * normalized_tensor_2)
    return cosine_sim


def cosine_similarity_2(tensor_1, tensor_2):  # 带池化的余弦相似度
    pooling = torch.nn.AvgPool2d(kernel_size=5, stride=1)
    tensor_1 = pooling(tensor_1.unsqueeze(0)).reshape((-1))
    tensor_2 = pooling(tensor_2.unsqueeze(0)).reshape((-1))
    normalized_tensor_1 = F.normalize(tensor_1, p=2, dim=0)
    normalized_tensor_2 = F.normalize(tensor_2, p=2, dim=0)
    cosine_sim = torch.sum(normalized_tensor_1 * normalized_tensor_2)
    return cosine_sim


def ca1_handle(ca3_out, major):  #
    ca1_out = torch.tensor([]).cuda()
    ca3_out = ca3_out[:, :, :-10].reshape(1, 9, 18, 18)
    zero_tensor = torch.zeros_like(major[0][0]).cuda()
    zero_tensor[0][0] = 1
    for i in range(9):
        f_ca3 = ca3_out[0][i]
        f_ec3 = major[0][i]
        cs = cosine_similarity_2(f_ca3, f_ec3)
        cs = abs(cs)
        # print(f'cs_{i}:{cs}')
        if cs > 0.5:
            ca1_out = torch.cat([ca1_out, f_ca3.unsqueeze(0)], dim=0)
        elif cs <= 0.5:
            ca1_out = torch.cat([ca1_out, zero_tensor.unsqueeze(0)], dim=0)
    return ca1_out


def ca1_handle_pos(ca3_out, major):  # 用于训练CA1的标签的输出
    pos_label = []
    ca3_out = ca3_out[:, :, :-10].reshape(1, 9, 18, 18)
    for i in range(9):
        f_ca3 = ca3_out[0][i]
        f_ec3 = major[0][i]
        cs = cosine_similarity_2(f_ca3, f_ec3)
        print(f'cs_{i}:{cs}')
        if cs > 0.5:  # 使用CA3特征
            pos_label.append(1.0)
        elif cs <= 0.5:
            pos_label.append(0.0)
    pos_label = torch.tensor(pos_label).cuda()  # 通过01表示相应特征是否支持泛化
    return pos_label


def ca1_handle_output(ca3_out, ca1_out_pos):  # 将标签转换成CA1特征图
    ca1_out = torch.tensor([]).cuda()
    ca3_out = ca3_out[:, :, :-10].reshape(1, 9, 18, 18)
    ca1_out_pos = ca1_out_pos[0]
    zero_tensor = torch.zeros_like(ca3_out[0][0]).cuda()
    zero_tensor[0][0] = 1
    for i in range(9):
        f_ca3 = ca3_out[0][i]
        if ca1_out_pos[i] < 0.7:  # 不使用CA3特征的位置
            ca1_out = torch.cat([ca1_out, zero_tensor.unsqueeze(0)], dim=0)
        elif ca1_out_pos[i] >= 0.7:  # 使用CA3特征
            ca1_out = torch.cat([ca1_out, f_ca3.unsqueeze(0)], dim=0)
    return ca1_out


def train(data, vision1, fastpart1, fastpart2, slowlypart_ca1, slowlypart_2, optimizer1, optimizer2, optimizer3,
          optimizer4, loss_function1, loss_function2, epochs=(10, 10, 10, 10), class_num=10, net_state=None):
    y_list = []  # 记录训练集类别
    vision1.train()
    fastpart2.train()
    slowlypart_ca1.train()
    slowlypart_2.train()
    train_loss = []
    ce_loss = []
    ca1_loss = []
    ca3_loss = []
    vision_loss = []
    predict_list = []  # 记录预测与标签
    vision_state, dg_state, ca3_state, ca1_state, cc_state = net_state[0], net_state[1], net_state[2], net_state[3], \
                                                             net_state[4]
    print(put_colour('训练开始==============================', color='red'))
    # 1.得到视觉特征线索===============================
    if vision_state == None:
        for epoch in tqdm(range(epochs[4])):
            process = process_tqdm(data, colour='#40E0D0', position=0)
            for i, (x, y) in enumerate(process):
                if epoch == 0:
                    y_list.append(y)
                    torch.save(x, f'C:/Users/TPG/Desktop/hipnet/data/fashionMNIST10/type{y}')
                process.set_description(f'vision基础特征训练-第{epoch + 1}/{epochs[4]}轮训练第{i}/{class_num}类')
                y = torch.tensor([y])
                x = frame_handle(x, input_dim=224)
                x = torch.tensor(x).unsqueeze(0)
                x = x.to(dtype=torch.float32).cuda()
                y = y.cuda()
                normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
                x = normalize_transform(x)
                # x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))

                _, output = vision1(x)  # 这里训练用于对比的原型网络
                CEloss1 = loss_function2(output, y)
                optimizer1.zero_grad()
                CEloss1.backward()
                optimizer1.step()
                vision_loss.append(CEloss1.item())
                # for name, parms in vision1.named_parameters():
                #     print('-->name:', name, '-->grad_requirs:', parms.requires_grad, '--weight', torch.mean(parms.data),
                #           ' -->grad_value:', torch.mean(parms.grad))
        save_model(vision1, 'v1')
        vision_loss = torch.tensor(vision_loss)
        torch.save(vision_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/vision_loss')
        print(y_list)
    else:
        vision_state_dict = torch.load(vision_state)
        vision1.load_state_dict(vision_state_dict)
        process = process_tqdm(data, colour='#40E0D0', position=0)
        for i, (x, y) in enumerate(process):
            y_list.append(y)
        print(put_colour(f'纹状体权重加载完成--train label:{y_list}', color='blue'))

    # 2.快速学习（DG）
    # dg_max = torch.tensor([]).cuda()
    if dg_state == None:
        vision1.eval()
        peak_list = None
        dg_weight_save = None
        for epoch in tqdm(range(epochs[1]), colour='#FF6699', position=0):  # 训练DG
            process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
            for i, (x, y) in enumerate(process):
                if i > 9:  # 只用最开始的10类，每类各一个
                    break
                process.set_description(f'快速学习DG-第{epoch + 1}/{epochs[1]}轮训练第{i}/{class_num}类')
                y_ = onehot(y, class_num)
                y_ = torch.tensor(y_)
                x = frame_handle(x, input_dim=224)
                x = torch.tensor(x).unsqueeze(0)
                x = x.to(dtype=torch.float32).cuda()
                y_ = y_.cuda()
                normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
                x = normalize_transform(x)

                # fo = x[0][0].cpu().numpy()
                # plt.imshow(fo)
                # plt.title(f'{i}')
                # plt.show()

                major, _ = vision1(x)
                major = major.clone().detach()
                major = major_handle(major)
                dg_out, dg_weight, peak_list, bm_ = fastpart1(major, torch.tensor(epoch).cuda(), is_train=True, y_=y_,
                                                              class_i=i)
                # dg_max = torch.cat([dg_max, dg_out.max().unsqueeze(0)], dim=0)
                # print(dg_out.max())
                dg_weight_save = dg_weight
        torch.save(dg_weight_save, f'C:/Users/TPG/Desktop/hipnet/Visualization/save/net_state/dg_main10.pth')
        torch.save(fastpart1.dg_max, f'C:/Users/TPG/Desktop/hipnet/results/train/dg_sim')
    else:
        dg_state_load = torch.load(dg_state)
        fastpart1.dg.weights = dg_state_load
        print(put_colour('DG权重加载完成', color='violet'))

    # CA3 train
    if ca3_state == None:
        for epoch in tqdm(range(epochs[2]), colour='#FF6699', position=0):  # 训练CA3
            process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
            for i, (x, y) in enumerate(process):
                if i > 9:  # 只用最开始的10类，每类各一个
                    break
                process.set_description(f'快速学习CA3-第{epoch + 1}/{epochs[2]}轮训练第{i}/{class_num}类')
                y_ = onehot(y, class_num)
                y_ = torch.tensor(y_)
                x = frame_handle(x, input_dim=224)
                x = torch.tensor(x).unsqueeze(0)
                x = x.to(dtype=torch.float32).cuda()
                y_ = y_.cuda()
                y = torch.tensor([y])
                y = y.cuda()
                normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
                x = normalize_transform(x)

                major, _ = vision1(x)
                major = major.clone().detach()
                major = major_handle(major)
                for mi in range(len(major[0])):
                    # assert not torch.max(major[0][mi]) == torch.min(major[0][mi])
                    major[0][mi] = (major[0][mi] - torch.min(major[0][mi])) / (
                            torch.max(major[0][mi]) - torch.min(major[0][mi]))
                # dg_out, dg_weight, peak_list = fastpart1(major, is_train=False)
                # dg_out = dg_out.clone().detach()
                # dg_weight = dg_weight.clone().detach()
                # peak_list = peak_list.clone().detach()
                # Membership, _ = get_Membership(dg_out, peak_list)  # 计算隶属度
                # clue = get_clue(dg_weight, Membership)  # 反求应该被激活的线索
                for m in major[0]:
                    if torch.sum(m) == 1 and m[0, 0] == 1:  # 在无特征时不训练CA3
                        continue
                    m = m.reshape(18 * 18)
                    ca3_out = fastpart2(major, m, is_train=True, y_=y_)  # 使用clue自联想major,在训练阶段每个clue都应该被记忆
                    memory = torch.cat([major.reshape(18 * 18 * 9), y_.squeeze(0)], dim=0)  # 也可以不合并
                    # memory = major.reshape(18 * 18 * 9)
                    # assert torch.max(memory) > 0
                    # torch.save(memory, f'C:/Users/TPG/Desktop/hipnet/results/CA3/fmap/label_epoch_{epoch}_type{y}')
                    ca3_out = ca3_out.unsqueeze(0)  # ^^
                    # loss2 = loss_function1(ca3_out[0][0][:-10], memory[:-10]) + loss_function2(ca3_out[0][0][-10:],
                    #                                                                            memory[-10:]) * 10
                    # loss2 = loss_function1(ca3_out[0][0][:-10], memory[:-10]) + loss_function2(ca3_out[0][:, -10:],
                    #                                                                            y) * 0.1
                    # loss2 = loss_function1(ca3_out[0][0][:-10], memory[:-10])
                    channel_size = 18 * 18
                    loss2 = cal_kl_loss(ca3_out, memory, channel_size) * 1 + loss_function1(ca3_out[0][0][:-10], memory[
                                                                                                                 :-10]) * 1  # + loss_function2(ca3_out[0][:, -10:], y) * 0.1
                    optimizer2.zero_grad()
                    loss2.backward()
                    optimizer2.step()

                    ca3_loss.append(loss2.item())
        ca3_loss = torch.tensor(ca3_loss)
        save_model(fastpart2, 'ca3')
        torch.save(ca3_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ca3_loss')
    else:
        ca3_state_dict = torch.load(ca3_state)
        fastpart2.load_state_dict(ca3_state_dict)
        print(put_colour('CA3权重加载完成', color='yellow'))

    # CA1 train
    if ca1_state == None:
        for epoch in tqdm(range(epochs[0]), colour='#FF6699', position=0):
            process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
            for i, (x, y) in enumerate(process):
                process.set_description(f'CA1 train-第{epoch + 1}/{epochs[0]}轮训练第{i}/{class_num}类')
                y_ = onehot(y, class_num)
                y_ = torch.tensor(y_)
                y = torch.tensor([y])
                x = frame_handle(x, input_dim=224)
                x = torch.tensor(x).unsqueeze(0)
                x = x.to(dtype=torch.float32).cuda()
                y_ = y_.cuda()
                y = y.cuda()
                normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
                x = normalize_transform(x)

                if i <= 9:  # 前10个样本
                    continue
                stride = 56
                clue_max = [None, 0]  # 两个元素：Membership，ms
                dg_weight = None
                major_max = [[None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0],
                             [None, 0], ]
                bm = [None, 0]
                for iii in range((112 // stride + 1) * (112 // stride + 1)):
                    major, _ = vision1(x, nm=True, k=iii, stride=stride)
                    major = major.clone().detach()
                    major = major_handle(major)
                    dg_out, dg_weight, peak_list, bm_ = fastpart1(major, is_train=False)
                    dg_out = dg_out.clone().detach()
                    dg_weight = dg_weight.clone().detach()
                    peak_list = peak_list.clone().detach()
                    Membership, ms = get_Membership(dg_out, peak_list)  # 计算隶属度,Membership为该窗口下最大的胜者细胞
                    major_max = get_major_Membership(dg_out, peak_list, major, major_max)
                    if ms >= clue_max[1]:
                        clue_max[0] = Membership
                        clue_max[1] = ms
                    if bm_[1] > bm[1]:
                        if torch.sum(bm_[0]) == 1 and bm_[0][0][0] == 1:
                            continue
                        bm[0] = bm_[0]
                        bm[1] = bm_[1]
                Membership = clue_max[0]
                # clue_ = get_clue(dg_weight, Membership)  # 反求应该被激活的线索
                clue = bm[0].squeeze(0)  # 反求应该被激活的线索
                # major = get_major(major_max)
                major, _ = vision1(x)  # 普通卷积major
                major = major.clone().detach()
                major = major_handle(major)
                for mi in range(len(major[0])):
                    # assert not torch.max(major[0][mi]) == torch.min(major[0][mi])
                    major[0][mi] = (major[0][mi] - torch.min(major[0][mi])) / (
                            torch.max(major[0][mi]) - torch.min(major[0][mi]))
                ca3_out = fastpart2(major, clue, is_train=False)
                ca3_out = ca3_out.unsqueeze(0)  # ^^
                ca3_out = ca3_out.clone().detach()
                ca1_out_pos = slowlypart_ca1(ca3_out)
                ca1_target_pos = ca1_handle_pos(ca3_out, major)
                CEloss3 = loss_function1(ca1_out_pos[0], ca1_target_pos)
                # channel_size = 18 * 18
                # CEloss3 = loss_function1(ca1_out, ca1_target) + cal_kl_loss_ca1(ca1_out, ca1_target, channel_size)
                optimizer3.zero_grad()
                CEloss3.backward()
                optimizer3.step()
                ca1_loss.append(CEloss3.item())
                torch.cuda.empty_cache()
        ca1_loss = torch.tensor(ca1_loss)
        save_model(slowlypart_ca1, f'ca1')
        torch.save(ca1_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ca1_loss')
    else:
        ca1_state_dict = torch.load(ca1_state)
        slowlypart_ca1.load_state_dict(ca1_state_dict)
        print(put_colour('CA1权重加载完成', color='green'))

    # 3.缓慢学习（指导皮层建立关联）
    if cc_state == None:
        fastpart2.eval()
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
                normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
                x = normalize_transform(x)

                stride = 56
                clue_max = [None, 0]  # 两个元素：Membership，ms
                dg_weight = None
                major_max = [[None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0],
                             [None, 0], ]
                bm = [None, 0]
                for iii in range((112 // stride + 1) * (112 // stride + 1)):
                    major, _ = vision1(x, nm=True, k=iii, stride=stride)
                    major = major.clone().detach()
                    major = major_handle(major)
                    dg_out, dg_weight, peak_list, bm_ = fastpart1(major, is_train=False)
                    dg_out = dg_out.clone().detach()
                    dg_weight = dg_weight.clone().detach()
                    peak_list = peak_list.clone().detach()
                    Membership, ms = get_Membership(dg_out, peak_list)  # 计算隶属度,Membership为该窗口下最大的胜者细胞
                    major_max = get_major_Membership(dg_out, peak_list, major, major_max)
                    if ms >= clue_max[1]:
                        clue_max[0] = Membership
                        clue_max[1] = ms
                    if bm_[1] > bm[1]:
                        if torch.sum(bm_[0]) == 1 and bm_[0][0][0] == 1:
                            continue
                        bm[0] = bm_[0]
                        bm[1] = bm_[1]
                Membership = clue_max[0]
                # clue_ = get_clue(dg_weight, Membership)  # 反求应该被激活的线索
                clue = bm[0].squeeze(0)  # 反求应该被激活的线索
                # major = get_major(major_max)
                major, _ = vision1(x)  # 普通卷积major
                major = major.clone().detach()
                major = major_handle(major)
                for mi in range(len(major[0])):
                    major[0][mi] = (major[0][mi] - torch.min(major[0][mi])) / (
                            torch.max(major[0][mi]) - torch.min(major[0][mi]))
                ca3_out = fastpart2(major, clue, is_train=False)
                ca3_out = ca3_out.unsqueeze(0)  # ^^
                ca3_out = ca3_out.clone().detach()
                # feature_flatten = torch.cat([major.reshape(18 * 18 * 9), y_.squeeze(0)], dim=0)  # todo
                ca1_out_pos = slowlypart_ca1(ca3_out)
                ca1_out = ca1_handle_output(ca3_out, ca1_out_pos).unsqueeze(0)
                # output1, output2, _, _ = slowlypart_2(major, ca1_out, 18)
                output, _, _ = slowlypart_2(major, ca1_out, 18)
                # CEloss4 = loss_function2(output1, y) + loss_function2(output2, y)  # + 0.000001 * l_regularization
                CEloss4 = loss_function2(output, y)
                optimizer4.zero_grad()
                CEloss4.backward()
                optimizer4.step()
                ce_loss.append(CEloss4.item())
                torch.cuda.empty_cache()
                # if epoch == epochs[3] and i == 0:
                #     print(output)
        ce_loss = torch.tensor(ce_loss)
        torch.save(ce_loss, r'C:\Users\TPG\Desktop\hipnet\results\train/ce_loss')
        save_model(slowlypart_2, f'cc')
        print(y_list)
    else:
        cc_state_dict = torch.load(cc_state)
        slowlypart_2.load_state_dict(cc_state_dict)
        print(put_colour('CC权重加载完成'))


def save_model(net, net_name):
    savename = f'{net_name}_main10.pth'
    savepath = os.path.join(args.savefile, savename)
    torch.save(net.state_dict(), savepath)
    print("model has been saved")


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


def test(data, vision1, fastpart1, fastpart2, slowlypart_ca1, slowlypart_2):
    num = int(args.epochst)  # 400
    vision1.eval()
    fastpart2.eval()
    slowlypart_ca1.eval()
    slowlypart_2.eval()
    # 加载权重
    vision_state_dict = torch.load(vision_state)  # 纹状体
    vision1.load_state_dict(vision_state_dict)
    # print('1===============================>')
    # print(vision_state_dict)
    # print('2===============================>')
    # weights = slowlypart_2.state_dict()
    # for name, param in weights.items():
    #     print(f'Layer: {name} | Weights: {param.data}')

    dg_state_load = torch.load(dg_state)  # DG
    fastpart1.dg.weights = dg_state_load
    ca3_state_dict = torch.load(ca3_state)  # CA3
    fastpart2.load_state_dict(ca3_state_dict)
    ca1_state_dict = torch.load(ca1_state)  # CA1
    slowlypart_ca1.load_state_dict(ca1_state_dict)
    cc_state_dict = torch.load(cc_state)  # CC
    slowlypart_2.load_state_dict(cc_state_dict)

    predict_list = []
    fsave = FmapSave()
    process = process_tqdm(data)
    for i, (x, y) in enumerate(process):
        process.set_description(f'测试')
        if i == num:  # 只放前4个简单调试
            break
        y_ = onehot(y)
        y_ = torch.tensor(y_)
        # y__ = y_  # 调试用
        y__ = torch.tensor([1 for i in range(class_num)])

        x = x.squeeze(0)
        x = np.array(x)
        # x = frame_handle(x, input_dim=224)
        x = frame_handle(x.reshape((1, 28, 28)), input_dim=224)  # 使用few shot时启用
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
            clue_max = [None, 0]  # 两个元素：Membership，ms
            dg_weight = None
            major_max = [[None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0], [None, 0],
                         [None, 0], ]
            stride = 56
            log_peak = []
            bm = [None, 0]
            for iii in range((112 // stride + 1) * (112 // stride + 1)):
                major, _ = vision1(x, nm=True, k=iii, stride=stride)
                major = major.clone().detach()
                major = major_handle(major)
                dg_out, dg_weight, peak_list, bm_ = fastpart1(major, is_train=False)
                dg_out = dg_out.clone().detach()
                dg_weight = dg_weight.clone().detach()
                peak_list = peak_list.clone().detach()
                peak, ms = get_Membership(dg_out, peak_list)  # 计算隶属度
                major_max = get_major_Membership(dg_out, peak_list, major, major_max)
                if ms > clue_max[1]:
                    clue_max[0] = peak
                    clue_max[1] = ms
                if bm_[1] > bm[1]:
                    if torch.sum(bm_[0]) == 1 and bm_[0][0][0] == 1:
                        continue
                    bm[0] = bm_[0]
                    bm[1] = bm_[1]
                log_peak.append([peak, ms])
            peak = clue_max[0]
            # print(bm[1])
            # clue = get_clue(dg_weight, peak)  # 反求应该被激活的线索
            # print(y, '=======')
            clue = bm[0].squeeze(0)
            # major = get_major(major_max)  # 眼动major
            # major_tmp, _ = vision1(x)  # 为了测试一下
            # if i == 0:
            #     print(x.max())
            # if i == 0:
            #     weights = vision1.state_dict()
            #     for name, param in weights.items():
            #         print(f'Layer: {name} | Weights: {param.data}')
            major, out = vision1(x)  # 普通卷积major
            # if i == 0:
            #     print(major)
            major = major.clone().detach()
            major = major_handle(major)
            for mi in range(len(major[0])):
                # assert not torch.max(major[0][mi]) == torch.min(major[0][mi])
                major[0][mi] = (major[0][mi] - torch.min(major[0][mi])) / (
                        torch.max(major[0][mi]) - torch.min(major[0][mi]))
            # if i == 0:
            #     print(clue)
            #     print(major)
            ca3_out = fastpart2(major, clue, is_train=False)
            ca3_out = ca3_out.unsqueeze(0)  # ^^
            ca3_out = ca3_out.clone().detach()
            feature_flatten = torch.cat([major.reshape(18 * 18 * 9), y_.squeeze(0)], dim=0)  # todo
            # ca1_out = slowlypart_ca1(ca3_out)
            # if i == 0:
            #     print(ca3_out)
            ca1_out_pos = slowlypart_ca1(ca3_out)
            # if i == 0:
            #     print(ca1_out_pos)
            ca1_out = ca1_handle_output(ca3_out, ca1_out_pos).unsqueeze(0)
            # if i == 0:
            #     print(ca1_out)
            # label_out1, label_out2, sub_out, sc = slowlypart_2(major, ca1_out, 18)
            label_out, sub_out, sc = slowlypart_2(major, ca1_out, 18)
            log_peak_ = torch.tensor(log_peak)
            # if i == 0:
            #     print(label_out)
            if i > -1:
                if not y in fsave.conv_fmap:
                    # print("i:", i, "y:", y)
                    torch.save(label_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/labelout/label_{y}')
                    torch.save(major, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/major/major_{y}')
                    # torch.save(major_tmp, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/major/major__{y}')
                    torch.save(clue, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/clue/clue_{y}')
                    torch.save(ca3_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca3/ca3_{y}')
                    torch.save(dg_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/dg/dg_{y}')
                    torch.save(ca1_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca1_1/ca1_{y}')
                    torch.save(ca1_out_pos, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca1_2/ca1POS_{y}')
                    torch.save(sc, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca1_3/ca1sc_{y}')
                    torch.save(dg_weight, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/dg_w/dg_w_{y}')
                    torch.save(peak_list, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/peak/peak_{y}')
                    torch.save(log_peak_, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/log_peak/log_peak_{y}')
                    torch.save(sub_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/sub/sub_{y}')
                    # print(peak)
                    fsave.conv_fmap.append(y)
        predict_list.append([label_out, y_])  # 2
    # print(predict_list)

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
        #     print('right:', predict, '---', label)
        # else:
        #     print('wrong:', predict, '---', label)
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
    testdata = few_shot_data(args.train_datafile, k=int(args.shotnum))
    # testdata = test_data_load(args.train_datafile)  # 真正的测试集
    # 2.加载海马网络
    vision1 = Vission_part_major9()  # 用于对比的原型网络
    vision1.cuda()
    fast_part1 = Fast_learning_part1_fuzzy()
    fast_part1.cuda()
    fast_part2 = Fast_learning_part2()
    fast_part2.cuda()
    slowly_part_ca1 = Slowly_learning_ca1()
    slowly_part_ca1.cuda()
    slowly_part_2 = Slowly_learning_sub_ec5_cc()
    slowly_part_2.cuda()

    loss_function1 = torch.nn.MSELoss()
    loss_function2 = torch.nn.CrossEntropyLoss()
    optimizer1 = torch.optim.Adam(vision1.parameters(), lr=float(args.lr_v_1))  # todo:lr
    optimizer2 = torch.optim.Adam(fast_part2.parameters(), lr=float(args.lr2))
    optimizer3 = torch.optim.Adam(slowly_part_ca1.parameters(), lr=float(args.lr_ca1), betas=(0.9, 0.999))
    optimizer4 = torch.optim.Adam(slowly_part_2.parameters(), lr=float(args.lr))

    epochs1 = int(args.epochs1)
    epochs2 = int(args.epochs2)
    epochs3 = int(args.epochs3)
    epochs4 = int(args.epochs4)
    epochs_v1 = int(args.epochs_v1)
    epochs = (epochs1, epochs2, epochs3, epochs4, epochs_v1)

    vision_state = args.vstate
    dg_state = args.dgstate
    ca3_state = args.ca3state
    ca1_state = args.ca1state
    cc_state = args.ccstate
    net_state = [vision_state, dg_state, None, None, None]  # 加载模型选项:v,dg,ca3,ca1,sub and cc
    # net_state = [None, None, None, None, None]  # 完全训练时使用
    # 3.训练海马网络
    if args.train_datafile == 'FashionMNIST':
        class_num = 10
    else:
        class_num = 1000
    train(traindata, vision1, fast_part1, fast_part2, slowly_part_ca1, slowly_part_2, optimizer1, optimizer2,
          optimizer3, optimizer4, loss_function1, loss_function2, epochs, class_num, net_state=net_state)  #
    # 4.保存模型参数
    # save_model()
    # 5.验证模型效果
    test(testdata, vision1, fast_part1, fast_part2, slowly_part_ca1, slowly_part_2)
