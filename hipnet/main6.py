"""
image classification training
"""
from integration import Vision_part, Fast_learning_part1, Fast_learning_part2, Slowly_learning_part, \
    Vision_part_resnet_freeze, Vision_part_resnet_1, Vision_part_resnet_2, Vision_part_unet, Vision_part_att_2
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

torch.backends.cudnn.enabled = True
torch.backends.cudnn.benchmark = True


def arg_init():
    parser = argparse.ArgumentParser(description='')
    # parser.add_argument('--net_cfg', dest='cfgfile', help='网络模型配置文件地址', default='config/c53.cfg', type=str)
    parser.add_argument('--train_dataset', dest='train_datafile', help='数据集地址', default='FashionMNIST',
                        type=str)  # cifar,ImageNet
    parser.add_argument('--test_dataset', dest='test_datafile', help='数据集地址', default='', type=str)
    parser.add_argument('--learning_rate_freeze', dest='lr_freeze', help='学习率', default='0.001')  # freeze
    parser.add_argument('--learning_rate_v_1', dest='lr_v_1', help='学习率', default='0.0001')  # v1
    parser.add_argument('--learning_rate_v_2', dest='lr_v_2', help='学习率', default='0.0005')  # v2
    parser.add_argument('--learning_rate', dest='lr', help='学习率', default='0.00001')
    parser.add_argument('--learning_rate2', dest='lr2', help='CA3学习率', default='0.00001')  # 0.000001
    parser.add_argument('--save_path', dest='savefile', help='模型参数保存地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state', type=str)
    parser.add_argument('--inp_dim', dest='inp_dim', help='网络要处理的图片尺寸', default='224', type=str)
    parser.add_argument('--epochs_freeze', dest='epochs_freeze', help='vision训练轮数', default='90', type=str)  # 100
    parser.add_argument('--epochs_v_1', dest='epochs_v_1', help='vision训练轮数', default='30000', type=str)  # 100
    parser.add_argument('--epochs_v_2', dest='epochs_v_2', help='vision训练轮数', default='500', type=str)  # 100
    parser.add_argument('--epoch1', dest='epochs1', help='vision训练轮数', default='2', type=str)  # 20
    parser.add_argument('--epoch2', dest='epochs2', help='DG训练轮数', default='2', type=str)  # 80
    parser.add_argument('--epoch3', dest='epochs3', help='CA3训练轮数', default='2', type=str)  # 30
    parser.add_argument('--epoch4', dest='epochs4', help='缓慢学习训练轮数', default='2', type=str)  # 200
    parser.add_argument('--class_num', dest='clsnum', help='类别数量', default='10', type=str)
    parser.add_argument('--shot_num', dest='shotnum', help='样本数量', default='2', type=str)
    parser.add_argument('--vision_state', dest='vstate', help='视觉网络权重地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state\vision_1711819664.1764154_1.0_3shot.pth',
                        type=str)
    parser.add_argument('--vision_freeze_state', dest='vfreezestate', help='视觉网络权重地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state\vision1_freeze_1722775268.2423146.pth',
                        type=str)
    parser.add_argument('--v1_state', dest='v1state', help='视觉网络权重地址',
                        default=r'C:\Users\TPG\Desktop\hipnet\Visualization\save\net_state\vision1_1722828258.0146646.pth',
                        type=str)

    return parser.parse_args()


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


def train(data, vision1, vision1_freeze, vision2, fastpart1, fastpart2, slowlypart, optimizer1_1, optimizer1_2,
          optimizer1_freeze, optimizer2, optimizer3, loss_function1, loss_function2, epochs=(10, 10, 10, 10),
          class_num=10, vision_state=None, v1_state=None, v2_state=None):
    y_list = []  # 记录训练集类别
    vision1_freeze.train()
    vision1.train()
    vision2.train()
    fastpart2.train()
    slowlypart.train()
    train_loss = []
    ce_loss = []
    ca3_loss = []
    vision_loss_base = []
    vision_loss_1 = []
    vision_loss_2 = []
    predict_list = []  # 记录预测与标签
    print('训练开始==============================')
    state = None
    if state == None:  # 如果加载卷积权重就不再重新训练
        if vision_state == None:
            # 1.得到视觉基础特征===============================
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

                    output, _, _ = vision1_freeze(x)  # 这里训练用于对比的原型网络
                    CEloss1_base = loss_function2(output, y)
                    optimizer1_freeze.zero_grad()
                    CEloss1_base.backward()
                    optimizer1_freeze.step()
                    vision_loss_base.append(CEloss1_base.item())
                    # for name, parms in vision1_freeze.named_parameters():
                    #     print('-->name:', name, '-->grad_requirs:', parms.requires_grad, '--weight', torch.mean(parms.data),
                    #           ' -->grad_value:', torch.mean(parms.grad))
            save_model(vision1_freeze, 'vision1_freeze')
        else:
            freeze_state_dict = torch.load(vision_state)
            vision1_freeze.load_state_dict(freeze_state_dict)
        # 2.得到视觉不变性===========================
        if v1_state == None:
            vision1_freeze.eval()
            for epoch in tqdm(range(epochs[5])):
                process = process_tqdm(data, colour='#40E0D0', position=0)
                for i, (x, y) in enumerate(process):
                    if epoch == 0:
                        y_list.append(y)
                        torch.save(x, f'C:/Users/TPG/Desktop/hipnet/data/fashionMNIST10/type{y}')
                    process.set_description(f'vision不变性训练-第{epoch + 1}/{epochs[5]}轮训练第{i}/{class_num}类')
                    y = torch.tensor([y])
                    x = frame_handle(x, input_dim=224)
                    x = torch.tensor(x).unsqueeze(0)
                    x = x.to(dtype=torch.float32).cuda()
                    y = y.cuda()
                    normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
                    x = normalize_transform(x)
                    output, fea_out, _ = vision1_freeze(x)
                    output = output.clone().detach()
                    fea_out = fea_out.clone().detach()
                    # 数据增强
                    # size_0 = cv2.imread(r'C:\Users\TPG\Desktop\hipnet\data\size_0.png')
                    # size_0 = cv2.resize(size_0, (224, 224))
                    # pos_0 = cv2.imread(r'C:\Users\TPG\Desktop\hipnet\data\pos_0.png')
                    # pos_0 = cv2.resize(pos_0, (224, 224))
                    # color_0 = cv2.imread(r'C:\Users\TPG\Desktop\hipnet\data\color_0.png')
                    # color_0 = cv2.resize(color_0, (224, 224))
                    x1, size_0_trans, ratio = Size_transformation(x)
                    x2, pos_0_trans = Position_transformation(x1, ratio)
                    # x3, color_0_trans = Color_transformation(x2)
                    x3 = np.array(x2)
                    toTensors = transforms.ToTensor()
                    x3 = toTensors(x3).unsqueeze(0).cuda()
                    fea_out_ = vision1(x3)
                    # fo = fea_out[0][0].cpu().numpy()
                    # plt.imshow(fo)
                    # plt.show()
                    loss1_1_fea = loss_function1(fea_out_[:, :16, :, :], fea_out[:, :16, :, :])  # 3种变换各1通道，512-3=509
                    # loss1_1_size = loss_function1(fea_out_[:, -3, :, :], size_0_trans)
                    # loss1_1_pos = loss_function1(fea_out_[:, -2, :, :], pos_0_trans)
                    # loss1_1_color = loss_function1(fea_out_[:, -1, :, :], color_0_trans)

                    loss1_1 = loss1_1_fea  # + loss1_1_size + loss1_1_pos + loss1_1_color  # todo：权重

                    optimizer1_1.zero_grad()
                    loss1_1.backward()
                    optimizer1_1.step()
                    vision_loss_1.append(loss1_1.item())

                    # for name, parms in vision1.named_parameters():
                    #     print('-->name:', name, '-->grad_requirs:', parms.requires_grad, '--weight', torch.mean(parms.data),
                    #           ' -->grad_value:', torch.mean(parms.grad))
            save_model(vision1, 'vision1')
        else:
            state_dict = torch.load(v1_state)
            vision1.load_state_dict(state_dict)

        # 3.得到目标不变性====================================================
        vision1_freeze.eval()
        vision1.eval()
        for epoch in tqdm(range(epochs[6])):
            process = process_tqdm(data, colour='#40E0D0', position=0)
            for i, (x, y) in enumerate(process):
                if epoch == 0:
                    y_list.append(y)
                    torch.save(x, f'C:/Users/TPG/Desktop/hipnet/data/fashionMNIST10/type{y}')
                process.set_description(f'vision不变性训练-第{epoch + 1}/{epochs[6]}轮训练第{i}/{class_num}类')
                y = torch.tensor([y])
                x = frame_handle(x, input_dim=224)
                x = torch.tensor(x).unsqueeze(0)
                x = x.to(dtype=torch.float32).cuda()
                y = y.cuda()
                normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
                x = normalize_transform(x)
                class_10 = []
                if len(class_10) < 10:  # 保存前10个作为原型
                    class_10.append([x.clone().detach(), y.clone().detach()])
                if i < 10:
                    _, fea_out, obj_fea = vision1_freeze(x)
                else:
                    for xy in class_10:
                        if y == xy[1]:
                            _, fea_out, obj_fea = vision1_freeze(xy[0])
                            break
                fea_out = fea_out.clone().detach()
                obj_fea = obj_fea.clone().detach()

                # =============
                fo = x[0][0].cpu().numpy()
                plt.imshow(fo)
                plt.title(f'{i}')
                plt.show()
                fo = fea_out[0][0].cpu().numpy()
                plt.imshow(fo)
                plt.title(f'{i}')
                plt.show()
                fo = obj_fea[0][0].cpu().numpy()
                plt.imshow(fo)
                plt.title(f'{i}')
                plt.show()
                # =============
                fea_out_ = vision1(x)
                fea_out_ = fea_out_[:, :16, :, :]
                fea_out_ = fea_out_.clone().detach()
                v2_fea_out = vision2(x, fea_out_)

                # loss1_2_fea = loss_function1(v2_fea_out, obj_fea)
                loss1_2_fea = loss_sim(v2_fea_out, obj_fea, loss_function1)

                optimizer1_2.zero_grad()
                loss1_2_fea.backward()
                optimizer1_2.step()
                vision_loss_2.append(loss1_2_fea.item())

    else:
        # state_dict = torch.load(vision_state)
        # vision.load_state_dict(state_dict)
        ...
    # 4.快速学习（DG）
    vision2.eval()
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
            normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
            x = normalize_transform(x)

            fea_out = vision1(x)
            fea_out = fea_out[:, :16, :, :]
            fea_out = fea_out.clone().detach()
            obj_out = vision2(x, fea_out)
            obj_out = obj_out.clone().detach()
            feature_flatten = obj_out.flatten()
            dg_out = fastpart1(feature_flatten, torch.tensor(epoch).cuda(), is_train=True, y_=y_)
            # dg_index = sparse(dg_out)

    for epoch in tqdm(range(epochs[2]), colour='#FF6699', position=0):  # 训练CA3
        process = process_tqdm(data, colour='#40E0D0', position=0)  # , desc=f'第{epoch + 1}轮训练'
        for i, (x, y) in enumerate(process):
            process.set_description(f'快速学习CA3-第{epoch + 1}/{epochs[2]}轮训练第{i}/{class_num}类')
            y_ = onehot(y, class_num)
            y_ = torch.tensor(y_)
            # y = torch.tensor([y])
            x = frame_handle(x, input_dim=224)
            x = torch.tensor(x).unsqueeze(0)
            x = x.to(dtype=torch.float32).cuda()
            y_ = y_.cuda()
            # y = y.cuda()
            normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
            x = normalize_transform(x)

            fea_out = vision1(x)
            fea_out = fea_out[:, :16, :, :]
            fea_out = fea_out.clone().detach()
            obj_out = vision2(x, fea_out)
            obj_out = obj_out.clone().detach()
            feature_flatten = obj_out.flatten()
            dg_out = fastpart1(feature_flatten, is_train=False)
            dg_out = dg_out.clone().detach()
            feature_flatten = feature_flatten.clone().detach()
            ca3_out = fastpart2(dg_out, feature_flatten, is_train=True, y_=y_)
            # memory = feature_flatten  #
            memory = torch.cat([feature_flatten, y_.squeeze(0)], dim=0)
            torch.save(memory, f'C:/Users/TPG/Desktop/hipnet/results/CA3/fmap/label_epoch_{epoch}_type{y}')
            ca3_out = ca3_out.unsqueeze(0)  # ^^
            loss2 = loss_function1(ca3_out[0][0][:-10], memory[:-10]) + loss_function1(ca3_out[0][0][-10:],
                                                                                       memory[-10:]) * 10
            # CEloss2 = loss_function1(ca3_out[0][0][-10:],  # loss_function1(ca3_out[0][0][:-10], memory[:-10]) +
            #                          memory[-10:]) * 10
            optimizer2.zero_grad()
            loss2.backward()
            optimizer2.step()

            ca3_loss.append(loss2.item())

    # 3.缓慢学习（指导皮层建立关联）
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

            fea_out = vision1(x)
            fea_out = fea_out[:, :16, :, :]
            fea_out = fea_out.clone().detach()
            obj_out = vision2(x, fea_out)
            obj_out = obj_out.clone().detach()
            feature_flatten = obj_out.flatten()
            dg_out = fastpart1(feature_flatten, is_train=False)
            dg_out = dg_out.clone().detach()
            feature_flatten = feature_flatten.clone().detach()
            ca3_out = fastpart2(dg_out, feature_flatten, is_train=False)
            ca3_out = ca3_out.unsqueeze(0)  # ^^
            ca3_out = ca3_out.clone().detach()
            feature_flatten = torch.cat([feature_flatten, y_.squeeze(0)], dim=0)
            fea_out, label_out, _, _, _ = slowlypart(ca3_out, feature_flatten, 7)

            # L12正则化
            # l_regularization = torch.tensor(0.).cuda()
            # for param in slowlypart.parameters():
            #     l_regularization += torch.norm(param, 1)

            # loss = loss_function(output[0][:1567], cc1_input[0][1567])  # 图像损失暂时不用
            CEloss3 = loss_function2(label_out, y)  # + 0.000001 * l_regularization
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
    vision_loss_base = torch.tensor(vision_loss_base)
    torch.save(vision_loss_base, r'C:\Users\TPG\Desktop\hipnet\results\train/vision_loss_base')
    vision_loss_1 = torch.tensor(vision_loss_1)
    torch.save(vision_loss_1, r'C:\Users\TPG\Desktop\hipnet\results\train/vision_loss_1')
    vision_loss_2 = torch.tensor(vision_loss_2)
    torch.save(vision_loss_2, r'C:\Users\TPG\Desktop\hipnet\results\train/vision_loss_2')
    print(y_list)


def save_model(net, net_name):
    savename = f'{net_name}_{time.time()}.pth'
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


def test(data, vision1, vision1_freeze, vision2, fastpart1, fastpart2, slowlypart):
    vision1.eval()
    vision1_freeze.eval()
    vision2.eval()
    fastpart2.eval()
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
        normalize_transform = transforms.Normalize(mean=[0.5], std=[0.5])
        x = normalize_transform(x)

        with torch.no_grad():
            fea_out = vision1(x)
            fea_out = fea_out.clone().detach()
            obj_out = vision2(x, fea_out)
            obj_out = obj_out.clone().detach()
            feature_flatten = obj_out.flatten()
            dg_out = fastpart1(feature_flatten, is_train=False)
            dg_out = dg_out.clone().detach()
            feature_flatten = feature_flatten.clone().detach()
            ca3_out = fastpart2(dg_out, feature_flatten, is_train=False)
            ca3_out = ca3_out.unsqueeze(0)  # ^^
            ca3_out = ca3_out.clone().detach()
            feature_flatten = torch.cat([feature_flatten, y_.squeeze(0)], dim=0)
            fea_out, label_out, _, _, _ = slowlypart(ca3_out, feature_flatten, 7)

            # if not y in fsave.conv_fmap:
            #     torch.save(on_output, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/conv/conv_{y}')
            #     fsave.conv_fmap.append(y)
            # feature_flatten, all_flatten, fbox_1, error = Feature_extraction(on_output, y_=y__)  # 作为EC2
            # if error:
            #     print(f'{i}发生error,已跳过')
            #     continue
            # if not y in fsave.ec2_feature:
            #     torch.save(feature_flatten, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ec2/ec2_{y}')
            #     fsave.ec2_feature.append(y)
            # dg_out = fastpart1(feature_flatten[:-10], is_train=False)
            # ca3_out = fastpart2(dg_out, feature_flatten[:-10], is_train=False)
            # ca3_out = ca3_out.unsqueeze(0)  # ^^
            # if not y in fsave.ca3_feature:
            #     torch.save(ca3_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca3/ca3_{y}')
            #     fsave.ca3_feature.append(y)
            # fea_out, label_out, ca1_out, sub_out, ec5_out = slowlypart(ca3_out, feature_flatten, fbox_1)
            # if not y in fsave.ca1_output:
            #     torch.save(ca1_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca1_1/ca1_{y}')
            #     torch.save(sub_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/sub/sub_{y}')
            #     torch.save(ec5_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ec5/ec5_{y}')
            #     fsave.ca1_output.append(y)
            # if i > 60 and y == 0:
            #     torch.save(feature_flatten, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ec2/ec22_{y}')
            #     torch.save(ca3_out, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/ca3/ca32_{y}')
            #     torch.save(on_output, f'C:/Users/TPG/Desktop/hipnet/Visualization/fmap/conv/conv2_{y}')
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
    vision1 = Vision_part_resnet_1()
    vision1.cuda()
    vision1_freeze = Vision_part_resnet_freeze()  # 用于对比的原型网络
    vision1_freeze.cuda()
    vision2 = Vision_part_att_2()
    vision2.cuda()
    fast_part1 = Fast_learning_part1()
    fast_part1.cuda()
    fast_part2 = Fast_learning_part2()
    fast_part2.cuda()
    slowly_part = Slowly_learning_part()
    slowly_part.cuda()

    loss_function1 = torch.nn.MSELoss()
    loss_function2 = torch.nn.CrossEntropyLoss()
    optimizer1_1 = torch.optim.Adam(vision1.parameters(), lr=float(args.lr_v_1))  # todo:lr
    optimizer1_freeze = torch.optim.Adam(vision1_freeze.parameters(), lr=float(args.lr_freeze))
    optimizer1_2 = torch.optim.Adam(vision2.parameters(), lr=float(args.lr_v_2))  # todo:lr
    optimizer2 = torch.optim.Adam(fast_part2.parameters(), lr=float(args.lr2))
    optimizer3 = torch.optim.Adam(slowly_part.parameters(), lr=float(args.lr))
    # optimizer = torch.optim.SGD(hipnet.parameters(), lr=float(args.lr))
    epochs1 = int(args.epochs1)
    epochs2 = int(args.epochs2)
    epochs3 = int(args.epochs3)
    epochs4 = int(args.epochs4)
    epochs_freeze = int(args.epochs_freeze)
    epochs_v_1 = int(args.epochs_v_1)
    epochs_v_2 = int(args.epochs_v_2)
    epochs = (epochs1, epochs2, epochs3, epochs4, epochs_freeze, epochs_v_1, epochs_v_2)
    # 3.训练海马网络
    if args.train_datafile == 'FashionMNIST':
        class_num = 10
    else:
        class_num = 1000
    train(traindata, vision1, vision1_freeze, vision2, fast_part1, fast_part2, slowly_part, optimizer1_1,
          optimizer1_2, optimizer1_freeze, optimizer2, optimizer3, loss_function1, loss_function2, epochs, class_num,
          vision_state=args.vfreezestate, v1_state=args.v1state)  #
    # 4.保存模型参数
    # save_model()
    # 5.验证模型效果
    # test(testdata, vision1, vision1_freeze, vision2, fast_part1, fast_part2, slowly_part)
