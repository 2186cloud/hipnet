from modules.Vision import OpticNerve, OpticNerve_, OpticNerve_s, OpticNerve_ZF, OpticNerve_ZF_2, \
    OpticNerve_Feature_invariance_ResNet_freeze, OpticNerve_Feature_invariance_ResNet_1, \
    OpticNerve_Feature_invariance_ResNet_2, OpticNerve_Feature_invariance_UNet, densenet_1, \
    OpticNerve_Feature_invariance_UNet_1, OpticNerve_Feature_invariance_attention_2, OpticNerve_Eye_Movement_Mask, \
    OpticNerve_Eye_Movement_Mask_2, OpticNerve_Eye_Movement_Mask_A,OpticNerve_Eye_Movement_Mask_3
from modules.Cerebral_cortex import CerebralCortexLayer1, CerebralCortexLayer2, CerebralCortexLayer1_, \
    CerebralCortexLayer2_label2feature, CerebralCortexLayer2_feature2label, CerebralCortexLayer1_f2l, \
    CerebralCortexLayer1_l2f
from modules.Hippocampus import EntorhinalCortex2, EntorhinalCortex3, EntorhinalCortex5, DentateGyrus, CA3, CA1, \
    Subiculum, DentateGyrus_1step, EntorhinalCortex5_, Subiculum_, CA1_, CA1_Attention, Subiculum_add, \
    EntorhinalCortex5_cat, CA3_HL, CA3_HP, CA3_DHNN, CA1_Attention_4, DentateGyrus_fuzzy, SUB_EC5_CC, CA1_Attention_5, \
    CA1_Attention_6, CA1_mlp, EC5_CC, SUB_mmatt, CA1_UNet, CA1_CNN,EC5_CC_2
import torch.nn as nn
import torch
import cv2
from modules.utils import dg_save, ca3_save
import copy

"""
HIPNet的batch size一般就是1
"""


class Brain1(nn.Module):
    def __init__(self, is_train=True, dg_pth=None):
        super(Brain1, self).__init__()
        # self.on = OpticNerve()
        self.on_resnet = OpticNerve_Feature_invariance_ResNet_1()
        self.om_unet = OpticNerve_Feature_invariance_UNet()
        self.cc1 = CerebralCortexLayer1()
        self.cc2 = CerebralCortexLayer2()
        self.ec2 = EntorhinalCortex2()
        self.ec3 = EntorhinalCortex3()
        self.ec5 = EntorhinalCortex5()
        self.dg = DentateGyrus_1step(re=100)
        self.ca3 = CA3()
        self.ca1 = CA1()
        self.sub = Subiculum()
        self.cc1_ = CerebralCortexLayer1_()
        self.flatten = nn.Flatten()
        if not is_train:
            self.dg.load(dg_pth)

    def forward(self, x_pic, x_other, i=0, is_train=True, y_=None):  # x_other用label表示,i睡眠周期
        on_output = self.on(x_pic)
        on_output = self.flatten(on_output)  # 图像信息
        cc1_input = torch.cat([on_output, x_other], dim=1)  # todo:这里可能维度不一致
        cc1_output = self.cc1(cc1_input)
        ec2_output = self.ec2(cc1_output)
        if is_train:
            # print('ec2_output:',ec2_output)
            dg_output = self.dg.train(ec2_output, i)  # todo:dg的权重需要单独保存  ,i
            dg_save(dg_output, y_, i)  # 保存DG特征图
        else:
            dg_output = self.dg.test(ec2_output)
        dg_output = dg_output.cuda()
        ca3_output = self.ca3(dg_output, ec2_output, dg_output)
        if is_train:
            ca3_save(ca3_output, y_, i)  # 保存CA3特征图
        ec3_output = self.ec3(ec2_output)
        ca1_output = self.ca1(ca3_output, ec3_output)
        sub_output = self.sub(ca1_output, ec3_output)
        ec5_output = self.ec5(ec3_output, ca1_output, sub_output)
        cc2_output = self.cc2(sub_output, ec5_output)
        output = self.cc1_(cc2_output)
        return output, cc1_input


class Brain2(nn.Module):
    def __init__(self, is_train=True, dg_pth=None):
        super(Brain2, self).__init__()
        # self.on = OpticNerve()  # 794
        # self.on = OpticNerve_()  # 12554
        self.on = OpticNerve_s()
        # self.cc1 = CerebralCortexLayer1()
        self.cc2 = CerebralCortexLayer2()
        self.ec2 = EntorhinalCortex2()
        self.ec3 = EntorhinalCortex3()
        # self.ec5 = EntorhinalCortex5()
        self.ec5 = EntorhinalCortex5_()  # -----
        self.dg = DentateGyrus_1step(re=100, weight_init='ra')
        self.ca3 = CA3()
        # self.ca1 = CA1()
        self.ca1 = CA1_()  # -----
        # self.sub = Subiculum()
        self.sub = Subiculum_()  # -----
        self.cc1_ = CerebralCortexLayer1_()
        self.cc1 = nn.Flatten()  # 展平即是皮质
        if not is_train:
            self.dg.load(dg_pth)

    def forward(self, x_pic, i=0, is_train=True, y_=None):  # x_other用label表示,i睡眠周期
        on_output = self.on(x_pic)
        cc1_output = self.cc1(on_output)  # 图像信息
        # cc1_input = torch.cat([on_output, x_other], dim=1)  # todo:这里可能维度不一致
        # cc1_output = self.cc1(cc1_input)
        ec2_output = cc1_output
        # ec2_output = self.ec2(cc1_output)  # 由于没有多模态所以是直等，否则在此处拼接多模态信息
        if is_train:
            # print('ec2_output:',ec2_output)
            dg_output = self.dg.train(ec2_output, i)  # todo:dg的权重需要单独保存  ,i
            dg_save(dg_output, y_, i)  # 保存DG特征图
        else:
            dg_output = self.dg.test(ec2_output)
        dg_output = dg_output.cuda()
        ca3_output = self.ca3(dg_output, ec2_output, dg_output)
        if is_train:
            ca3_save(ca3_output, y_, i)  # 保存CA3特征图
        ec3_output = self.ec3(ec2_output)
        ca1_output = self.ca1(ca3_output, ec3_output)
        sub_output = self.sub(ca1_output, ec3_output)
        ec5_output = self.ec5(ec3_output, ca1_output, sub_output)
        cc2_output = self.cc2(sub_output, ec5_output)
        output = self.cc1_(cc2_output)
        return output, cc1_output


# 把网络分成三部分加载
class Vision_part(nn.Module):
    def __init__(self, class_num=10):
        super(Vision_part, self).__init__()
        self.on = OpticNerve_ZF()  # OpticNerve_ZF(16channel)
        self.flatten = nn.Flatten()
        self.mlp = nn.Sequential(
            nn.Linear(in_features=11664, out_features=2048),  # 11664(16);93312(128)
            nn.ReLU(),
            nn.Linear(in_features=2048, out_features=1024),
            nn.ReLU(),
            nn.Linear(in_features=1024, out_features=class_num),
        )

    def forward(self, x):
        on_output = self.on(x)
        cc1_out = self.flatten(on_output)
        result = self.mlp(cc1_out)
        return result, cc1_out, on_output


class Vision_part_resnet_freeze(nn.Module):
    def __init__(self, class_num=10):
        super(Vision_part_resnet_freeze, self).__init__()
        self.on = OpticNerve_Feature_invariance_ResNet_freeze()

    def forward(self, x):
        output, fea_out, out_obj = self.on(x)
        return output, fea_out, out_obj  # 用于训练的输出，特征


class Vision_part_resnet_1(nn.Module):
    def __init__(self, class_num=10):
        super(Vision_part_resnet_1, self).__init__()
        self.on = densenet_1()
        # self.on = OpticNerve_Feature_invariance_UNet_1()

    def forward(self, x):
        fea_out = self.on(x)
        return fea_out  # 用于训练的输出，特征


class Vision_part_resnet_2(nn.Module):
    def __init__(self, class_num=10):
        super(Vision_part_resnet_2, self).__init__()
        self.on = OpticNerve_Feature_invariance_ResNet_2()

    def forward(self, x):
        fea_out = self.on(x)
        return fea_out  # 用于训练的输出，特征


class Vision_part_att_2(nn.Module):
    def __init__(self, class_num=10):
        super(Vision_part_att_2, self).__init__()
        self.on = OpticNerve_Feature_invariance_attention_2()

    def forward(self, x, x_v1):
        fea_out = self.on(x, x_v1)
        return fea_out  # 用于训练的输出，特征


class Vision_part_unet(nn.Module):
    def __init__(self):
        super(Vision_part_unet, self).__init__()
        self.on = OpticNerve_Feature_invariance_UNet()

    def forward(self, x):
        output, fea_out = self.on(x)
        return output, fea_out  # 用于训练的输出，特征


class Vission_part_major9(nn.Module):
    def __init__(self):
        super(Vission_part_major9, self).__init__()
        self.on = OpticNerve_Eye_Movement_Mask_2()

    def forward(self, x, nm=False, k=0, stride=1):
        major, out = self.on(x, nm=nm, k=k, stride=stride)
        return major, out


class Fast_learning_part1(nn.Module):
    def __init__(self):
        super(Fast_learning_part1, self).__init__()
        # self.ec2 = self.normalized
        self.dg = DentateGyrus_1step(re=100, weight_init='ra')
        # self.ca3 = CA3()

    def normalized(self, x):
        x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))
        return x

    def forward(self, x, i=0, is_train=True, y_=None):
        # ec2_output = self.ec2(x)
        if is_train:
            # print('ec2_output:',ec2_output)
            dg_output = self.dg.train(x, i)  # todo:dg的权重需要单独保存  ,i
            dg_save(dg_output, y_, i)  # 保存DG特征图
        else:
            dg_output = self.dg.test(x)
        dg_output = dg_output.cuda()
        # ca3_output = self.ca3(dg_output, ec2_output, dg_output)
        # if is_train:
        #     ca3_save(ca3_output, y_, i)  # 保存CA3特征图
        return dg_output


class Fast_learning_part1_fuzzy(nn.Module):
    def __init__(self):
        super(Fast_learning_part1_fuzzy, self).__init__()
        # self.ec2 = self.normalized
        self.dg = DentateGyrus_fuzzy(re=100, weight_init='ra')
        self.ft = nn.Flatten()
        self.dg_max = torch.tensor([]).cuda()

    def normalized(self, x):
        x = (x - torch.min(x)) / (torch.max(x) - torch.min(x))
        return x

    def forward(self, x, i=0, is_train=True, y_=None, class_i=0):
        # ec2_output = self.ec2(x)
        if is_train:
            bm = [None, 0]
            dg_all = torch.tensor([]).cuda()
            for k in range(len(x[0])):  # 每个主特征都占据一峰
                xk = x[:, k, :, :]
                if xk.max() == xk.min():  # 如果是0就跳过训练
                    continue
                xk = self.ft(xk)
                dg_output, dg_weight, peak_list = self.dg.train(xk[0], i, class_i=class_i,
                                                                major_i=k)  # todo:dg的权重需要单独保存  ,i
                # dg_save(dg_output, y_, i)  # 保存DG特征图
                dg_all = torch.cat([dg_all, dg_output.unsqueeze(0)], dim=0)
            self.dg_max = torch.cat([self.dg_max, dg_all.max().unsqueeze(0)], dim=0)

        else:
            dg_all = torch.tensor([]).cuda()
            bm = [None, 0]
            for k in range(len(x[0])):
                xk = x[:, k, :, :]
                if xk.max() == xk.min():  # 如果是0就跳过
                    continue
                xk = self.ft(xk)
                dg_output, dg_weight, peak_list = self.dg.test(xk[0])
                dg_all = torch.cat([dg_all, dg_output.unsqueeze(0)], dim=0)
                if dg_output.max() > bm[1]:
                    if torch.sum(xk) == 1:
                        continue
                    bm[0] = xk
                    bm[1] = dg_output.max()

        dg_out = dg_output.cuda()
        dg_weight = dg_weight.cuda()
        peak_list = peak_list.cuda()
        return dg_all, dg_weight, peak_list, bm


class Fast_learning_part2(nn.Module):
    def __init__(self):
        super(Fast_learning_part2, self).__init__()
        # self.ca3 = CA3()
        self.ca3 = CA3_HP()

    def forward(self, x_dg, x_ec2, i=0, is_train=True, y_=None):
        ca3_output = self.ca3(x_dg, x_ec2, x_dg)
        # if is_train:
        #     ca3_save(ca3_output, y_, i)  # 保存CA3特征图
        return ca3_output


class Fast_learning_parts2_MHNN(nn.Module):
    def __init__(self):
        super(Fast_learning_parts2_MHNN, self).__init__()
        self.ca3 = CA3()

    def forward(self, dg_output, ec2_output):
        ca3_output = self.ca3(dg_output, ec2_output, dg_output)
        return ca3_output


class Fast_learning_parts2_Pseudo_frequency(nn.Module):
    def __init__(self):
        super(Fast_learning_parts2_Pseudo_frequency, self).__init__()
        self.ca3_1 = CA3_DHNN()
        self.ca3_2 = CA3_DHNN()
        self.ca3_3 = CA3_DHNN()
        self.ca3_4 = CA3_DHNN()
        self.ca3_5 = CA3_DHNN()

    def forward(self, x_in, is_train=True, bias=None):
        x = copy.deepcopy(x_in)
        if is_train:
            x0 = self.ca3_1.learn(x[0])
            x1 = self.ca3_2.learn(x[1])
            x2 = self.ca3_3.learn(x[2])
            x3 = self.ca3_4.learn(x[3])
            x4 = self.ca3_5.learn(x[4])
        else:
            x0 = self.ca3_1.fit(x[0], bias, 0)
            x1 = self.ca3_2.fit(x[1], bias, 1)
            x2 = self.ca3_3.fit(x[2], bias, 2)
            x3 = self.ca3_4.fit(x[3], bias, 3)
            x4 = self.ca3_5.fit(x[4], bias, 4)
        x = x0[:-10] + x1[:-10] + x2[:-10] + x3[:-10] + x4[:-10]
        x = torch.cat([x, x1[-10:]])
        return x


class Slowly_learning_part(nn.Module):
    def __init__(self):
        super(Slowly_learning_part, self).__init__()
        # self.ec3 = EntorhinalCortex3()
        self.ca1 = CA1_Attention_4(emb_size=18 * 18)  # es
        self.sub = Subiculum_add
        self.ec5 = EntorhinalCortex5_cat
        # self.cc2 = CerebralCortexLayer2()
        self.cc2_l2f = CerebralCortexLayer2_label2feature()
        self.cc2_f2l = CerebralCortexLayer2_feature2label()
        # self.cc1_ = CerebralCortexLayer1_()
        self.cc1_l2f = CerebralCortexLayer1_l2f()
        self.cc1_f2l = CerebralCortexLayer1_f2l()
        print('缓慢学习加载完成')

    def forward(self, x_ca3, x_ec2, fbox):
        # ec3_out = self.ec3(x_ec2)
        ec3_out = x_ec2
        ca1_out, ca1_label_out = self.ca1(x_ca3, ec3_out, fbox)
        sub_out, sub_label_out = self.sub(ca1_out, ca1_label_out, ec3_out)
        ec5_label_out, ec5_out = self.ec5(ec3_out, ca1_label_out, sub_out)
        cc2_out_f2l = self.cc2_f2l(sub_label_out, ec5_out)
        cc2_out_l2f = self.cc2_l2f(sub_out, ec5_label_out)
        cc1_fea_out = self.cc1_l2f(cc2_out_l2f)
        cc1_label_out = self.cc1_f2l(cc2_out_f2l)
        assert -1000 < cc1_label_out[0][0]
        return cc1_fea_out, cc1_label_out, ca1_out, sub_out, ec5_out


class Slowly_learning_part_2(nn.Module):
    def __init__(self):
        super(Slowly_learning_part_2, self).__init__()
        self.ca1 = CA1_Attention_4(emb_size=18 * 18)  # es
        self.sub_ec5_cc = SUB_EC5_CC()
        print('缓慢学习加载完成')

    def forward(self, x_ca3, x_ec2, fbox):
        # ec3_out = self.ec3(x_ec2)
        ec3_out = x_ec2
        ca1_out, ca1_label_out = self.ca1(x_ca3, ec3_out, fbox)
        output = self.sub_ec5_cc(ca1_out, ec3_out, ca1_label_out)

        return ca1_out, output


class Slowly_learning_part_3(nn.Module):
    def __init__(self):
        super(Slowly_learning_part_3, self).__init__()
        self.ca1 = CA1_Attention_6(emb_size=18 * 18)  # es
        self.sub_ec5_cc = SUB_EC5_CC()
        print('缓慢学习加载完成')

    def forward(self, x_ca3, x_ec2, fbox):
        # ec3_out = self.ec3(x_ec2)
        ec3_out = x_ec2
        ca1_out, ca1_label_out = self.ca1(x_ca3, ec3_out, fbox)
        output = self.sub_ec5_cc(ca1_out, ec3_out, ca1_label_out)

        return ca1_out, output


class Slowly_learning_part_4(nn.Module):
    def __init__(self):
        super(Slowly_learning_part_4, self).__init__()
        self.ca1 = CA1_Attention_6(emb_size=18 * 18)  # es
        self.sub_ec5_cc = SUB_EC5_CC()
        print('缓慢学习加载完成')

    def forward(self, x_ca3, x_ec2, fbox):
        # ec3_out = self.ec3(x_ec2)
        ec3_out = x_ec2
        ca1_out, ca1_label_out = self.ca1(x_ca3, ec3_out, fbox)
        output = self.sub_ec5_cc(ca1_out, ec3_out, ca1_label_out)

        return ca1_out, output


class Slowly_learning_ca1(nn.Module):
    def __init__(self):
        super(Slowly_learning_ca1, self).__init__()
        # self.ca1 = CA1_UNet()
        self.ca1 = CA1_CNN()
        print('CA1加载完成')

    def forward(self, x_ca3):
        x_ca3 = x_ca3[:, :, :-10].reshape((1, 9, 18, 18))
        ca1_out = self.ca1(x_ca3)
        return ca1_out


class Slowly_learning_sub_ec5_cc(nn.Module):
    def __init__(self):
        super(Slowly_learning_sub_ec5_cc, self).__init__()
        self.sub = SUB_mmatt()
        self.ec5_cc = EC5_CC()  # _2
        # self.mlp = nn.Sequential(
        #     nn.Flatten(),
        #     nn.Linear(9 * 18 * 18, 4096),
        #     nn.ReLU(),
        #     nn.Linear(4096, 4096),
        #     nn.ReLU(),
        #     nn.Linear(4096, 10)
        # )

    def forward(self, x_ec3, x_ca1, fbox):
        # 阻断ca1时启用======
        # block = torch.zeros_like(x_ca1).cuda()
        # x_ca1 = block
        # ======
        sub_out, sc = self.sub(x_ca1, x_ec3, fbox)
        # 阻断ca1时启用======
        # block_sub = torch.zeros_like(x_ca1).cuda()
        # sub_out = block_sub
        # ======
        # 阻断ec3时启用======
        # block = torch.zeros_like(x_ec3).cuda()
        # x_ec3 = block
        # ======
        # out1, out2 = self.ec5_cc(x_ec3, x_ca1, sub_out)  # EC5_CC_2有两个输出，EC5_CC有一个输出
        out = self.ec5_cc(x_ec3, x_ca1, sub_out)  # EC5_CC_2有两个输出，EC5_CC有一个输出
        # 临时实验------
        # out = self.mlp(x_ec3)
        # sub_out = None
        return out, sub_out, sc  # out1, out2


if __name__ == '__main__':
    image = cv2.imread(r'C:\Users\TPG\Desktop\hipnet\data\1.jpg')
    down_width = 256
    down_height = 256
    down_points = (down_width, down_height)
    image = cv2.resize(image, down_points, interpolation=cv2.INTER_LINEAR)
    # cv2.imshow('Resized image', image)
    # cv2.waitKey()
    x = torch.tensor(image)
    x = torch.transpose(x, 0, 2).unsqueeze(0).float()
    y = torch.tensor([0, 1, 0, 0, 0]).unsqueeze(0)

    hipnet = Brain1()
    output = hipnet(x, y, 1)
