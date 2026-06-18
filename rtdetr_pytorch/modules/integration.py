from Vision import OpticNerve,OpticNerve_,OpticNerve_l
from Cerebral_cortex import CerebralCortexLayer1, CerebralCortexLayer2, CerebralCortexLayer1_
from Hippocampus import EntorhinalCortex2, EntorhinalCortex3, EntorhinalCortex5, DentateGyrus, CA3, CA1, Subiculum
import torch.nn as nn
import torch
import cv2


"""
HIPNet的batch size一般就是1
注意和主文件下的同名文件区分#########################################################################################3
"""


class Brain1(nn.Module):
    def __init__(self, is_train=True, dg_pth=None):
        super(Brain1, self).__init__()
        # self.on = OpticNerve()
        # self.on = OpticNerve_()
        self.on = OpticNerve_l()
        self.cc1 = CerebralCortexLayer1()
        self.cc2 = CerebralCortexLayer2()
        self.ec2 = EntorhinalCortex2()
        self.ec3 = EntorhinalCortex3()
        self.ec5 = EntorhinalCortex5()
        self.dg = DentateGyrus()
        self.ca3 = CA3()
        self.ca1 = CA1()
        self.sub = Subiculum()
        self.cc1_ = CerebralCortexLayer1_()
        self.flatten = nn.Flatten()
        if not is_train:
            self.dg.load(dg_pth)

    def forward(self, x_pic, x_other, i=0, is_train=True):  # x_other用label表示,i睡眠周期
        on_output = self.on(x_pic)
        on_output = self.flatten(on_output)  # 图像信息
        cc1_input = torch.cat([on_output, x_other], dim=1)  # todo:这里可能维度不一致
        cc1_output = self.cc1(cc1_input)
        ec2_output = self.ec2(cc1_output)
        if is_train:
            dg_output = self.dg.train(ec2_output, i)  # todo:dg的权重需要单独保存
        else:
            dg_output = self.dg.test(ec2_output)

        ca3_output = self.ca3(dg_output, ec2_output, dg_output)
        ec3_output = self.ec3(ec2_output)
        ca1_output = self.ca1(ca3_output, ec3_output)
        sub_output = self.sub(ca1_output, ec3_output)
        ec5_output = self.ec5(ec3_output, ca1_output, sub_output)
        cc2_output = self.cc2(sub_output, ec5_output)
        output = self.cc1_(cc2_output)
        return output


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
