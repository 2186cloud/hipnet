"""
大脑皮质的组成部件在次部分
"""
import torch
import torch.nn as nn

# 参数设置
CC1_inf = 1568  # 第一层输入维度 794
layer1_num = 1568  # 第一层神经元数量，实验1:5000，显存2500
CC2_inf = 2048
layer2_num = 1024  # 第二层神经元数量
class_num = 10

CC2_inf_l2f = 2936  # 1748(16);6932(64)
layer2_num_l2f = 4096  # out channel
CC2_inf_f2l = 5842  # 3466(16);13834(64)
layer2_num_f2l = 4096  # out channel
CC1_num_f2l = class_num
CC1_num_l2f = 4096


class CerebralCortexLayer1(nn.Module):
    """
    接受来自视神经的大脑皮质，由于第二层和视神经部分的in_features不一致，所以接受来自第二层皮质的第一层皮质进行了重新定义。
    两者结构上的区别是in_features不一样以及此部分需要展平层。
    """

    def __init__(self):
        super(CerebralCortexLayer1, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features=CC1_inf, out_features=layer1_num),
            nn.ReLU()
        )
        print('皮质1加载完成')

    def forward(self, x):
        # x = torch.flatten(x)
        output = self.mlp(x)
        return output


class CerebralCortexLayer1_(nn.Module):
    """
    接受来自第二层皮质的大脑皮质。一般不需要ReLU。
    """

    def __init__(self):
        super(CerebralCortexLayer1_, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features=layer2_num, out_features=layer1_num + class_num),
            # nn.ReLU(),
            # nn.Linear(in_features=layer1_num, out_features=794)
        )
        print('副皮质1加载完成')

    def forward(self, x):
        output = self.mlp(x)
        return output


class CerebralCortexLayer1_l2f(nn.Module):
    """
    接受来自第二层皮质的大脑皮质。一般不需要ReLU。
    """

    def __init__(self):
        super(CerebralCortexLayer1_l2f, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features=layer2_num_l2f, out_features=CC1_num_l2f),
        )
        print(f'label->feature输出皮质加载完成,输入维度{layer2_num_l2f},输出维度{CC1_num_l2f}')

    def forward(self, x):
        output = self.mlp(x)
        return output


class CerebralCortexLayer1_f2l(nn.Module):
    """
    接受来自第二层皮质的大脑皮质。一般不需要ReLU。
    """

    def __init__(self):
        super(CerebralCortexLayer1_f2l, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features=layer2_num_f2l, out_features=CC1_num_f2l),
        )
        print(f'feature->label输出皮质加载完成,输入维度{layer2_num_f2l},输出维度{CC1_num_f2l}')

    def forward(self, x):
        output = self.mlp(x)
        return output


class CerebralCortexLayer2(nn.Module):
    """
    第二层皮质
    """

    def __init__(self):
        super(CerebralCortexLayer2, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features=CC2_inf, out_features=layer2_num),
            nn.ReLU()
        )
        print('皮质2加载完成')

    def forward(self, x_sub, x_ec5):
        x = torch.cat([x_sub, x_ec5], 1)  # todo:这里拼接来自EC5，下托的信息
        output = self.mlp(x)
        return output


class CerebralCortexLayer2_label2feature(nn.Module):
    """
    第二层皮质
    """

    def __init__(self):
        super(CerebralCortexLayer2_label2feature, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features=CC2_inf_l2f, out_features=layer2_num_l2f),
            nn.ReLU()
        )
        print(f'label->feature关联皮质加载完成,输入维度{CC2_inf_l2f},输出维度{layer2_num_l2f}')

    def forward(self, x_sub, x_ec5_label):
        x = torch.cat([x_sub, x_ec5_label], 1)  # todo:这里拼接来自EC5，下托的信息
        output = self.mlp(x)
        return output


class CerebralCortexLayer2_feature2label(nn.Module):
    """
    第二层皮质
    """

    def __init__(self):
        super(CerebralCortexLayer2_feature2label, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(in_features=CC2_inf_f2l, out_features=layer2_num_f2l),
            nn.ReLU()
        )
        print(f'feature->label关联皮质加载完成,输入维度{CC2_inf_f2l},输出维度{layer2_num_f2l}')

    def forward(self, x_sub_label, x_ec5):
        x_sub_label = x_sub_label.squeeze(0)
        # x_sub_label = x_sub_label
        x = torch.cat([x_sub_label, x_ec5], 1)  # todo:这里拼接来自EC5，下托的信息
        output = self.mlp(x)
        assert -100 < output[0][0]
        return output


if __name__ == '__main__':
    mlp = CerebralCortexLayer1()
    print('1')
