'''by lyuwenyu
'''
import torch
import torch.nn as nn
import torch.nn.functional as F

from collections import OrderedDict

from .common import get_activation, ConvNormLayer, FrozenBatchNorm2d

from src.core import register

__all__ = ['PResNet']

ResNet_cfg = {
    18: [2, 2, 2, 2],
    34: [3, 4, 6, 3],
    50: [3, 4, 6, 3],
    101: [3, 4, 23, 3],
    # 152: [3, 8, 36, 3],
}

donwload_url = {
    18: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet18_vd_pretrained_from_paddle.pth',
    34: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet34_vd_pretrained_from_paddle.pth',
    50: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet50_vd_ssld_v2_pretrained_from_paddle.pth',
    101: 'https://github.com/lyuwenyu/storage/releases/download/v0.1/ResNet101_vd_ssld_pretrained_from_paddle.pth',
}


def count_nonzero_elements(tensor):
    """
    计算tensor中非零元素的个数
    Args:
        tensor: 形状为(b,c,w,h)的tensor
    Returns:
        int: 非零元素的个数
    """
    # 使用torch.count_nonzero()计算非零元素个数
    return torch.count_nonzero(tensor).item()


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        super().__init__()

        self.shortcut = shortcut

        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out, 1, stride)

        self.branch2a = ConvNormLayer(ch_in, ch_out, 3, stride, act=act)
        self.branch2b = ConvNormLayer(ch_out, ch_out, 3, 1, act=None)
        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)

        return out


class BottleNeck(nn.Module):
    expansion = 4

    def __init__(self, ch_in, ch_out, stride, shortcut, act='relu', variant='b'):
        super().__init__()

        if variant == 'a':
            stride1, stride2 = stride, 1
        else:
            stride1, stride2 = 1, stride

        width = ch_out

        self.branch2a = ConvNormLayer(ch_in, width, 1, stride1, act=act)
        self.branch2b = ConvNormLayer(width, width, 3, stride2, act=act)
        self.branch2c = ConvNormLayer(width, ch_out * self.expansion, 1, 1)

        self.shortcut = shortcut
        if not shortcut:
            if variant == 'd' and stride == 2:
                self.short = nn.Sequential(OrderedDict([
                    ('pool', nn.AvgPool2d(2, 2, 0, ceil_mode=True)),
                    ('conv', ConvNormLayer(ch_in, ch_out * self.expansion, 1, 1))
                ]))
            else:
                self.short = ConvNormLayer(ch_in, ch_out * self.expansion, 1, stride)

        self.act = nn.Identity() if act is None else get_activation(act)

    def forward(self, x):
        out = self.branch2a(x)
        out = self.branch2b(out)
        out = self.branch2c(out)

        if self.shortcut:
            short = x
        else:
            short = self.short(x)

        out = out + short
        out = self.act(out)

        return out


class Blocks(nn.Module):
    def __init__(self, block, ch_in, ch_out, count, stage_num, act='relu', variant='b'):
        super().__init__()

        self.blocks = nn.ModuleList()
        for i in range(count):
            self.blocks.append(
                block(
                    ch_in,
                    ch_out,
                    stride=2 if i == 0 and stage_num != 2 else 1,
                    shortcut=False if i == 0 else True,
                    variant=variant,
                    act=act)
            )

            if i == 0:
                ch_in = ch_out * block.expansion

    def forward(self, x):
        out = x
        for block in self.blocks:
            out = block(out)
        return out


class SparseLayer(nn.Module):
    def __init__(self, kp=0.0000005, ki=0.00000005, kd=0.000000005, ther=0.14, pooling_size=5, num=0):
        super(SparseLayer, self).__init__()
        self.Kp = kp
        self.Ki = ki
        self.Kd = kd
        self.density_pooling = nn.AvgPool2d(pooling_size, 1, pooling_size // 2)
        self.relu = nn.ReLU()
        self.sparse_threshold = ther
        self.num = num

    def binary_threshold(self, x, ther) -> torch.Tensor:
        # 生成布尔张量（True/False），再转为浮点型（1.0/0.0）
        return (x > ther).float()

    def density_cal(self, x):
        x = self.binary_threshold(x, 0)  # 计算非零元素图
        x_pooling = self.density_pooling(x)
        dmap = torch.sum(x_pooling, dim=1, keepdim=True)
        return dmap

    def degree_inhibition(self, x, ther=11, p=1.5):
        x = x - ther
        x = self.relu(x)
        imap = x ** p
        return imap

    def non_zero_min_max(self, input_tensor):
        # 获取非零元素的掩码
        non_zero_mask = input_tensor != 0
        # 检查是否存在非零元素
        if non_zero_mask.any():
            non_zero_elements = input_tensor[non_zero_mask]
            max_val = non_zero_elements.max()
            min_val = non_zero_elements.min()
            return max_val, min_val

    def forward(self, x):
        x_bin = self.binary_threshold(x, 0)  # 计算非零元素图
        # c = x.shape[1]
        imap_0 = torch.zeros_like(x[:, :1, :, :], device=x.device)  # 原始抑制细胞状态
        e_list = [0]
        dmap = self.density_cal(x)  # 得到稠密度图
        imap = self.degree_inhibition(dmap, ther=(self.non_zero_min_max(dmap)[0] + self.non_zero_min_max(dmap)[
            1]) / 2 - 0.5)  # 得到抑制程度图
        e = torch.mean(imap - imap_0)
        e_list.append(e)
        a = self.Kp * e + self.Ki * sum(e_list) + self.Kd * (e_list[-1] - e_list[-2])
        channel_inhb = x_bin * imap * a
        E = x - channel_inhb  # 被抑制的x4
        # print(x.max(), x.min(), channel_inhb.max(), channel_inhb.min())
        # print(self.sparse_threshold, E.max(), E.min())
        # print("Emax::::", self.non_zero_min_max(E)[0], self.non_zero_min_max(E)[1])
        # if not self.num == 6:
        #     print("稀疏率：",
        #           count_nonzero_elements(self.relu(E - self.sparse_threshold)) / (
        #                   E.shape[0] * E.shape[1] * E.shape[2] * E.shape[3]), "--",
        #           count_nonzero_elements(self.relu(E)))
        return E


class SparseLayer_(nn.Module):  # 用于调参
    def __init__(self, kp=0.0000005, ki=0.00000005, kd=0.000000005, ther=0.14, pooling_size=5, num=0):
        super(SparseLayer_, self).__init__()
        self.Kp = kp
        self.Ki = ki
        self.Kd = kd
        self.density_pooling = nn.AvgPool2d(pooling_size, 1, pooling_size // 2)
        self.relu = nn.ReLU()
        self.sparse_threshold = ther
        self.num = num

    def binary_threshold(self, x, ther) -> torch.Tensor:
        # 生成布尔张量（True/False），再转为浮点型（1.0/0.0）
        return (x > ther).float()

    def density_cal(self, x):
        x = self.binary_threshold(x, 0)  # 计算非零元素图
        x_pooling = self.density_pooling(x)
        dmap = torch.sum(x_pooling, dim=1, keepdim=True)
        return dmap

    def degree_inhibition(self, x, ther=11, p=1.5):
        x = x - ther
        x = self.relu(x)
        imap = x ** p
        return imap

    def non_zero_min_max(self, input_tensor):
        # 获取非零元素的掩码
        non_zero_mask = input_tensor != 0
        # 检查是否存在非零元素
        if non_zero_mask.any():
            non_zero_elements = input_tensor[non_zero_mask]
            max_val = non_zero_elements.max()
            min_val = non_zero_elements.min()
            return max_val, min_val

    def forward(self, x):
        if not self.num == 2:
            return x
        print(self.Kp)
        x_bin = self.binary_threshold(x, 0)  # 计算非零元素图
        c = x.shape[1]
        imap_0 = torch.zeros_like(x[:, :1, :, :], device=x.device)  # 原始抑制细胞状态
        e_list = [0]
        E = x.clone()
        # E_save = []
        for i in range(10000):
            dmap = self.density_cal(E)  # 得到稠密度图
            # print(dmap.max(), dmap.min())
            imap = self.degree_inhibition(dmap, ther=(self.non_zero_min_max(dmap)[0] + self.non_zero_min_max(dmap)[
                1]) / 2 - 0.5)  # 得到抑制程度图
            e = torch.mean(imap - imap_0)
            e_list.append(e)
            print("e:", e)
            a = self.Kp * e + self.Ki * sum(e_list) + self.Kd * (e_list[-1] - e_list[-2])
            channel_inhb = x_bin * imap * a
            # print("chin:::", channel_inhb.max())
            E = x - channel_inhb  # 被抑制的x4
            imap_0 = imap.clone()
            # E_save.append(E)
            # if i > 2:
            #     print(E_save[-1].all() == E_save[-3].all(), E_save[-1].all() == E_save[-2].all())
            # print(E)
        # print("V4稀疏率：",
        #       count_nonzero_elements(self.relu(E - self.sparse_threshold)) / count_nonzero_elements(x), "--",
        #       count_nonzero_elements(self.relu(E)))
        # return None


@register
class PResNet(nn.Module):
    def __init__(
            self,
            depth,
            variant='d',
            num_stages=4,
            return_idx=[0, 1, 2, 3],
            act='relu',
            freeze_at=-1,
            freeze_norm=True,
            pretrained=False):
        super().__init__()

        block_nums = ResNet_cfg[depth]
        ch_in = 64
        if variant in ['c', 'd']:
            conv_def = [
                [3, ch_in // 2, 3, 2, "conv1_1"],
                [ch_in // 2, ch_in // 2, 3, 1, "conv1_2"],
                [ch_in // 2, ch_in, 3, 1, "conv1_3"],
            ]
        else:
            conv_def = [[3, ch_in, 7, 2, "conv1_1"]]

        self.conv1 = nn.Sequential(OrderedDict([
            (_name, ConvNormLayer(c_in, c_out, k, s, act=act)) for c_in, c_out, k, s, _name in conv_def
        ]))

        ch_out_list = [64, 128, 256, 512]
        block = BottleNeck if depth >= 50 else BasicBlock

        _out_channels = [block.expansion * v for v in ch_out_list]
        _out_strides = [4, 8, 16, 32]

        self.res_layers = nn.ModuleList()
        for i in range(num_stages):
            stage_num = i + 2
            self.res_layers.append(
                Blocks(block, ch_in, ch_out_list[i], block_nums[i], stage_num, act=act, variant=variant)
            )
            ch_in = _out_channels[i]

        self.return_idx = return_idx
        self.out_channels = [_out_channels[_i] for _i in return_idx]
        self.out_strides = [_out_strides[_i] for _i in return_idx]

        if freeze_at >= 0:
            self._freeze_parameters(self.conv1)
            for i in range(min(freeze_at, num_stages)):
                self._freeze_parameters(self.res_layers[i])

        if freeze_norm:
            self._freeze_norm(self)

        if pretrained:
            state = torch.hub.load_state_dict_from_url(donwload_url[depth])
            self.load_state_dict(state)
            print(f'Load PResNet{depth} state_dict')

    def _freeze_parameters(self, m: nn.Module):
        for p in m.parameters():
            p.requires_grad = False

    def _freeze_norm(self, m: nn.Module):
        if isinstance(m, nn.BatchNorm2d):
            m = FrozenBatchNorm2d(m.num_features)
        else:
            for name, child in m.named_children():
                _child = self._freeze_norm(child)
                if _child is not child:
                    setattr(m, name, _child)
        return m

    def forward(self, x):
        conv1 = self.conv1(x)
        x = F.max_pool2d(conv1, kernel_size=3, stride=2, padding=1)
        outs = []
        for idx, stage in enumerate(self.res_layers):
            x = stage(x)
            if idx in self.return_idx:
                outs.append(x)
        return outs
