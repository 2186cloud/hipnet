"""
Copyright (c) Facebook, Inc. and its affiliates. All Rights Reserved
https://github.com/facebookresearch/detr/blob/main/engine.py

by lyuwenyu
"""

import math
import os
import sys
import pathlib
from typing import Iterable
import time
import json
import torch
import torch.amp

from src.data import CocoEvaluator
from src.misc import (MetricLogger, SmoothedValue, reduce_dict)

from integration import Vision_part, Fast_learning_part1, Fast_learning_part2, Slowly_learning_part, \
    Vision_part_resnet_freeze, Vision_part_resnet_1, Vision_part_resnet_2, Vision_part_unet, Vision_part_att_2, \
    Vission_part_major9, Fast_learning_part1_fuzzy, Slowly_learning_part_2, Slowly_learning_part_3, Slowly_learning_ca1, \
    Slowly_learning_sub_ec5_cc
from tqdm import tqdm
from modules.utils import onehot, process_tqdm, frame_handle
import numpy as np
from torchvision import transforms
import torch.nn.functional as F

import torch
import torch.nn as nn

from src.zoo.rtdetr.box_ops import box_cxcywh_to_xyxy, box_iou


class LogitSelfAttentionRefiner(nn.Module):
    def __init__(self, num_classes, num_heads=8, num_layers=2, dropout=0.0):
        super().__init__()

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=num_classes,
            nhead=num_heads,
            dim_feedforward=num_classes * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.proj = nn.Linear(num_classes, num_classes)
        self.scale = nn.Parameter(torch.tensor(0.01))

        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, logits):
        delta = self.proj(self.encoder(logits))
        out = logits + self.scale * delta
        return out.clamp(min=-20.0, max=20.0)
        # return logits +


# 1. 保存为txt文件（使用JSON格式）
def save_loss_list(lst, filepath="loss_data.txt"):
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(lst, f, indent=2)  # indent使文件可读
    # print(f"损失列表已保存至 {filepath}")


def min_max_normalize_per_batch(x: torch.Tensor) -> torch.Tensor:
    """
    对输入 tensor 按每个 batch 独立进行最大最小归一化。
    输入形状: (batch, channels, features) -> 这里 channels=1, features=336
    输出形状与输入相同，每个 batch 内部特征被归一化到 [0, 1]。
    """
    # 沿着特征维度（dim=-1）计算最小值和最大值，保持维度以便广播
    min_vals = x.amin(dim=-1, keepdim=True)  # shape: (5, 1, 1)
    max_vals = x.amax(dim=-1, keepdim=True)  # shape: (5, 1, 1)
    # 计算极差，避免除零（当某 batch 内所有值相等时）
    range_vals = max_vals - min_vals
    range_vals[range_vals == 0] = 1.0
    # 归一化
    normalized = (x - min_vals) / range_vals
    return normalized


def major_handle(major):  # 将major中零特征的特征处理掉
    for i in range(len(major[0])):
        if major[0][i].max() == major[0][i].min():
            # print('出现0特征')
            major[0][i][0][0] = 1  # 在第一像素位置置一
    return major


def major2clue_ca3(major):  # 直接把major池化后作为clue
    clue = torch.tensor([])  # .cuda()
    pooling = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    for m in major[0]:
        tmp = pooling(m.unsqueeze(0)).reshape((-1))
        clue = torch.cat([clue, tmp], dim=0)
    return clue


def save_model(net, net_name):
    savename = f'{net_name}_main11.pth'
    savepath = os.path.join("./rtdetr_pytorch/hipnet_save", savename)
    torch.save(net.state_dict(), savepath)
    print("model has been saved")


def cal_kl_loss(ca3_out, memory, channel_size):
    kl = 0
    for i in range(1):
        # print("ca3_out:", ca3_out.shape, memory.shape)
        # ca3_smi = F.log_softmax(ca3_out[0][:, i * channel_size:(i + 1) * channel_size], dim=-1)
        # mm_smi = F.softmax(memory[i * channel_size:(i + 1) * channel_size].unsqueeze(0), dim=-1)
        ca3_smi = F.log_softmax(ca3_out, dim=-1)
        mm_smi = F.softmax(memory, dim=-1)
        # print("ca3_smi:", ca3_smi.shape, mm_smi.shape)
        # 若想用Y指导X，则第一个参数X，第二个参数Y
        kl_divergence_i = F.kl_div(ca3_smi, mm_smi, reduction='sum')  # 还可以是sum,batchmean
        kl = kl + kl_divergence_i
    return kl


def label2clue(y, peak_list, dg_w):
    # peak_list的类别顺序2,9,6,0,3,4,5,8,7,1
    # print(y.device,peak_list.device)
    clue = torch.tensor([]).to(peak_list.device)  # .cuda()  # 保存9个major对应的DG特征
    # pooling = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    peak_list_index = None
    peak_list_type = [0, 74, 62, 54, 36, 61, 41, 53, 39, 27, 4, 37, 26, 14, 34, 2, 56, 25, 48, 45, 60, 11, 22, 19, 75,
                      5, 65, 63, 64, 23, 28, 17, 7, 9, 6, 24, 20, 67, 3, 15, 38, 32, 29, 57, 77, 59, 71, 10, 8, 12, 43,
                      50, 31, 58, 40, 16, 68, 44, 42, 18, 73, 79, 13, 52, 55, 1, 66, 21, 51, 33, 46, 30, 69, 72, 47, 76,
                      35, 49, 70, 78]
    type = y  # 反求label
    # print("内部检测---type:", type)
    for i in range(len(peak_list_type)):
        if peak_list_type[i] == type:
            peak_list_index = i
            break
    # print("内部检测---peak_list_index:", peak_list_index)
    clue_peak = peak_list[peak_list_index]  # 256特征对应的峰
    # print("内部检测---clue_peak:", clue_peak)
    for peak in clue_peak:
        # print("内部检测---dg_w:", dg_w.shape)
        tmp_peak_feature = dg_w[int(peak)]
        current_max_peak_feature = tmp_peak_feature.reshape((1, 256))
        # current_max_peak_feature = pooling(current_max_peak_feature.unsqueeze(0)).reshape((-1))
        clue = torch.cat([clue, current_max_peak_feature], dim=0)
    # print("内部检测---clue:", clue.shape)
    return clue


def label2clue_batchX(y, peak_list, dg_w):
    """
    y:         torch.Tensor [n]               - n个batch的标签
    peak_list: torch.Tensor [num_types, k]    - 每个类型对应的k个峰值索引
    dg_w:      torch.Tensor [total, 256]      - DG特征矩阵
    返回:       torch.Tensor [n, k, 256]
    """
    peak_list_type = torch.tensor(
        [0, 74, 36, 54, 62, 39, 41, 53, 61, 27, 4, 37, 2, 14, 26, 34, 25, 56, 11, 45, 48, 60, 5, 19, 22, 75, 23, 63, 64,
         65, 7, 9, 17, 28, 6, 20, 24, 3, 67, 15, 29, 32, 38, 57, 59, 71, 77, 10, 8, 12, 43, 50, 31, 58, 40, 16, 42, 44,
         68, 18, 73, 79, 13, 52, 1, 55, 66, 21, 51, 33, 46, 30, 69, 72, 47, 76, 35, 49, 70, 78],
        device=peak_list.device
    )
    # 构建逆映射：label值 -> peak_list_type中的行索引
    inv_map = torch.zeros(peak_list_type.max().item() + 1,
                          dtype=torch.long, device=peak_list.device)
    inv_map[peak_list_type] = torch.arange(len(peak_list_type), device=peak_list.device)
    # [n] -> [n]：每个label对应peak_list的行号
    row_indices = inv_map[y]
    # [n] -> [n, k]：取出每个batch对应的峰值索引列表
    clue_peaks = peak_list[row_indices].long()
    # [n, k] -> [n, k, 256]：一次性索引dg_w取出所有特征
    clue = dg_w[clue_peaks]
    return clue


def label2clue_batch_(y, peak_list, dg_w):
    """
    y:         torch.Tensor [n]，类别 id，范围 0-79
    peak_list: torch.Tensor [80, k]，第 i 行就是类别 i 的峰值索引
    dg_w:      torch.Tensor [total, 256]
    返回:       torch.Tensor [n, k, 256]
    """
    y = y.long().to(peak_list.device)
    # if y.min() < 0 or y.max() >= peak_list.shape[0]:
    #     raise ValueError(f"类别索引超出 peak_list 范围: y=[{y.min().item()}, {y.max().item()}], peak_list={peak_list.shape}")
    clue_peaks = peak_list[y].long()
    clue = dg_w[clue_peaks]
    return clue


def cosine_similarity_2(tensor_1, tensor_2):  # 带池化的余弦相似度
    # pooling = torch.nn.AvgPool2d(kernel_size=5, stride=1)
    # tensor_1 = pooling(tensor_1.unsqueeze(0)).reshape((-1))
    # tensor_2 = pooling(tensor_2.unsqueeze(0)).reshape((-1))
    # print("tensor_1:", tensor_1.shape, "tensor_2:", tensor_2.shape)
    normalized_tensor_1 = F.normalize(tensor_1, p=2, dim=-1)
    normalized_tensor_2 = F.normalize(tensor_2, p=2, dim=-1)
    cosine_sim = torch.sum(normalized_tensor_1 * normalized_tensor_2, dim=-1)
    # print("cosine_sim:", cosine_sim.shape)
    return cosine_sim


def ca1_handle_pos(ca3_out, major):  # 用于训练CA1的标签的输出
    pos_label = []
    ca3_out = ca3_out[:, :, :-80].reshape(-1, 256)
    # print("ca3_out:", ca3_out.shape, major.shape)
    f_ca3 = ca3_out
    f_ec3 = major
    cs = cosine_similarity_2(f_ca3, f_ec3)
    # print("cs:", cs.shape, cs)
    pos_label = (cs > 0.5).float()
    # for i in range(len(cs)):
    #     # print(f'内部检测---cs_{i}:{cs}')
    #     if cs[i] > 0.5:  # 使用CA3特征
    #         pos_label.append(1.0)
    #     elif cs[i] <= 0.5:
    #         pos_label.append(0.0)
    # pos_label = torch.tensor(pos_label).to(ca3_out.device)  # .cuda()  # 通过01表示相应特征是否支持泛化
    return pos_label


def process_tensors_vectorized(dg, peak_list, dg_w):
    """
    向量化版本，效率更高
    """
    # 将peak_list取整并转换为整数索引
    # print("peak list:", peak_list)
    peak_indices = torch.round(peak_list).long().squeeze(-1)  # [80]
    # 使用peak_indices从dg中提取对应位置的值
    # dg: [8, 300, 1600] -> peak_values: [8, 300, 80]
    # print("dg:", dg.shape)
    peak_values = dg[:, :, peak_indices]
    # print("peak_indices:", peak_indices)
    # 在peak维度上找到最大值的索引
    # max_indices: [8, 300] 每个元素是0-79之间的整数
    # print("peak_values:",peak_values[0])
    # print("peak_values:", peak_values[1])
    max_indices = torch.argmax(peak_values, dim=-1)
    # 将max_indices映射回实际的1600维位置
    # actual_positions: [8, 300] 每个元素是0-1599之间的整数
    # print("peak_list:", peak_list)
    # print("max_indices:", max_indices)
    actual_positions = peak_indices[max_indices]
    # print("actual_positions:", actual_positions.shape)
    # 使用实际位置从dg_w中提取对应的256维向量
    # dg_w: [1600, 256] -> output: [8, 300, 256]
    output = dg_w[actual_positions]
    # print("dg_w:", dg_w.shape)
    # print("output:", output.shape)
    return output


def major2clue(dg, peak_list, dg_w):
    clue = torch.tensor([])  # .cuda()  # 保存9个major对应的DG特征
    # pooling = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    # print("内部检测---dg:", dg.shape, "peak list:", peak_list.shape, "dg_w:", dg_w.shape)
    clue = process_tensors_vectorized(dg, peak_list, dg_w)  # .squeeze(0)
    # # for x in dg[0][0]:  # 求每个major特征在90个峰上的值
    # # print("x:",x.shape)
    # current_max_peak_value = 0
    # current_max_peak_feature = None
    # k_max = None  # 使x最大的k
    # for peaks in peak_list:  # 80类,peaks为每类的1个峰
    #     for k in peaks:  # 1个峰
    #         peak_value = float(dg[:, :, int(k)])
    #         if peak_value > current_max_peak_value:  # 保存90个峰值中使当前DGout最大的峰值和对应特征
    #             current_max_peak_value = peak_value
    #             k_max = k
    #             current_max_peak_feature = dg_w[int(k_max)]
    # current_max_peak_feature = current_max_peak_feature.reshape((1, 256))
    # # current_max_peak_feature = pooling(current_max_peak_feature.unsqueeze(0)).reshape((-1))
    # clue = torch.cat([clue, current_max_peak_feature], dim=0)
    return clue


def ca1_handle_output(ca3_out, ca1_out_pos):  # 将标签转换成CA1特征图
    # ca1_out = torch.tensor([])  # .cuda()
    ca3_out = ca3_out[:, :, :-80]  # .reshape(1, 1, 256)
    # print("---ca1_out_pos:", ca1_out_pos.shape, "ca3_out:", ca3_out.shape)
    # 创建条件掩码
    mask = ca1_out_pos >= 0.7  # 形状: [8, 300, 1]，True/False值
    # 将掩码扩展到256维
    # print("mask:",mask.shape)
    mask_expanded = mask.expand(-1, -1, 256)  # 形状: [8, 300, 256]
    # 应用掩码：条件为True的位置保持原值，False的位置置零
    ca1_out = ca3_out * mask_expanded
    return ca1_out


def ca32clueX(ca3_out, peak_list, dg_w):
    # peak_list的类别顺序2,9,6,0,3,4,5,8,7,1
    # pooling = torch.nn.AvgPool2d(kernel_size=2, stride=2)
    peak_list_index = None
    peak_list_type = [0, 74, 36, 54, 62, 39, 41, 53, 61, 27, 4, 37, 2, 14, 26, 34, 25, 56, 11, 45, 48, 60, 5, 19, 22,
                      75, 23, 63, 64, 65, 7, 9, 17, 28, 6, 20, 24, 3, 67, 15, 29, 32, 38, 57, 59, 71, 77, 10, 8, 12, 43,
                      50, 31, 58, 40, 16, 42, 44, 68, 18, 73, 79, 13, 52, 1, 55, 66, 21, 51, 33, 46, 30, 69, 72, 47, 76,
                      35, 49, 70,
                      78]  # [0, 74, 36, 54, 62, 39, 41, 53, 61, 27, 4, 37, 2, 14, 26, 34, 25, 56, 11, 45, 48, 60, 5, 19, 22, 75, 23, 63, 64, 65, 7, 9, 17, 28, 6, 20, 24, 3, 67, 15, 29, 32, 38, 57, 59, 71, 77, 10, 8, 12, 43, 50, 31, 58, 40, 16, 42, 44, 68, 18, 73, 79, 13, 52, 1, 55, 66, 21, 51, 33, 46, 30, 69, 72, 47, 76, 35, 49, 70, 78]
    ca3 = ca3_out.clone()
    # print("ca3:", ca3.shape)
    type = torch.argmax(ca3[:, :, -80:], dim=-1)  # 反求label
    # print("type:", type.shape)
    ca3[:, 0, -80 + type] = -99  # 将最大元素替换掉，以便寻找次大元素
    type = torch.argmax(ca3[:, :, -80:], dim=-1)  # 反求label
    # print("type:", type.shape)
    # print("内部检测---type:", type, "DGW:", dg_w.shape)
    # 预建 type -> peak_list 索引的映射字典（替换中间那层查找循环）
    # 建字典时，确保 key 是 Python 标量
    type_to_idx = {
        (t.item() if isinstance(t, torch.Tensor) else t): i
        for i, t in enumerate(peak_list_type)
    }
    # 查找时也统一转为标量
    clue_all = torch.cat(
        [dg_w[peak_list[type_to_idx[t.item() if isinstance(t, torch.Tensor) else t]].long()]
         for t in type],
        dim=0
    )
    # print("clue_all:", clue_all.shape)
    '''
    clue_all = torch.tensor([]).to(ca3_out.device)
    for k in range(len(type)):
        clue = torch.tensor([]).to(ca3_out.device)  # .cuda()  # 保存9个major对应的DG特征
        for i in range(len(peak_list_type)):
            if peak_list_type[i] == type[k]:
                peak_list_index = i
                break
        clue_peak = peak_list[peak_list_index]  # 9个特征对应的峰
        # print("内部检测---clue_peak:", clue_peak.shape)
        for peak in clue_peak:
            # print("内部检测---peak:", peak.shape)
            tmp_peak_feature = dg_w[int(peak)]
            current_max_peak_feature = tmp_peak_feature.reshape((1, 256))
            # current_max_peak_feature = pooling(current_max_peak_feature.unsqueeze(0)).reshape((-1))
            clue = torch.cat([clue, current_max_peak_feature], dim=0)
        print("clue:", clue.shape)
        clue_all = torch.cat([clue_all, clue])
        '''
    return clue_all


def ca32clue_(ca3_out, peak_list, dg_w):
    """
    根据 CA3 输出的类别预测，从 peak_list 中取对应类别的峰值特征。

    ca3_out:   [B, 1, D + 80]，最后 80 维是类别分数
    peak_list: [80, k]，第 i 行对应类别 i 的峰值索引
    dg_w:      [num_peaks, 256]
    返回:       [B, 256]，当 k=1 时
    """
    ca3 = ca3_out.clone()
    # 取最后 80 维分类输出
    cls_scores = ca3[:, 0, -80:]  # [B, 80]
    # 当前逻辑是取“次大类别”：先找到最大类，再屏蔽掉，再取第二大类
    first_type = torch.argmax(cls_scores, dim=-1)  # [B]
    cls_scores[torch.arange(cls_scores.shape[0], device=cls_scores.device), first_type] = -99
    second_type = torch.argmax(cls_scores, dim=-1)  # [B]
    # peak_list 的行号就是类别 id，所以直接索引
    if second_type.min() < 0 or second_type.max() >= peak_list.shape[0]:
        raise ValueError(
            f"类别索引超出 peak_list 范围: "
            f"type=[{second_type.min().item()}, {second_type.max().item()}], "
            f"peak_list={peak_list.shape}"
        )
    clue_peaks = peak_list[second_type].long()  # [B, k]
    clue = dg_w[clue_peaks]  # [B, k, 256]
    # 你的 peak_list 当前是 [80, 1]，所以这里压掉 k=1 这一维
    if clue.shape[1] == 1:
        clue = clue.squeeze(1)  # [B, 256]
    return clue


def train_one_epoch(model: torch.nn.Module, criterion: torch.nn.Module,
                    data_loader: Iterable, optimizer: torch.optim.Optimizer,
                    device: torch.device, epoch: int, max_norm: float = 0, **kwargs):
    fast_part1 = Fast_learning_part1_fuzzy(device=device)  # DG
    fast_part1.to(device)
    fast_part2 = Fast_learning_part2()  # CA3
    fast_part2.to(device)
    slowly_part_ca1 = Slowly_learning_ca1()
    slowly_part_ca1.to(device)
    slowly_part_2 = Slowly_learning_sub_ec5_cc()
    slowly_part_2.to(device)

    loss_function1 = torch.nn.MSELoss()
    loss_function2 = torch.nn.CrossEntropyLoss()
    optimizer2 = torch.optim.Adam(fast_part2.parameters(), lr=float(0.00003))
    optimizer3 = torch.optim.Adam(slowly_part_ca1.parameters(), lr=float(0.00001), betas=(0.9, 0.999))  # 0.0001
    optimizer4 = torch.optim.Adam(slowly_part_2.parameters(), lr=float(0.00003))  # 0.0001

    epochs2 = 90  # DG: 90
    epochs3 = 400  # CA3 1000
    epochs4 = 1  # CA1 80
    epochs5 = 1  # CC 30 1,2
    epochs6 = 1

    # vision_state = args.vstate
    dg_state = "./results/save/net_state/dg_main11.pth"  # None
    peak_state = "./results/save/net_state/peak_main11.pth"  # None
    ca3_state = "./rtdetr_pytorch/hipnet_save/ca3_main11.pth"
    ca1_state = "./rtdetr_pytorch/hipnet_save/ca1_main11.pth"
    cc_state = "./rtdetr_pytorch/hipnet_save/cc_main11.pth"
    # dg_state = None
    # peak_state = None
    # ca3_state = None
    # ca1_state = None
    # cc_state = None
    # net_state = [vision_state, dg_state, peak_state, None, None, None]  #
    # net_state = [None, None, None, None, None, None]  #

    rt_state = None

    model.eval()
    # model.train()
    criterion.train()

    metric_logger = MetricLogger(delimiter="  ")
    metric_logger.add_meter('lr', SmoothedValue(window_size=1, fmt='{value:.6f}'))
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Epoch: [{}]'.format(epoch)
    print_freq = kwargs.get('print_freq', 10)
    # print("print step :", print_freq)

    # ema = kwargs.get('ema', None)
    # scaler = kwargs.get('scaler', None)
    # DG
    print("DG start")
    a = 10
    if dg_state == None:
        for epoch_ in range(epochs2):
            if a == 1:
                break
            header = 'DG Epoch: [{}]'.format(epoch_)
            DG_class_list = [0] * 80
            class_list = []
            for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
                if sum(DG_class_list) == 80:
                    break
                samples = samples.to(device)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                outputs, d_out = model(samples, targets)

                bs, num_queries = outputs["pred_logits"].shape[:2]

                match_outputs = {
                    "pred_logits": outputs["pred_logits"].detach(),
                    "pred_boxes": outputs["pred_boxes"].detach(),
                }

                matched_indices = criterion.matcher(match_outputs, targets)

                target_label_map = torch.full(
                    (bs * num_queries,),
                    -1,
                    dtype=torch.long,
                    device=device,
                )

                for b, (src_idx, tgt_idx) in enumerate(matched_indices):
                    flat_src_idx = b * num_queries + src_idx
                    target_label_map[flat_src_idx] = targets[b]["labels"][tgt_idx]


                outputs_logits = outputs["pred_logits"].flatten(0, 1).softmax(-1)  # (N, 80)
                d_out = d_out.flatten(0, 1)  # (N, feat)

                max_vals, max_idxs = torch.max(outputs_logits, dim=1)  # (N,), (N,)
                # print("max_vals,max_idxs:", max_vals.shape, max_idxs.shape)
                dg_class_tensor = torch.tensor(DG_class_list, dtype=torch.long, device=max_idxs.device)
                # valid_mask = (max_vals > 0.9) & (dg_class_tensor[max_idxs] < 1)
                gt_mask = target_label_map >= 0
                target_classes_for_index = target_label_map.clamp(min=0)
                valid_mask = (
                        (max_vals > 0.9)
                        & gt_mask
                        & (dg_class_tensor[target_classes_for_index] < 1)
                )
                # print("valid_mask:", valid_mask.shape)
                if valid_mask.any():
                    valid_positions = valid_mask.nonzero(as_tuple=True)[0]  #

                    valid_classes = target_label_map[valid_positions]

                    K = len(valid_positions)

                    first_local = torch.full((80,), K, dtype=torch.long, device=valid_classes.device)
                    first_local.scatter_reduce_(
                        0, valid_classes,
                        torch.arange(K, device=valid_classes.device),
                        reduce='amin', include_self=True
                    )
                    has_first = first_local < K  #
                    sel_classes = has_first.nonzero(as_tuple=True)[0]  #
                    sel_tokens = valid_positions[first_local[sel_classes]]  #
                    M = sel_tokens.shape[0]

                    sel_classes_list = sel_classes.tolist()
                    for cls in sel_classes_list:
                        class_list.append(cls)
                        DG_class_list[cls] += 1
                    if len(class_list) > 78:
                        print("class_list:", class_list, len(class_list))

                    filtered_x = d_out[sel_tokens].to(dtype=torch.float32)  # (M, feat)
                    # print("filtered_x:", filtered_x.shape)
                    major = filtered_x.unsqueeze(1).clone().detach()  # (M, 1, feat)
                    # print("major:", major.shape)
                    y_batch = torch.zeros(M, 80, dtype=torch.float32, device=major.device)
                    y_batch[torch.arange(M, device=major.device), sel_classes] = 1.0  # (M, 80)
                    # print("y_batch:", y_batch.shape)
                    dg_out, dg_weight, peak_list, bm_ = fast_part1(
                        major,
                        torch.tensor(epoch_),
                        is_train=True,
                        y_=y_batch,
                        class_i=sel_classes  # (M,)
                    )

                    torch.save(dg_weight, './results/save/net_state/dg_main11.pth')
                    torch.save(peak_list, './results/save/net_state/peak_main11.pth')
                    torch.save(fast_part1.dg_max, './results/train/dg_sim')

                metric_logger.update(loss=0)
                metric_logger.update(lr=optimizer.param_groups[0]["lr"])

    else:
        dg_state_load = torch.load(dg_state)
        dg_peak_load = torch.load(peak_state)
        fast_part1.dg.weights = dg_state_load
        fast_part1.dg.peak_list = dg_peak_load
        print('DG done')
    # CA3
    print(f"CA3 start")
    fast_part1.eval()
    ca3_loss = []
    b = 0
    if ca3_state == None:
        for epoch_ in range(epochs3):
            if b == 1:
                break
            header = 'CA3 Epoch: [{}]'.format(epoch_)
            CA3_class_list = [0] * 80
            for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
                # print("ca3 1 batch============")
                if sum(CA3_class_list) == 80:
                    print("CA3 80样本完成", epoch_)
                    break
                samples = samples.to(device)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                outputs, d_out = model(samples, targets)

                bs, num_queries = outputs["pred_logits"].shape[:2]

                match_outputs = {
                    "pred_logits": outputs["pred_logits"].detach(),
                    "pred_boxes": outputs["pred_boxes"].detach(),
                }

                matched_indices = criterion.matcher(match_outputs, targets)

                target_label_map = torch.full(
                    (bs * num_queries,),
                    -1,
                    dtype=torch.long,
                    device=device,
                )

                for b, (src_idx, tgt_idx) in enumerate(matched_indices):
                    flat_src_idx = b * num_queries + src_idx
                    target_label_map[flat_src_idx] = targets[b]["labels"][tgt_idx]


                outputs_logits = outputs["pred_logits"].flatten(0, 1).softmax(-1)
                d_out = d_out.flatten(0, 1)

                max_vals, max_idxs = torch.max(outputs_logits, dim=1)  # [N]

                ca3_arr = torch.tensor(CA3_class_list, dtype=torch.long, device=max_idxs.device)

                gt_mask = target_label_map >= 0
                target_classes_for_index = target_label_map.clamp(min=0)
                valid_mask = (
                        (max_vals > 0.9)
                        & gt_mask
                        & (ca3_arr[target_classes_for_index] < 1)
                )

                if valid_mask.any():
                    valid_pos = valid_mask.nonzero(as_tuple=True)[0]  # [M] 满足条件的 token 位置
                    # valid_classes = max_idxs[valid_pos]  # [M]

                    valid_classes = target_label_map[valid_pos]

                    M = len(valid_classes)
                    rev_order = torch.arange(M - 1, -1, -1, device=valid_classes.device)
                    first_pos_map = torch.full((80,), M, dtype=torch.long, device=valid_classes.device)
                    first_pos_map.scatter_(0, valid_classes[rev_order], rev_order)
                    keep = first_pos_map[first_pos_map < M]  # [K]
                    final_pos = valid_pos[keep]  # [K]
                    final_classes = valid_classes[keep]  # [K]

                    for idx in final_classes.tolist():
                        CA3_class_list[idx] += 1
                    #
                    x = d_out[final_pos].to(dtype=torch.float32)  # [K, 256]
                    x_flat = x.view(x.size(0), -1)
                    x_min = x_flat.min(dim=1, keepdim=True).values  # [K, 1]
                    x_max = x_flat.max(dim=1, keepdim=True).values  # [K, 1]
                    const_rows = (x_max == x_min).squeeze(1)  # [K]
                    denom = (x_max - x_min).clamp(min=1e-8)
                    x_norm = (x_flat - x_min) / denom
                    x_norm[const_rows] = x_flat[const_rows]  #
                    major = x_norm.view_as(x).clone().detach()  # [K, 256]
                    y_batch = torch.zeros(len(final_classes), 80, device=x.device)
                    y_batch.scatter_(1, final_classes.unsqueeze(1), 1.0)  # [K, 80]

                    ca3_out = fast_part2(major, major)  # [K, ...]

                    memory_batch = torch.cat([major, y_batch], dim=1)

                    channel_size = 256
                    # print("ca3_out:", ca3_out.shape, final_classes.shape)
                    loss2 = (
                            cal_kl_loss(ca3_out[:, 0, :-80], memory_batch[:, :-80], channel_size)
                            + loss_function1(ca3_out[:, 0, :-80], memory_batch[:, :-80])
                            + loss_function2(ca3_out[:, 0, -80:], final_classes.to(ca3_out.device))
                    )
                    optimizer2.zero_grad()
                    loss2.backward()
                    optimizer2.step()
                    ca3_loss.append(loss2.item())

                metric_logger.update(loss=0)
                metric_logger.update(lr=optimizer.param_groups[0]["lr"])
                # print("stats:", {k: meter.global_avg for k, meter in metric_logger.meters.items()})

        ca3_loss = torch.tensor(ca3_loss)
        save_model(fast_part2, 'ca3')
        torch.save(ca3_loss, r'./results/train/ca3_loss')
        print('ca3 one')
    else:
        ca3_state_dict = torch.load(ca3_state)
        fast_part2.load_state_dict(ca3_state_dict)
        print('CA3 done')
    del ca3_loss
    # CA1
    print("CA1 start")
    fast_part2.eval()
    slowly_part_2.eval()
    ca1_loss = []
    c = 0
    if ca1_state == None:
        for epoch_ in range(epochs4):
            if c == 1:
                break
            header = 'CA1 Epoch: [{}]'.format(epoch_)
            CA1_class_list = [0] * 80
            for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
                print("ca1 1 batch============")
                if sum(CA1_class_list) == 80:
                    print("CA1 80样本完成", epoch_)
                    break
                samples = samples.to(device)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]
                time0 = time.time()
                outputs, d_out = model(samples, targets)

                bs, num_queries = outputs["pred_logits"].shape[:2]

                match_outputs = {
                    "pred_logits": outputs["pred_logits"].detach(),
                    "pred_boxes": outputs["pred_boxes"].detach(),
                }

                matched_indices = criterion.matcher(match_outputs, targets)

                target_label_map = torch.full(
                    (bs * num_queries,),
                    -1,
                    dtype=torch.long,
                    device=device,
                )

                for b, (src_idx, tgt_idx) in enumerate(matched_indices):
                    flat_src_idx = b * num_queries + src_idx
                    target_label_map[flat_src_idx] = targets[b]["labels"][tgt_idx]

                outputs_logits = outputs["pred_logits"].flatten(0, 1).softmax(-1)  # (N, 80)
                d_out = d_out.flatten(0, 1)  # (N, feat_dim)

                max_vals, max_idxs = torch.max(outputs_logits, dim=1)  # (N,), (N,)
                # print(max_vals[max_vals>0.9])
                # valid_mask = max_vals > 0.9  # (N,) bool
                gt_mask = target_label_map >= 0
                valid_mask = (max_vals > 0.9) & gt_mask
                time1 = time.time()
                if valid_mask.any():
                    filtered_x = d_out[valid_mask].to(dtype=torch.float32)  # (K, feat_dim)
                    # filtered_y = max_idxs[valid_mask]  # (K,)
                    filtered_y = target_label_map[valid_mask]  #
                    K = filtered_x.shape[0]

                    major = filtered_x.unsqueeze(1).clone().detach()  # (K, 1, feat_dim)

                    dg_out, dg_weight, peak_list, bm_ = fast_part1(major, is_train=False)

                    time2 = time.time()
                    dg_out = dg_out.clone().detach()
                    dg_weight = dg_weight.clone().detach()
                    peak_list = peak_list.clone().detach()

                    clue = label2clue_batch_(filtered_y, peak_list, dg_weight)  # (K, ...)
                    # print("clue:", clue.shape)
                    clue = clue.squeeze(1)  #

                    flat = major.view(K, -1)
                    mn = flat.min(dim=1)[0].view(K, 1, 1)
                    mx = flat.max(dim=1)[0].view(K, 1, 1)
                    major = (major - mn) / (mx - mn + 1e-8)
                    major = major.clone().detach().squeeze(1)

                    time3 = time.time()
                    ca3_out = fast_part2(major, clue)
                    ca3_out = ca3_out.clone().detach()

                    ca3_out = min_max_normalize_per_batch(ca3_out)
                    ca1_out_pos = slowly_part_ca1(ca3_out)
                    # print("ca1_out_pos:", ca1_out_pos.shape)
                    ca1_target_pos = ca1_handle_pos(ca3_out, major)

                    time4 = time.time()

                    total_loss = loss_function1(ca1_out_pos[:, 0], ca1_target_pos)
                    optimizer3.zero_grad()
                    total_loss.backward()
                    optimizer3.step()
                    ca1_loss.append(total_loss.item())
                    torch.cuda.empty_cache()
                    time5 = time.time()

                if len(ca1_loss) > 10:
                    print("loss:", ca1_loss[:10], ca1_loss[-10:])
                metric_logger.update(loss=0)
                metric_logger.update(lr=optimizer.param_groups[0]["lr"])
                # 清理batch数据
                del samples, targets, outputs, d_out, outputs_logits
        ca1_loss = torch.tensor(ca1_loss)
        save_model(slowly_part_ca1, f'ca1')
        torch.save(ca1_loss, r'./results/train/ca1_loss')
    else:
        ca1_state_dict = torch.load(ca1_state)
        slowly_part_ca1.load_state_dict(ca1_state_dict)
        print('CA1 done')
    del ca1_loss
    # CC
    print("CC start")
    slowly_part_ca1.eval()
    slowly_part_2.train()
    ce_loss = []
    d = 0
    if cc_state == None:
        for epoch_ in range(epochs5):
            counter = 0
            if d == 1:
                break
            header = 'CC Epoch: [{}]'.format(epoch_)
            cc_class_list = [0] * 80
            for samples, targets in metric_logger.log_every(data_loader, print_freq, header):
                if sum(cc_class_list) == 80:
                    print("80样本完成")
                    break
                samples = samples.to(device)
                targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

                outputs, d_out = model(samples, targets)

                match_outputs = {
                    "pred_logits": outputs["pred_logits"].detach(),
                    "pred_boxes": outputs["pred_boxes"].detach(),
                }
                matched_indices = criterion.matcher(match_outputs, targets)
                bs, num_queries = outputs["pred_logits"].shape[:2]
                target_label_map = torch.full(
                    (bs * num_queries,),
                    -1,
                    dtype=torch.long,
                    device=device,
                )
                for b, (src_idx, tgt_idx) in enumerate(matched_indices):
                    flat_src_idx = b * num_queries + src_idx
                    target_label_map[flat_src_idx] = targets[b]["labels"][tgt_idx]

                # print(" outputs_pred_logits:", outputs['pred_logits'].max(), outputs['pred_logits'].min())
                outputs_logits = outputs["pred_logits"].flatten(0, 1).softmax(-1)  # [N, 80]
                d_out = d_out.flatten(0, 1)  # [N, D]
                old_logits = outputs["pred_logits"]
                flat_logits = old_logits.flatten(0, 1)

                max_vals, max_idxs = torch.max(outputs_logits, dim=1)

                gt_mask = target_label_map >= 0

                mask = (max_vals > 0.5) & gt_mask

                # mask = gt_mask
                if mask.any():
                    filtered_d = d_out[mask].to(dtype=torch.float32)
                    y = target_label_map[mask]
                    major = filtered_d.clone().detach().unsqueeze(1)  # [M, 1, D]

                    dg_out, dg_weight, peak_list, bm_ = fast_part1(major, is_train=False)
                    # print("dg_out:", dg_out.shape)
                    dg_out = dg_out.clone().detach()
                    dg_weight = dg_weight.clone().detach()
                    peak_list = peak_list.clone().detach()
                    # print("dg_out:", dg_out.shape)
                    clue = major2clue(dg_out, peak_list, dg_weight)
                    clue = clue.squeeze(1)
                    # print("clue1:", clue)
                    M = major.shape[0]
                    major_flat = major.view(M, -1)  # [M, D]
                    mn = major_flat.min(dim=1)[0].view(M, 1, 1)  # [M, 1, 1]
                    mx = major_flat.max(dim=1)[0].view(M, 1, 1)  # [M, 1, 1]
                    major_norm = (major - mn) / (mx - mn + 1e-8)  # [M, 1, D]
                    # print("clue min/max:", clue.min().item(), clue.max().item())
                    ca3_out = fast_part2(major_norm, clue).clone().detach()
                    ca3_out = min_max_normalize_per_batch(ca3_out)
                    ca1_out_pos = slowly_part_ca1(ca3_out)
                    ca1_out = ca1_handle_output(ca3_out, ca1_out_pos)

                    ca1_out = min_max_normalize_per_batch(ca1_out)
                    output, _, _ = slowly_part_2(major_norm, ca1_out, 256)
                    CEloss4 = loss_function2(output.squeeze(1), y)  # [M, C] vs [M]
                    optimizer4.zero_grad()
                    CEloss4.backward()
                    optimizer4.step()
                    ce_loss.append(CEloss4.item())
                    torch.cuda.empty_cache()

                    save_loss_list(ce_loss, "loss_data.txt")

                metric_logger.update(loss=0)
                metric_logger.update(lr=optimizer.param_groups[0]["lr"])
                # break
        ce_loss = torch.tensor(ce_loss)
        torch.save(ce_loss, r'./results/train/ce_loss')
        save_model(slowly_part_2, f'cc')

    else:
        cc_state_dict = torch.load(cc_state)
        slowly_part_2.load_state_dict(cc_state_dict)
        print('CC done')

    # gather the stats from all processes
    metric_logger.update(loss=0)
    metric_logger.update(lr=optimizer.param_groups[0]["lr"])
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    return {k: meter.global_avg for k, meter in metric_logger.meters.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, criterion: torch.nn.Module, postprocessors, data_loader, base_ds, device,
             output_dir):
    model.eval()
    criterion.eval()

    # 2.加载海马网络
    fast_part1 = Fast_learning_part1_fuzzy(device=device)  # DG
    fast_part1.to(device)
    fast_part2 = Fast_learning_part2()  # CA3
    fast_part2.to(device)
    slowly_part_ca1 = Slowly_learning_ca1()
    slowly_part_ca1.to(device)
    slowly_part_2 = Slowly_learning_sub_ec5_cc()
    slowly_part_2.to(device)
    # 加载权重
    dg_state_load = torch.load('./results/save/net_state/dg_main11.pth')  # DG
    fast_part1.dg.weights = dg_state_load
    peak_list_load = torch.load('./results/save/net_state/peak_main11.pth')
    fast_part1.dg.peak_list = peak_list_load
    ca3_state_dict = torch.load("./rtdetr_pytorch/hipnet_save/ca3_main11.pth")  # CA3
    fast_part2.load_state_dict(ca3_state_dict)
    ca1_state_dict = torch.load("./rtdetr_pytorch/hipnet_save/ca1_main11.pth")  # CA1
    slowly_part_ca1.load_state_dict(ca1_state_dict)
    cc_state_dict = torch.load("./rtdetr_pytorch/hipnet_save/cc_main11.pth")  # CC
    slowly_part_2.load_state_dict(cc_state_dict)

    raw_model = model.module if hasattr(model, 'module') else model
    num_classes = raw_model.decoder.num_classes
    if num_classes % 8 == 0:
        num_heads = 8
    elif num_classes % 4 == 0:
        num_heads = 4
    elif num_classes % 2 == 0:
        num_heads = 2
    else:
        num_heads = 1
    logit_refiner = LogitSelfAttentionRefiner(
        num_classes=num_classes,
        num_heads=num_heads,
        num_layers=2,
        dropout=0.0,
    ).to(device)

    refiner_path = os.path.join(r'./results/train/logit_refiner.pth')
    refiner_state = torch.load(refiner_path, map_location=device)
    logit_refiner.load_state_dict(refiner_state)
    logit_refiner.eval()

    metric_logger = MetricLogger(delimiter="  ")
    # metric_logger.add_meter('class_error', SmoothedValue(window_size=1, fmt='{value:.2f}'))
    header = 'Test:'

    # iou_types = tuple(k for k in ('segm', 'bbox') if k in postprocessors.keys())
    iou_types = postprocessors.iou_types
    coco_evaluator = CocoEvaluator(base_ds, iou_types)
    # coco_evaluator.coco_eval[iou_types[0]].params.iouThrs = [0, 0.1, 0.5, 0.75]

    panoptic_evaluator = None
    # if 'panoptic' in postprocessors.keys():
    #     panoptic_evaluator = PanopticEvaluator(
    #         data_loader.dataset.ann_file,
    #         data_loader.dataset.ann_folder,
    #         output_dir=os.path.join(output_dir, "panoptic_eval"),
    #     )
    counter_p = 0
    counter_n = 0
    counter_q = 0
    counter_yy = 0
    counter_f2h = 0
    counter_f2h_ = 0
    counter = 0
    counter_iou = 0
    counter_iou_ = 0

    for samples, targets in metric_logger.log_every(data_loader, 10, header):
        samples = samples.to(device)
        targets = [{k: v.to(device) for k, v in t.items()} for t in targets]

        outputs, d_out = model(samples, targets)

        match_outputs = {
            "pred_logits": outputs["pred_logits"].detach(),
            "pred_boxes": outputs["pred_boxes"].detach(),
        }
        matched_indices = criterion.matcher(match_outputs, targets)
        bs, num_queries = outputs["pred_logits"].shape[:2]
        target_label_map = torch.full(
            (bs * num_queries,),
            -1,
            dtype=torch.long,
            device=device,
        )
        for b, (src_idx, tgt_idx) in enumerate(matched_indices):
            flat_src_idx = b * num_queries + src_idx
            target_label_map[flat_src_idx] = targets[b]["labels"][tgt_idx]

        old_logits = outputs["pred_logits"]
        flat_logits = old_logits.flatten(0, 1)

        def print_query_iou_debug(i, mask, old_logits, pred_boxes, targets, new_class=None):
            B, Q, C = old_logits.shape
            mask_positions = mask.nonzero(as_tuple=True)[0]
            flat_idx = mask_positions[i].item()
            batch_idx = flat_idx // Q
            query_idx = flat_idx % Q
            logits = old_logits[batch_idx, query_idx]  # [C]
            scores = logits.sigmoid()  # [C]
            pred_score, pred_class = scores.max(dim=0)
            pred_class = pred_class.item()
            pred_score = pred_score.item()
            pred_box = pred_boxes[batch_idx, query_idx].unsqueeze(0)  # [1, 4], cxcywh
            tgt_boxes = targets[batch_idx]["boxes"]  # [num_gt, 4], cxcywh
            tgt_labels = targets[batch_idx]["labels"]  # [num_gt]

            if new_class is not None:
                new_score = scores[new_class].item()
                # print(f"new_class: {new_class}")
                # print(f"new_class_score(before modify): {new_score:.8f}")
            if tgt_boxes.numel() == 0:
                return
            # pred_xyxy = box_cxcywh_to_xyxy(pred_box)
            # tgt_xyxy = box_cxcywh_to_xyxy(tgt_boxes)

            pred_box = outputs["pred_boxes"][batch_idx, query_idx].unsqueeze(0)  # normalized cxcywh
            tgt_boxes = targets[batch_idx]["boxes"]  # pixel xyxy
            orig_size = targets[batch_idx]["orig_size"]  # [h, w]
            img_h, img_w = orig_size[0], orig_size[1]

            pred_xyxy = box_cxcywh_to_xyxy(pred_box)

            scale = torch.tensor(
                [img_w, img_h, img_w, img_h],
                device=pred_box.device,
                dtype=pred_box.dtype,
            )
            pred_xyxy = pred_xyxy * scale
            tgt_xyxy = tgt_boxes

            ious, _ = box_iou(pred_xyxy, tgt_xyxy)  # [1, num_gt]
            ious = ious[0]
            max_iou, max_gt_idx = ious.max(dim=0)
            max_gt_idx = max_gt_idx.item()
            check_class = new_class if new_class is not None else pred_class
            same_cls_mask = tgt_labels == check_class
            if same_cls_mask.any():
                same_cls_ious = ious[same_cls_mask]
                same_cls_gt_indices = same_cls_mask.nonzero(as_tuple=True)[0]
                same_cls_max_iou, local_idx = same_cls_ious.max(dim=0)
                same_cls_gt_idx = same_cls_gt_indices[local_idx].item()
            else:
                ...
            return ious[max_gt_idx].detach(), pred_class, pred_score, new_class, new_score, tgt_labels[
                max_gt_idx].detach()

        # print(" outputs_pred_logits:", outputs['pred_logits'].max(),outputs['pred_logits'].min())
        outputs_logits = outputs["pred_logits"].flatten(0, 1).sigmoid()  # .softmax(-1)  # [N, 80]
        new_logits = outputs["pred_logits"].clone().flatten(0, 1)

        d_out = d_out.flatten(0, 1)  # [N, D]

        max_vals, max_idxs = torch.max(outputs_logits, dim=1)

        gt_mask = target_label_map >= 0

        mask = (max_vals > 0.5) & (max_vals < 0.9) & gt_mask

        # mask = gt_mask
        if mask.any():
            filtered_d = d_out[mask].to(dtype=torch.float32)
            y = target_label_map[mask]
            major = filtered_d.clone().detach().unsqueeze(1)

            dg_out, dg_weight, peak_list, bm_ = fast_part1(major, is_train=False)

            dg_out = dg_out.clone().detach()
            dg_weight = dg_weight.clone().detach()
            peak_list = peak_list.clone().detach()

            clue = major2clue(dg_out, peak_list, dg_weight)

            clue = clue.squeeze(1)

            M = major.shape[0]
            major_flat = major.view(M, -1)  # [M, D]
            mn = major_flat.min(dim=1)[0].view(M, 1, 1)  # [M, 1, 1]
            mx = major_flat.max(dim=1)[0].view(M, 1, 1)  # [M, 1, 1]

            major_norm = (major - mn) / (mx - mn + 1e-8)  # [M, 1, D]

            ca3_out = fast_part2(major_norm, clue).clone().detach()

            ca3_out = min_max_normalize_per_batch(ca3_out)
            ca1_out_pos = slowly_part_ca1(ca3_out)

            ca1_out = ca1_handle_output(ca3_out, ca1_out_pos)

            ca1_out = min_max_normalize_per_batch(ca1_out)

            output, _, _ = slowly_part_2(major_norm, ca1_out, 256)
            hip_logits = output.squeeze(1) if output.dim() == 3 else output  # [M, 80]

            fused_logits = flat_logits.clone()
            mask_indices = torch.where(mask)[0]
            for i in range(len(hip_logits)):

                pos = mask_indices[i]

                idx_flat = torch.argmax(flat_logits[pos])
                idx_hip = torch.argmax(hip_logits[i])

                if idx_flat != idx_hip:
                    v, ind = torch.topk(flat_logits[pos], k=2)
                    v_h, ind_h = torch.topk(hip_logits[i], k=2)

                    iou_score, pred_class, pred_score, new_class, new_score, gt_class = print_query_iou_debug(
                        i=i,
                        mask=mask,
                        old_logits=old_logits,
                        pred_boxes=outputs["pred_boxes"],
                        targets=targets,
                        new_class=torch.argmax(hip_logits[i]),
                    )
                    if (v_h[0] - v_h[1] > 0.19 and v[0] - v[1] < 0.1) and (
                            hip_logits[i].max() > 4.5 and flat_logits[pos].max() < 0.9):
                        idx = torch.argmax(hip_logits[i]).item()
                        fused_logits[pos, idx] = 4 + flat_logits[pos, idx]
                        counter_iou += 1
                        if new_class == gt_class:
                            counter_f2h += 1
                        elif pred_class == gt_class:
                            counter_f2h_ += 1

            outputs["pred_logits"] = fused_logits.reshape_as(old_logits)

        orig_target_sizes = torch.stack([t["orig_size"] for t in targets], dim=0)
        results = postprocessors(outputs, orig_target_sizes)

        # print("results:",results[0]["scores"].shape)

        # results = postprocessors(outputs, targets)

        # if 'segm' in postprocessors.keys():
        #     target_sizes = torch.stack([t["size"] for t in targets], dim=0)
        #     results = postprocessors['segm'](results, outputs, orig_target_sizes, target_sizes)

        res = {target['image_id'].item(): output for target, output in zip(targets, results)}
        if coco_evaluator is not None:
            coco_evaluator.update(res)

        # if panoptic_evaluator is not None:
        #     res_pano = postprocessors["panoptic"](outputs, target_sizes, orig_target_sizes)
        #     for i, target in enumerate(targets):
        #         image_id = target["image_id"].item()
        #         file_name = f"{image_id:012d}.png"
        #         res_pano[i]["image_id"] = image_id
        #         res_pano[i]["file_name"] = file_name
        #     panoptic_evaluator.update(res_pano)
    # gather the stats from all processes
    metric_logger.synchronize_between_processes()
    print("Averaged stats:", metric_logger)
    if coco_evaluator is not None:
        coco_evaluator.synchronize_between_processes()
    if panoptic_evaluator is not None:
        panoptic_evaluator.synchronize_between_processes()

    # accumulate predictions from all images
    if coco_evaluator is not None:
        coco_evaluator.accumulate()
        coco_evaluator.summarize()
    # new
    if coco_evaluator is not None and 'bbox' in iou_types:
        bbox_stats = coco_evaluator.coco_eval['bbox'].stats

        print("[COCO bbox stats high precision]")
        print(f"AP@[0.50:0.95] = {bbox_stats[0]:.8f}")
        print(f"AP@0.50        = {bbox_stats[1]:.8f}")
        print(f"AP@0.75        = {bbox_stats[2]:.8f}")
        print(f"AP small       = {bbox_stats[3]:.8f}")
        print(f"AP medium      = {bbox_stats[4]:.8f}")
        print(f"AP large       = {bbox_stats[5]:.8f}")
        print(f"AR@1           = {bbox_stats[6]:.8f}")
        print(f"AR@10          = {bbox_stats[7]:.8f}")
        print(f"AR@100         = {bbox_stats[8]:.8f}")
        print(f"AR small       = {bbox_stats[9]:.8f}")
        print(f"AR medium      = {bbox_stats[10]:.8f}")
        print(f"AR large       = {bbox_stats[11]:.8f}")

    # panoptic_res = None
    # if panoptic_evaluator is not None:
    #     panoptic_res = panoptic_evaluator.summarize()

    stats = {}
    # stats = {k: meter.global_avg for k, meter in metric_logger.meters.items()}
    if coco_evaluator is not None:
        if 'bbox' in iou_types:
            stats['coco_eval_bbox'] = coco_evaluator.coco_eval['bbox'].stats.tolist()
        if 'segm' in iou_types:
            stats['coco_eval_masks'] = coco_evaluator.coco_eval['segm'].stats.tolist()

    # if panoptic_res is not None:
    #     stats['PQ_all'] = panoptic_res["All"]
    #     stats['PQ_th'] = panoptic_res["Things"]
    #     stats['PQ_st'] = panoptic_res["Stuff"]

    return stats, coco_evaluator
