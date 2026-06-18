
import matplotlib.pyplot as plt
import torch

# 1. 加载损失数据（支持张量或列表）
loss_data = torch.load(r'/home/jdhx/桌面/RT-DETR-main_hipnet/results/train/ce_loss')

# 2. 转换为可绘图的 numpy 数组或列表
if torch.is_tensor(loss_data):
    loss_data = loss_data.detach().cpu().numpy()  # 若在 GPU 上则移至 CPU
elif isinstance(loss_data, (list, tuple)):
    loss_data = loss_data  # 列表可直接使用
else:
    raise TypeError(f"不支持的数据类型: {type(loss_data)}")

# 3. 绘制损失曲线
plt.figure(figsize=(10, 6))
print(loss_data)
plt.plot(loss_data, linewidth=2, color='blue')
plt.xlabel('训练步数 / 轮次', fontsize=12)
plt.ylabel('损失值', fontsize=12)
plt.title('CA1 损失曲线', fontsize=14)
plt.grid(alpha=0.4)
# plt.savefig(r'./results/train/ca1_loss_curve.png', dpi=300)  # 保存图片（可选）
plt.show()