import json
# import torch
import matplotlib.pyplot as plt


# 2. 从txt文件读取
def load_loss_list(filepath="loss_data.txt"):
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    print(f"从 {filepath} 读取损失列表，共 {len(data)} 个值")
    return data


# 3. 绘制损失曲线
def plot_loss_curve(losses, title="Loss Curve", save_fig=None):
    plt.figure(figsize=(10, 6))
    plt.plot(losses, marker='o', linestyle='-', linewidth=2, markersize=4)
    plt.xlabel("Epoch / Step", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.title(title, fontsize=14)
    plt.grid(True, alpha=0.3)
    if save_fig:
        plt.savefig(save_fig, dpi=150, bbox_inches='tight')
        print(f"图片已保存至 {save_fig}")
    plt.show()

# 读取
# loaded_losses = load_loss_list(r"/home/shi/桌面/RT-DETR-main_hipnet/loss_data.txt")
loaded_losses = load_loss_list(r"/home/jdhx/桌面/RT-DETR-main_hipnet/loss_data.txt")
# 画图
plot_loss_curve(loaded_losses, title="Training Loss Curve", save_fig="loss_curve.png")


