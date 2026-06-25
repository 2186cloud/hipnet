import matplotlib.pyplot as plt
import torch

fbox_size = 18 * 18
fbox_size_edge = 18
path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\dg_w\dg_w_tensor([2])'
peak_path = r'C:\Users\TPG\Desktop\hipnet\Visualization\fmap\peak\peak_tensor([2])'

conv = torch.load(path)
conv = conv.cpu()
peak = torch.load(peak_path)
print(peak)

for i in range(1):
    conv_i = conv[1502].reshape(18, 18)
    plt.imshow(conv_i)
    plt.show()
