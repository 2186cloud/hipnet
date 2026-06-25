import os
import torch
import matplotlib.pyplot as plt

path = r'C:\Users\TPG\Desktop\hipnet\results\CA3\fmap'
file = os.listdir(path)
print(file)
for f in file:
    if 'label' in f:
        epoch, type = f.split('_')[2], f.split('_')[3][-1]
        if epoch == '1' or epoch == '2' or epoch == '30' or epoch == '40' or epoch == '80':
            fpath = os.path.join(path, f)
            ca3 = torch.load(fpath)
            print(len(ca3), ca3)
            axis = [i for i in range(len(ca3))]
            plt.bar(axis, ca3.cpu().detach().numpy())
            plt.title(f)
            plt.show()

