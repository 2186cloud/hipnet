import matplotlib.pyplot as plt
import torch
from modules.Hippocampus import CA3
import torch.nn as nn
from einops.layers.torch import Rearrange, Reduce
from einops import rearrange, reduce, repeat
from torch import Tensor
import torch.nn.functional as F
from demo.attention import SelfAttention


class mlp(nn.Module):
    def __init__(self):
        super(mlp, self).__init__()
        self.mlp = nn.Sequential(
            nn.Linear(27500, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 11),
        )

    def forward(self, x, y):
        data = torch.cat([x, y], dim=2)
        output = self.mlp(data)
        return output


def mlp_train(data, network, optimizer, loss_function, epochs=7):
    network.train()
    loss_list = []
    for i in range(epochs):
        for sample in data:
            x, y, z = sample[0], sample[1], sample[2]  # todo
            output = network(x, y)
            loss = loss_function(output[0], z[0])
            loss_list.append(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    loss_list = [l.detach().cpu().numpy() for l in loss_list]
    time = [i for i in range(epochs)]
    plt.plot(time, loss_list)
    plt.show()


def ca3_train(data, network, optimizer, loss_function, epochs=7):
    network.train()
    loss_list = []
    for i in range(epochs):
        for sample in data:
            x, y, z = sample[0], sample[1], sample[2]  # todo
            y = y.squeeze(0).squeeze(0)
            x = x.squeeze(0)
            output = network(y, x, y)
            loss = loss_function(output[0], z[0])
            loss_list.append(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    loss_list = [l.detach().cpu().numpy() for l in loss_list]
    time = [i for i in range(epochs)]
    plt.plot(time, loss_list)
    plt.show()


def attention_train(data, network, optimizer, loss_function, epochs=7):
    network.train()
    loss_list = []
    for i in range(epochs):
        for sample in data:
            x, y, z = sample[0], sample[1], sample[2]  # todo
            input = torch.cat([x, y], dim=2)
            output = network(input)
            loss = loss_function(output[0][0], z[0])
            loss_list.append(loss)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    loss_list = [l.detach().cpu().numpy() for l in loss_list]
    time = [i for i in range(epochs)]
    plt.plot(time, loss_list)
    plt.show()


def mlp_test(data, network):
    network.eval()
    for sample in data:
        x, y = sample[0], sample[1]  # todo
        output = network(x, y)
        print("mlp_output:", output)


def attention_test(data, network):
    network.eval()
    for sample in data:
        x, y = sample[0], sample[1]  # todo
        input = torch.cat([x, y], dim=2)
        output = network(input)
        print("att_output:", output)


def ca3_test(data, network):
    network.eval()
    for sample in data:
        x, y = sample[0], sample[1]  # todo
        y = y.squeeze(0).squeeze(0)
        x = x.squeeze(0)
        output = network(y, x, y)
        print("output:", output)


if __name__ == '__main__':
    device = torch.device(r'cuda:0' if torch.cuda.is_available() else r'cpu')
    ca3 = CA3().to(device=device)
    mlp_ = mlp().to(device=device)
    myattention = SelfAttention(27500).to(device=device)
    x = [5.0, 5, 5, 4, 5, 0, 0, 0, 0, 0, 0] + [0] * (2500 - 11)
    y = [0.5, 0, 0.1, 0, 0, 1, 0.5, 0.5, 0, 1, 1] + [0] * (25000 - 11)
    z = [110.0, 0, 111, 0, 50, 0, 111, 0, 111, 0, 111]
    z2 = [1.0, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1]
    torch.set_default_tensor_type(torch.FloatTensor)
    x = torch.tensor([[x]]).cuda()
    y = torch.tensor([[y]]).cuda()
    z = torch.tensor([[z]]).cuda()
    z2 = torch.tensor([[z2]]).cuda()
    data = [x, y, z]
    # loss = torch.nn.CrossEntropyLoss()
    loss = torch.nn.MSELoss()
    opti = torch.optim.Adam(ca3.parameters(), lr=0.0001)
    opti_mlp = torch.optim.Adam(mlp_.parameters(), lr=0.0001)
    opti_att=torch.optim.Adam(myattention.parameters(),lr=0.0001)
    ca3_train([data], ca3, opti, loss, epochs=2000)
    ca3_test([data], ca3)
    mlp_train([data], mlp_, opti_mlp, loss, epochs=5000)
    mlp_test([data], mlp_)
    attention_train([data], myattention, opti_att, loss, epochs=20000)
    attention_test([data], myattention)
    x1 = [3.0, 0, 5, 4, 5, 0, 0, 0, 0, 0, 0] + [0] * (2500 - 11)
    y1 = [0.3, 0, 0.1, 0, 0, 1, 0.5, 0.5, 0, 1, 1] + [0] * (25000 - 11)
    # x1 = [5.0, 5, 5, 4, 5, 0, 0, 0, 0, 0, 0]
    # y1 = [0.5, 0, 0.1, 0, 0, 1, 0.5, 0.5, 0, 1, 1]
    torch.set_default_tensor_type(torch.FloatTensor)
    x1 = torch.tensor([[x1]]).cuda()
    y1 = torch.tensor([[y1]]).cuda()
    data_test = [x1, y1]
    ca3_test([data_test], ca3)
    mlp_test([data_test], mlp_)
    attention_test([data_test],myattention)

