import torch
import torch.nn as nn


class SelfAttention(nn.Module):
    def __init__(self, hidden_dim):
        super(SelfAttention, self).__init__()

        # Query, Key, Value参数矩阵
        self.query_matrix = nn.Linear(hidden_dim, 11, bias=False)
        self.key_matrix = nn.Linear(hidden_dim, 11, bias=False)
        self.value_matrix = nn.Linear(hidden_dim, 11, bias=False)

        # Dropout层
        self.dropout = nn.Dropout(0.1)

        # 注意力分数归一化的比例系数
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.scale = torch.sqrt(torch.FloatTensor([hidden_dim])).to(device)

    def forward(self, x):
        """
        x: 输入的特征矩阵，维度为(batch_size, seq_len, hidden_dim)
        """
        # 获取batch_size和seq_len
        batch_size, seq_len, hidden_dim = x.size()

        # 得到Query, Key, Value
        Q = self.query_matrix(x)  # (batch_size, seq_len, hidden_dim)
        K = self.key_matrix(x)  # (batch_size, seq_len, hidden_dim)
        V = self.value_matrix(x)  # (batch_size, seq_len, hidden_dim)

        # 计算注意力分数（内积）
        scores = torch.matmul(Q, K.transpose(1, 2))  # (batch_size, seq_len, seq_len)

        # 对注意力分数进行缩放
        scaled_scores = scores / self.scale  # (batch_size, seq_len, seq_len)

        # 对注意力分数进行softmax，得到注意力权重
        attn_weights = torch.softmax(scaled_scores, dim=-1)  # (batch_size, seq_len, seq_len)

        # 对注意力权重进行dropout
        attn_weights = self.dropout(attn_weights)

        # 将注意力权重与Value相乘，得到self-attention后的表示
        attn_output = torch.matmul(attn_weights, V)  # (batch_size, seq_len, hidden_dim)

        return attn_output, attn_weights