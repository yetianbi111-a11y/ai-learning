import torch
import torch.nn as nn
import math

class BertSelfAttention(nn.Module):
    def __init__(self,d_model,num_heads):
        super().init()
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads

        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        self.W_q = nn.Linear(d_model,d_model)
        self.W_k = nn.Linear(d_model,d_model)
        self.W_v = nn.Linear(d_model,d_model)
        self.output = nn.Linear(d_model,d_model)
        self.dropout = nn.Dropout(0.1)
        self.softmax = nn.Softmax(dim=-1)

    def forward(self,x,attention_mask):
        batch_size, seq_len, hidden_dim = x.size()

        # 1. 线性变换
        Q = self.W_q(x)
        K = self.W_k(x) 
        V = self.W_v(x)

        # 2. 分头
        Q = Q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = K.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = V.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # 3. 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # 应用注意力掩码
        if attention_mask is not None:
            scores = scores.masked_fill(attention_mask == 0, float('-inf'))

        attention_weights = self.softmax(scores)

        # 4. 加权求和
        output = torch.matmul(attention_weights, V)

        # 5. 合并头
        output = output.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # 6. 输出线性变换
        output = self.output(output)
        output = self.dropout(output)

        return output

class FeedForward(nn.Module):
    def __init__(self,d_model,d_ff):
        super().__init__()
        self.ff1 = nn.Linear(d_model,d_ff)
        self.gelu = nn.GELU()
        self.ff2 = nn.Linear(d_ff,d_model)
        self.dropout = nn.Dropout(0.1)

    def forward(self,x):
        output = self.ff1(x)
        output = self.gelu(output)
        output = self.ff2(output)
        output = self.dropout(output)
        return output

class BertEncoderLayer(nn.Module):
    def __init__(self,d_model,num_heads,d_ff):
        super().__init__()
        self.self_attention = BertSelfAttention(d_model,num_heads)
        self.layer_norm1 = nn.LayerNorm(d_model)
        self.feed_forward = FeedForward(d_model,d_ff)
        self.layer_norm2 = nn.LayerNorm(d_model)

    def forward(self,x,attention_mask):
        # Self-Attention
        attention_output = self.self_attention(x,attention_mask)
        x = self.layer_norm1(x + attention_output)  #残差连接

        # Feed Forward
        ff_output = self.feed_forward(x)
        x = self.layer_norm2(x + ff_output)  #残差连接

        return x