import torch
import torch.nn as nn

from transformers import BertTokenizer

def test():
    tokenizer = BertTokenizer.from_pretrained(
        "bert-base-chinese"
    )

    text = "我国人工智能技术取得重大突破"

    encoding = tokenizer(
        text,
        padding="max_length",
        truncation=True,
        max_length=32,
        return_tensors="pt"
    )

    print("input_ids:")#三个参数：输入ids、注意力掩码（补齐到长度的位置为0）、token类型ids
    print(encoding["input_ids"])

    print("\nattention_mask:")
    print(encoding["attention_mask"])

    print("\ntoken_type_ids:")
    print(encoding["token_type_ids"])

    print("\n张量形状:")
    for key, value in encoding.items():
        print(key, value.shape)


class BertEmbedding(nn.Module):
    def __init__(self,vocab_size, hidden_size,max_position):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, hidden_size)
        self.position_embedding = nn.Embedding(max_position, hidden_size)
        self.segment_embedding = nn.Embedding(2, hidden_size)#处理两个句子输入的情况，句子A和句子B分别对应0和1

        self.layer_norm = nn.LayerNorm(hidden_size)
        self.dropout = nn.Dropout(0.1)

    def forward(self, input_ids, token_type_ids):
        seq_len = input_ids.size(1)
        position_ids = torch.arange(seq_len, device=input_ids.device)

        token_embeds = self.token_embedding(input_ids)
        position_embeds = self.position_embedding(position_ids)
        segment_embeds = self.segment_embedding(token_type_ids)
        #三种emdeddings相加
        embeddings = token_embeds + position_embeds + segment_embeds
        embeddings = self.layer_norm(embeddings)
        embeddings = self.dropout(embeddings)

        return embeddings
