import torch
import torch.nn as nn

from transformers import BertModel

class BertClassifier(nn.Module):
    def __init__(self,numclasses=10):
        super().__init__()

        self.bert = BertModel.from_pretrained("bert-base-chinese")
        self.classifier = nn.Linear(768, numclasses)

    def forward(self,input_ids,attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # 获取 [CLS] token 的输出
        logits = self.classifier(cls_output)
        return logits