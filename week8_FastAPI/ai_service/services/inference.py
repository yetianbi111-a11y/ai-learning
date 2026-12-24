import torch
import torch.nn as nn
from transformers import BertConfig, BertModel, BertTokenizer


class BertClassifier(nn.Module):
    def __init__(self,numclasses=10):
        super().__init__()
        config = BertConfig.from_pretrained("bert-base-chinese")
        self.bert = BertModel(config)
        self.classifier = nn.Linear(768,numclasses)

    def forward(self,input_ids,attention_mask):
        outputs = self.bert(input_ids,attention_mask)
        cls_output = outputs.last_hidden_state[:,0,:]
        return self.classifier(cls_output)

class BertPredictor:
    def __init__(self, ckpt_path: str):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")

        # 1. 加载权重（weights_only=False 防止新版 PyTorch 加载字典报错）
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.id2label = ckpt["id2label"]

        # 2. 实例化模型 + 加载参数 + 切评估模式（面试必考：关掉 Dropout！）
        self.model = BertClassifier(numclasses=len(self.id2label)).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    @torch.no_grad()  # 面试必考：推理时关闭梯度计算，省显存+提速！
    def predict(self, text: str) -> tuple[str, float]:
        encoded = self.tokenizer(
            text,
            padding =True,
            truncation = True,
            max_length = 512,
            return_tensors = "pt"

        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        logits = self.model(input_ids, attention_mask)
        probs = torch.softmax(logits, dim=-1)             # 转成总和为 1 的概率分布 [1, 10]
        confidence, pred_idx = torch.max(probs, dim=-1)   # 同时拿到最大概率和对应类别下标
        label = self.id2label[pred_idx.item()]            # .item() 转成普通 Python int
        return label, round(confidence.item(), 4)         # .item() 转成普通 Python float，保留4位小数
        # TODO：自己手敲这 5 行推理逻辑！
        # 1. 用 self.tokenizer(text, truncation=True, max_length=256, return_tensors="pt") 编码
        # 2. 把 input_ids 和 attention_mask 搬到 self.device
        # 3. 调 self.model(input_ids, attention_mask) 得到 logits
        # 4. 用 torch.softmax(logits, dim=-1) 算出概率 probs，取最大值 confidence 和下标 pred_idx
        # 5. 返回 (self.id2label[pred_idx], round(confidence, 4))
        ...
if __name__ == "__main__":
    classizer = BertPredictor("D:\\Desktop\\my\\ai-learning\\week8_FastAPI\\ai_service\\weights\\best_model.pth")

    pred = classizer.predict("湖人队昨晚在NBA总决赛中绝杀对手夺冠")

    print(pred)