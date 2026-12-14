import random
import torch
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from transformers import BertTokenizer

BASE_DIR = Path(__file__).resolve().parent

categories = ['体育', '娱乐', '家居', '房产', '教育', '时尚', '时政', '游戏', '科技', '财经']
label2id = {label: idx for idx, label in enumerate(categories)}
id2label = {idx: label for label, idx in label2id.items()}


class THUCNewsDataset(Dataset):
    def __init__(self, file_path, max_samples=None):
        self.samples = []
        with open(file_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split(maxsplit=1)
                if len(parts) != 2:
                    continue
                label, text = parts
                self.samples.append((text, label2id[label]))

        # 【避坑重点】cnews.train.txt 原文件是按类别顺序排的（前5000条全是体育）！
        # 如果你想抽小样本快速调试，必须先打乱再切片，否则模型只会学到单一类别
        if max_samples is not None and max_samples < len(self.samples):
            random.seed(42)
            random.shuffle(self.samples)
            self.samples = self.samples[:max_samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def get_dataloaders(batch_size=16, max_length=256, max_train_samples=None):
    tokenizer = BertTokenizer.from_pretrained("bert-base-chinese")

    def collate_fn(batch):
        # TODO 1: 把你原来 datdset.py 里的 collate_fn 逻辑搬过来
        # 提示：取出 texts 和 labels -> 用 tokenizer 动态 padding 编码 -> 把 labels 转成 torch.long 塞进字典返回
         texts = [item[0] for item in batch]
         labels = [item[1] for item in batch]
        
            # 对当前 Batch 的文本进行编码
         encoded = tokenizer(
                texts,
                padding=True,#自动补齐
                truncation=True,
                max_length= max_length,
                return_tensors="pt"
            )
        
         encoded["labels"] = torch.tensor(labels, dtype=torch.long)
        
         return encoded

    train_dataset = THUCNewsDataset(BASE_DIR / "cnews" / "cnews.train.txt", max_samples=max_train_samples)
    val_dataset = THUCNewsDataset(BASE_DIR / "cnews" / "cnews.val.txt")

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    return train_loader, val_loader


if __name__ == "__main__":
    # 只有直接运行 python dataset.py 时才会执行这里的测试代码
    train_loader, _ = get_dataloaders(batch_size=4, max_train_samples=100)
    batch = next(iter(train_loader))
    for k, v in batch.items():
        print(k, v.shape)

   