from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import os

from dataset import get_dataloaders, id2label
from bert_classifier import BertClassifier

BASE_DIR = Path(__file__).resolve().parent


@torch.no_grad()
def evaluate(model, val_loader, criterion, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for batch in val_loader:
        input_ids = batch["input_ids"].to(device)           # [B, T]
        attention_mask = batch["attention_mask"].to(device) # [B, T]
        labels = batch["labels"].to(device)                 # [B]

        # TODO 1: 调用 model 前向传播得到 logits ([B, 10])，并计算当前 batch 的 loss
        logits = model(input_ids,attention_mask)
        loss = criterion(logits,labels)

        total_loss += loss.item() * labels.size(0)

        # TODO 2: 用 torch.argmax 在类别维度(dim=-1)取预测结果 preds ([B])，统计预测正确的个数
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)

    avg_loss = total_loss / total
    acc = correct / total
    return avg_loss, acc


def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # 1. 超参数（预训练微调学习率要用 2e-5 量级，不能太大！）
    batch_size = 32
    lr = 2e-5
    epochs = 20

    # 调试阶段可设 max_train_samples=5000 快速跑通；确认无误后改为 None 跑全量 5 万条
    train_loader, val_loader = get_dataloaders(
        batch_size=batch_size,
        max_length=256,
        max_train_samples=5000
    )

    # 2. 模型、损失函数、优化器
    model = BertClassifier(numclasses=10).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    output_dir = BASE_DIR / "outputs"
    output_dir.mkdir(exist_ok=True)
    best_val_acc = 0.0

    # 3. 训练循环
    for epoch in range(epochs):
        model.train()
        for step, batch in enumerate(train_loader, start=1):
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # TODO 3: 完成训练五步曲
            # 梯度清零 -> 前向传播算 logits -> 算 loss -> 反向传播 backward -> optimizer.step()
            ...
            
            optimizer.zero_grad()
            logits = model(input_ids,attention_mask)
            loss = criterion(logits,labels)
            loss.backward()
            optimizer.step()

            if step % 50 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] Step [{step}/{len(train_loader)}] Loss: {loss.item():.4f}")

        # 每个 Epoch 结束跑一次验证集
        val_loss, val_acc = evaluate(model, val_loader, criterion, device)
        print(f"==> Epoch [{epoch+1}/{epochs}] Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")

        # TODO 4: 如果 val_acc > best_val_acc，更新 best_val_acc 并用 torch.save 保存权重到 output_dir / "best_bert.pth"
        # （可参考你自己写的 Tiny_Gpt/train.py 第 82~92 行，把 model.state_dict() 和 id2label 一起存下来，第 3 周写 FastAPI 接口直接能用！）
        ...
        if val_acc>best_val_acc:
            best_val_acc = val_acc
            ckpt_path = output_dir/"best_model.pth"
            torch.save(
                {
                    "model_state":model.state_dict(),
                    "id2label": id2label,
                    "step":epoch+1,
                    "val_acc":val_acc

                },
                ckpt_path
            )
        print(f"  -> 已保存最优模型至 {ckpt_path}")
        
if __name__ == "__main__":
    train()