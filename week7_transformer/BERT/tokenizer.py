import torch
from transformers import BertTokenizer

train_labels,train_texts = [],[]
val_labels,val_texts = [],[]
with open("cnews/cnews.train.txt", "r", encoding="utf-8") as f:
    train_lines = f.readlines()

train_labels = [line.split("\t",1)[0] for line in train_lines]
chars = sorted(list(set(train_labels)))
print("类别数:", chars)
train_texts = [line.split("\t",1)[1] for line in train_lines]
print("训练集样本数:", len(train_lines))

with open("cnews/cnews.val.txt", "r", encoding="utf-8") as f:
    val_lines = f.readlines()

val_labels = [line.split("\t",1)[0] for line in val_lines]
val_texts = [line.split("\t",1)[1] for line in val_lines]
print("验证集样本数:", len(val_lines))

tokenizer = BertTokenizer.from_pretrained(
    "bert-base-chinese"
)

encoding_train = tokenizer(
    train_texts,
    padding="max_length",
    truncation=True,
    max_length=128,
    return_tensors=None
)
train_input_ids = torch.tensor(encoding_train["input_ids"])
train_attention_mask = torch.tensor(encoding_train["attention_mask"])
train_labels_tensor = torch.tensor(train_labels)

encoding_val = tokenizer(
    val_texts,
    padding="max_length",
    truncation=True,
    max_length=128,
    return_tensors=None
)
val_input_ids = torch.tensor(encoding_val["input_ids"])
val_attention_mask = torch.tensor(encoding_val["attention_mask"])
val_labels_tensor = torch.tensor(val_labels)

print("input_ids:", train_input_ids.shape)
print("attention_mask:", train_attention_mask.shape)
print("labels:", train_labels_tensor.shape)

