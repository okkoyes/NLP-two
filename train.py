import torch
import torch.nn as nn
import torch.optim as optim
import random
from collections import Counter
from tqdm import tqdm
import os

# =============== #
# 1. 数据读取函数 #
# =============== #
def load_corpus(path):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip().split()
    return text

# =============== #
# 2. 构建数据集 #
# =============== #
def build_dataset(corpus, window_size=2, min_freq=2):
    word_freq = Counter(corpus)
    vocab = [w for w, f in word_freq.items() if f >= min_freq]
    word_to_ix = {w: i for i, w in enumerate(vocab)}
    ix_to_word = {i: w for w, i in word_to_ix.items()}

    data = []
    for i, word in enumerate(corpus):
        if word not in word_to_ix:
            continue
        for j in range(max(0, i - window_size), min(len(corpus), i + window_size + 1)):
            if i != j and corpus[j] in word_to_ix:
                data.append((word_to_ix[word], word_to_ix[corpus[j]]))
    return data, word_to_ix, ix_to_word


# ================== #
# 3. Skip-gram 模型 #
# ================== #
class SkipGram(nn.Module):
    def __init__(self, vocab_size, embed_dim):
        super(SkipGram, self).__init__()
        self.input_emb = nn.Embedding(vocab_size, embed_dim)
        self.output_emb = nn.Embedding(vocab_size, embed_dim)

    def forward(self, center, context, negs):
        # center: (batch,)
        # context: (batch,)
        # negs: (batch, neg_k)
        center_emb = self.input_emb(center).unsqueeze(2)  # (batch, embed, 1)
        pos_emb = self.output_emb(context).unsqueeze(1)   # (batch, 1, embed)
        neg_emb = self.output_emb(negs).neg()             # (batch, neg_k, embed)

        pos_score = torch.bmm(pos_emb, center_emb).squeeze()
        neg_score = torch.bmm(neg_emb, center_emb).squeeze()

        loss = -torch.log(torch.sigmoid(pos_score)) - torch.sum(torch.log(torch.sigmoid(neg_score)), dim=1)
        return loss.mean()


# ========================== #
# 4. 训练函数（含负采样）   #
# ========================== #
def train_skipgram(corpus_path, embed_dim=100, window_size=2, neg_k=5, epochs=5, lr=0.01):
    corpus = load_corpus(corpus_path)
    data, word_to_ix, ix_to_word = build_dataset(corpus, window_size)

    print(f"语料: {len(corpus)} 词, 词汇表大小: {len(word_to_ix)}, 样本数: {len(data)}")

    model = SkipGram(len(word_to_ix), embed_dim)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    vocab_list = list(word_to_ix.values())

    for epoch in range(1, epochs + 1):
        total_loss = 0
        random.shuffle(data)
        for center, context in tqdm(data, desc=f"Epoch {epoch}"):
            negs = random.choices(vocab_list, k=neg_k)
            center = torch.tensor([center], dtype=torch.long)
            context = torch.tensor([context], dtype=torch.long)
            negs = torch.tensor([negs], dtype=torch.long)

            loss = model(center, context, negs)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        print(f"Epoch {epoch} 平均损失: {total_loss / len(data):.6f}")

    # 保存词向量
    os.makedirs("embeddings", exist_ok=True)
    with open(f"embeddings/{os.path.basename(corpus_path).split('.')[0]}_vec.txt", "w", encoding="utf-8") as f:
        for word, idx in word_to_ix.items():
            vec = model.input_emb.weight[idx].detach().numpy()
            f.write(word + " " + " ".join(map(str, vec)) + "\n")
    print(f"✅ 已保存词向量到 embeddings/{os.path.basename(corpus_path).split('.')[0]}_vec.txt")


# =================== #
# 5. 主程序入口       #
# =================== #
if __name__ == "__main__":
    # 英文语料
    train_skipgram("data/en.txt", embed_dim=100, epochs=5)
    # 中文语料
    train_skipgram("data/zh.txt", embed_dim=100, epochs=5)
