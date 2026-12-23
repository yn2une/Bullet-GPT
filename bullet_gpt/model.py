import torch
import torch.nn.functional as F
from torch import nn

from .config import GPTConfig


class Head(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.head_size = config.head_size
        self.key = nn.Linear(config.n_embd, config.head_size, bias=False)
        self.query = nn.Linear(config.n_embd, config.head_size, bias=False)
        self.value = nn.Linear(config.n_embd, config.head_size, bias=False)
        self.register_buffer(
            "tril", torch.tril(torch.ones(config.block_size, config.block_size))
        )
        # 这个地方是建立一个下三角矩阵作为buffer 语法是命名为tril 后续
        # 可以用self.tril访问 然后形状是(T,T)

    def forward(self, x):
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        wei = q @ k.transpose(1, 2)
        # 这里得到wei的形状是(B,T,T)，(a,b)表示Qa和Kb算出来的注意力分数
        wei = wei * self.head_size**-0.5
        # 这个地方除以一次根号headsize 可以避免点积出来的那个数值太大 softmax之后太极端

        T = x.shape[1]
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        # 这里做了causal mask因果掩码 把上三角权重全部换成-inf 也就是说 每个token和未来token的
        # 注意力分数都是负无穷 不做参考 这些后面softmax之后自动会变成0
        wei = torch.softmax(wei, 2)
        # 2表示沿着第二维进行softmax 也就是遍历最后一个T维度进行softmax
        output = wei @ v
        # output的形状是(B,T,H)
        return output

    # 注意：我们希望得到的是(B,T,C)形状的最终输出 这里的一个output其实是一个head的输出
    # 我们采用multi-head-attention机制 把多个头的输出拼接并投影 得到最终输出


class MultiHeadAttention(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.heads = nn.ModuleList([Head(config) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)

    def forward(self, x):
        out = torch.cat([head(x) for head in self.heads], dim=-1)
        out = self.proj(out)
        return out


class FFN(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.up_proj = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.act = nn.GELU()
        self.down_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        x = self.up_proj(x)
        x = self.act(x)
        x = self.down_proj(x)
        return x


class Block(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadAttention(config)
        self.ffn = FFN(config)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class BulletGPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.tokEmbedding = nn.Embedding(config.vocab_size, config.n_embd)
        self.posEmbedding = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size)
        self.config = config

    def forward(self, x, targets=None):
        B, T = x.shape
        pos = torch.arange(T, device=x.device)
        x = self.tokEmbedding(x) + self.posEmbedding(pos)
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))

        if targets is None:
            loss = None

        else:
            B, T, V = logits.shape
            logits_flat = logits.reshape(B * T, V)
            targets_flat = targets.reshape(B * T)
            loss = F.cross_entropy(logits_flat, targets_flat)
            # cross_entropy接受两个参数:input 和 target
            # 其中input形状是(N,V) target形状是(N) N表示任务总数 V表示有多少候选类别
            # 这里logits一开始是B,T,V，需要合并前两维
            # targets是(B,T)，也需要合并
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens=100):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size :]
            logits, _ = self(idx_cond)
            logit = logits[:, -1, :]
            probs = F.softmax(logit, -1)
            next_token = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_token], dim=1)
        return idx
