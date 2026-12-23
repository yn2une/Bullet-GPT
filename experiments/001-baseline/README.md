**本文全部由ChatGPT生成**

# 001 · Tiny Shakespeare baseline

一开始看到模型生成的文本，我们觉得基本上全是乱码。后来再看，发现它已经知道在哪换行，什么时候该写一个大写的人名，后面还要加个冒号了。

At first the output looked like gibberish. Then we noticed the line breaks, the names in capitals and the colon after each name.

```text
ROMEO:
Ay propest; thy shall,
Whose the hiden:
But ordm no.

KINGHAM:
It am sen you come! Hence,
What outh thou in them.
And Hath goody wound:
And lap-filly sitter me.
```

这里面我们觉得最有意思的是 `KINGHAM:`。我们用的是CharTokenizer，连冒号和换行都要模型自己一个字符一个字符地生成。现在已经能看到不少拼写正确的英文单词了，至于它们连起来是什么意思，我们也没看懂。

Our favorite bit is `KINGHAM:`. With a character tokenizer, the model has to generate even the colon and the line break one character at a time. We recognize quite a few English words by now. We're still trying to figure out what they mean together.

## 这次是怎么跑的 How we trained it

我们用一张RTX 5060 Laptop GPU跑了10000步。语料是Tiny Shakespeare，按原文顺序取前90%训练，后10%验证。

We trained on a single RTX 5060 Laptop GPU for 10,000 steps. We used the first 90% of Tiny Shakespeare for training and the remaining 10% for validation.

| 配置 Setting | 值 Value |
| --- | --- |
| 参数量 Parameters | 55,233 |
| 词表 Vocabulary | 65 characters |
| 层数 Layers / 注意力头数 Heads / 嵌入维度 Embedding width | 4 / 4 / 32 |
| 上下文 Context | 16 characters |
| Batch size | 256 |
| 优化器 Optimizer / 学习率 Learning rate | AdamW / 0.0003 |
| 随机种子 Seed | 42 |
| 评估 Evaluation | 每100步各抽20个batch / 20 batches per split every 100 steps |

每步随机抽256段，每段16个字符。算下来一共做了 `256 × 16 × 10000 = 40,960,000` 次下一个字符的预测，同一段原文会反复抽到。

Each step samples 256 windows of 16 characters. That's 40,960,000 next-character predictions over the whole run, with many windows sampled more than once.

## 训练结果 Results

![训练集和验证集的交叉熵 Training and validation loss](loss_curve.png)

前1000步左右，两条线几乎贴在一起。到第10000步，train loss是1.7202，val loss是1.8924。后面两条线越离越远，但看橙色这条线，验证集上的loss还在缓慢下降。

The curves nearly overlap for the first 1,000 steps. By step 10,000, training loss was 1.7202 and validation loss was 1.8924. The gap widened, though the orange curve was still slowly coming down.

![每秒训练的字符数 Training throughput in characters per second](throughput.png)

后半程大部分时间每秒能训练24万个字符左右。最后一个统计区间是243,070 tokens/s。这里没把验证和保存checkpoint的时间算进去。PyTorch记录的峰值显存分配量是108.06 MiB。

Throughput was around 240,000 characters/s for much of the second half and 243,070 tokens/s in the last interval. This excludes evaluation and checkpoint writes. Peak memory allocated by PyTorch was 108.06 MiB.

## 接下来想试试 What we'd like to try next

16个字符到底有多短？上面那段 `Ay propest; thy shall,` 一行就已经超过了16个字符。生成到行尾的时候，模型已经看不到行首的 `Ay` 了。

How short is a 16-character context? Even the line `Ay propest; thy shall,` is longer than that. By the end of the line, the model can no longer see the opening `Ay`.

如果把上下文拉长，训练时看到的字符总数保持不变，val loss会降多少？生成的句子会更通顺吗？

If we give the model more context but keep the total number of training characters fixed, how much will validation loss change? Will the sentences make more sense?

## 复现 Reproduction

[环境和数据准备 Setup and data](../../README.md) · [参考配置 Reference config](https://github.com/yn2une/Bullet-GPT/blob/983bcafd435fdd09d91592e6d35642a19e58f088/bullet_gpt/config.py)

在仓库根目录运行。下面的命令会重新训练并用新日志画图，已有的同名日志和checkpoint记得先备份。

Run from the repository root. These commands train a new model and plot its log. Back up any existing log and checkpoint at the same paths first.

```powershell
python -m pip install -r requirements-dev.txt
python train.py --max_iters 10000
python scripts/plot_metrics.py --log logs/baseline.csv --out plots
```
