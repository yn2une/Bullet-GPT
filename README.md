# Bullet-GPT

这是一个从0构建的GPT项目，基于一张RTX 5060进行训练和推理。

我们会不断优化模型的性能和表现，但始终保持消费级显卡单卡可运行的水平，最终目标是探索小参数模型的智能边界。

This is a GPT project built from scratch, trained and inferenced on a single RTX 5060.

We will continuously optimize the model's performance and capabilities, while always keeping it runnable on a single consumer-grade GPU. The ultimate goal is to explore the intelligence frontier of small-parameter models.


## 在本地尝试它 Try it locally

在仓库的根目录运行这些命令。下列示例使用的是 PowerShell风格命令，baseline在 Windows 上运行，使用 Python 3.13 和 NVIDIA GeForce RTX 5060 Laptop GPU。

Run the commands from the repository root. The examples use PowerShell. The baseline ran on Windows with Python 3.13 and an NVIDIA GeForce RTX 5060 Laptop GPU.

### 1. 准备环境 Prepare the environment

在一个全新的 Python 环境中，安装与你的硬件兼容的 PyTorch 版本以进行 GPU 训练。当 CUDA 不可用时，训练脚本会回退到 CPU。我们并不保证CPU环境下一切训练和推理还能正常运行。

In a fresh Python environment, install a [PyTorch build compatible with your hardware](https://pytorch.org/get-started/locally/) for GPU training. The training script falls back to CPU when CUDA is unavailable.We do not guarantee that all training and inference will still work properly in a CPU environment.

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 2. 下载训练数据 Download the training data 

以Tiny Shakespeare为例

using Tiny Shakespeare as an example

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -OutFile data/input.txt
```

分词器从完整文本构建其词表。默认前 90% 的字符构成训练集，剩余的 10% 构成验证集。

目前采用的是最基础的CharTokenizer。后续会采用更高效的Tokenizer进行训练。

The tokenizer builds its vocabulary from the full text. The first 90% of characters form the training split and the remaining 10% form the validation split. 

Currently, the most basic CharTokenizer is used. A more efficient tokenizer will be adopted for training in the future.

### 3. 训练与断点续训 Train and resume

如果想复现baseline，请将 `bullet_gpt/config.py` 中的值设置为与下表一致。使用以下命令启动一次全新的运行：

For the baseline, set the values in `bullet_gpt/config.py` to match the table below. Start a fresh run with:

```powershell
python train.py --max_iters 10000
```

如果想进行续训：

To continue the same run for 2,000 more updates:

```powershell
python train.py --resume checkpoints/latest.pt --max_iters 12000
```

`--max_iters` sets the total target step count. Keep the corpus unchanged when resuming. The checkpoint contains the model and optimizer states, configurations, vocabulary, completed step count and PyTorch RNG states. Back up the checkpoint and CSV before starting a new experiment at the same paths.

### 4. 推理与文本生成 Inference and Text Generation

```powershell
python generate.py
```

在v0.1版本中，我们暂时没有看到连贯的、有意义的连贯句子出现，但已经有正确拼写的英文单词出现。下方是baseline的相关示例：

In v0.1, we have not yet seen coherent, meaningful sentences appear, but correctly spelled English words have already emerged. Below is a relevant example from the baseline:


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

### 5. 写入训练日志 Plot a training log

这一部分完全由ChatGPT负责完成。
This part was completed entirely by ChatGPT.

```powershell
python -m pip install -r requirements-dev.txt
python scripts/plot_metrics.py --log logs/baseline.csv
```

Pass the actual CSV path if it differs. The script reads `step,train_loss,val_loss,tokens_per_sec`. It writes both PNGs to `assets/` by default. Use `--out plots` to keep the baseline images intact.

## Code map

| File | Responsibility |
| --- | --- |
| `bullet_gpt/model.py` | Attention, feed-forward layers, decoder blocks and sampling |
| `bullet_gpt/tokenizer.py` | Character vocabulary, encoding and decoding |
| `bullet_gpt/data.py` | Dataset splits and vectorized window sampling |
| `bullet_gpt/config.py` | Model and training configurations |
| `bullet_gpt/checkpoint.py` | Saving, inference loading and training recovery |
| `train.py` | Training, evaluation and logging |
| `generate.py` | Interactive generation |
| `scripts/plot_metrics.py` | Offline plots from CSV logs |

## 致敬 Acknowledgments

仓库的大部分灵感来自于Andrej Karpathy的[Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY)和[nanoGPT](https://github.com/karpathy/nanoGPT)，训练数据来自于[Tiny Shakespeare in char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).Karpathy是世界上最伟大的人工智能教育家之一。

Inspired by Andrej Karpathy's [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) and [nanoGPT](https://github.com/karpathy/nanoGPT). The training text comes from [Tiny Shakespeare in char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).Karpathy is one of the greatest AI educator on the world.
