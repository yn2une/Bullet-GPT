# Bullet-GPT

A character-level GPT built from scratch in PyTorch for experiments on a single laptop GPU. The first baseline trains **55,233 parameters** on Tiny Shakespeare. It reaches **1.8924 validation loss** with **108.06 MiB** of peak GPU memory allocated by PyTorch.

The goal is to see how much language modeling performance fits within a laptop's memory and compute budget. This release covers pretraining, checkpoint recovery and text generation.

## Try it locally

Run the commands from the repository root. The examples use PowerShell. The baseline ran on Windows with Python 3.13 and an NVIDIA GeForce RTX 5060 Laptop GPU.

### 1. Prepare the environment

In a fresh Python environment, install a [PyTorch build compatible with your hardware](https://pytorch.org/get-started/locally/) for GPU training. The training script falls back to CPU when CUDA is unavailable.

```powershell
python -m pip install -r requirements.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### 2. Download Tiny Shakespeare

```powershell
New-Item -ItemType Directory -Force data | Out-Null
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt" -OutFile data/input.txt
```

The tokenizer builds its vocabulary from the full text. The first 90% of characters form the training split and the remaining 10% form the validation split. Each training window has a target shifted one character forward.

### 3. Train and resume

For the baseline, set the values in `bullet_gpt/config.py` to match the table below. Start a fresh run with:

```powershell
python train.py --max_iters 10000
```

To continue the same run for 2,000 more updates:

```powershell
python train.py --resume checkpoints/latest.pt --max_iters 12000
```

`--max_iters` sets the total target step count. Keep the corpus unchanged when resuming. The checkpoint contains the model and optimizer states, configurations, vocabulary, completed step count and PyTorch RNG states. Back up the checkpoint and CSV before starting a new experiment at the same paths.

### 4. Generate text

```powershell
python generate.py
```

Try the prompt `ROMEO:` and type `exit` to quit. Use characters present in the training vocabulary. Generation samples one character at a time using the latest 16 characters as context.

Example from the baseline run:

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

The model picks up speaker labels, line breaks and some common words. It still invents words and struggles to maintain meaning across lines.

### 5. Plot a training log

```powershell
python -m pip install -r requirements-dev.txt
python scripts/plot_metrics.py --log logs/baseline.csv
```

Pass the actual CSV path if it differs. The script reads `step,train_loss,val_loss,tokens_per_sec`. It writes both PNGs to `assets/` by default. Use `--out plots` to keep the baseline images intact.

## Tiny Shakespeare baseline

The decoder uses learned token and position embeddings, pre-normalized residual blocks, causal multi-head self-attention, a GELU feed-forward network and a final layer norm before the vocabulary projection.

| Setting | Value |
| --- | --- |
| Vocabulary | 65 characters |
| Layers / heads / embedding width | 4 / 4 / 32 |
| Context length | 16 characters |
| Batch size | 256 windows |
| Optimizer / learning rate | AdamW / 0.0003 |
| Seed | 42 |
| Updates / training token positions | 10,000 / 40,960,000 |
| Evaluation | 20 random batches per split every 100 steps |
| Checkpoint interval | 1,000 steps |

### Prediction quality

![Training and validation cross-entropy over 10,000 updates](assets/loss_curve.png)

At step 10,000, training loss was **1.7202** and validation loss was **1.8924** nats per character. The validation estimate corresponds to a character-level perplexity of **6.64**. The gap widened during training, though validation loss continued to decline slowly.

### Training speed

![Training throughput on an RTX 5060 Laptop GPU](assets/throughput.png)

Later intervals typically processed around **240,000 characters/s**. The final interval reached **243,070 characters/s**. These measurements exclude evaluation and checkpoint writing at interval boundaries. Peak allocated memory excludes unused allocator reservations and non-PyTorch GPU allocations.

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

## Acknowledgments

Inspired by Andrej Karpathy's [Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) and [nanoGPT](https://github.com/karpathy/nanoGPT). The training text comes from [Tiny Shakespeare in char-rnn](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare).
