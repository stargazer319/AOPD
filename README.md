<div align="center">

# 🎓 Asymmetric On-Policy Distillation (AOPD)

### *Bridging Exploitation and Imitation at the Token Level*

[![arXiv](https://img.shields.io/badge/arXiv-2605.06387-b31b1b.svg?style=flat-square&logo=arxiv)](https://arxiv.org/abs/2605.06387)
[![License](https://img.shields.io/badge/License-Apache%202.0-blue.svg?style=flat-square)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.9%2B-green.svg?style=flat-square&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-orange.svg?style=flat-square&logo=pytorch)](https://pytorch.org/)
[![VERL](https://img.shields.io/badge/Built%20on-VERL-purple.svg?style=flat-square)](https://github.com/volcengine/verl)

**Nan Jia · Haojin Yang · Xing Ma · Jiesong Lian · Shuailiang Zhang · Weipeng Zhang · Ke Zeng · Xunliang Cai · Zequn Sun**

</div>

---

## 📖 Overview

Standard On-Policy Distillation (OPD) treats the token-level log-probability gap between teacher and student — $A_t = \log P_T(y_t) - \log P_S(y_t)$ — as a training signal and applies policy gradient uniformly across all tokens. This leads to three structural weaknesses: **high-variance updates** from unbounded negative advantages, **vanishing gradients** in zero-advantage regions, and **exploration bottlenecks** when corrective signals are insufficient.

**AOPD** addresses these failures by introducing a token-level asymmetry. Rather than applying a uniform strategy, it routes each token to one of two complementary objectives depending on the sign of its advantage:

- 🟢 **Exploitation** — For tokens with *positive* advantage ($A_t > 0$, where the teacher assigns higher probability than the student), standard RL reinforcement is applied to strengthen the student's confidence on these tokens.
- 🔴 **Imitation** — For tokens with *non-positive* advantage ($A_t \leq 0$), instead of applying a harmful negative policy gradient, AOPD substitutes a **truncated forward-KL loss** over the teacher's top-$K$ token support, providing a stable and informative corrective signal.

This asymmetric design eliminates the pathologies of indiscriminate reinforcement while ensuring the teacher's guidance is only injected where it is most needed.

<div align="center">
<img src="assets/overview.png" alt="AOPD Overview" width="85%">
<br>
<em>Figure 1: AOPD routes each token to either exploitation (RL reinforcement for positive-advantage tokens) or imitation (forward-KL guidance from the teacher for non-positive-advantage tokens).</em>
</div>

---

## ✨ Key Contributions

- 🔑 **Diagnosis of OPD failures**: Identifies three structural weaknesses in standard On-Policy Distillation — high-variance negative updates, vanishing gradients in zero-advantage regions, and exploration bottlenecks — and provides a principled fix for each.
- ⚖️ **Asymmetric token-level routing**: A simple criterion based on the sign of the token-level advantage $A_t = \log P_T - \log P_S$ to decide between RL reinforcement and teacher-guided KL minimization, with no additional hypernetwork or classifier required.
- 📐 **Truncated forward-KL over top-K support**: For non-positive-advantage tokens, distillation is applied only over the teacher's top-$K$ vocabulary, making the imitation loss both computationally efficient and resistant to teacher overconfidence.
- 🚀 **Strong empirical gains**: Average Pass@1 improvements of **+4.09** (strong init) and **+8.34** (weak init) over standard OPD on math reasoning benchmarks, with better capability retention in continual learning settings.
- 🧩 **Plug-and-Play**: Supports three modes (`aopd`, `opd`, `gkd`) with a single config flag on top of [VERL](https://github.com/volcengine/verl) + [vLLM](https://github.com/vllm-project/vllm), enabling easy ablation and multi-node scaling.

---

## 🛠️ Environment Setup

### Requirements

| Component | Version |
|-----------|---------|
| Python | ≥ 3.9 |
| CUDA | ≥ 12.0 |
| PyTorch | ≥ 2.0 |
| GPU (recommended) | 24 × A100-80G |

> **Hardware note**: Our experiments used 24 A100-80G GPUs — 16 for training the student model and 8 for serving the teacher model.

### Installation

```bash
# 1. Create and activate conda environment
conda create -n aopd python=3.10
conda activate aopd

# 2. Install PyTorch (adjust CUDA version as needed)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# 3. Install inference and distributed dependencies
pip install vllm ray

# 4. Install this project
pip install -e .
```

---

## 📦 Data Preparation

We use the following datasets across our experiments:

| Stage | Task | Dataset | Source |
|-------|------|---------|--------|
| Warmup (SFT) | General | OpenThoughts | [open-thoughts/open-thoughts](https://github.com/open-thoughts/open-thoughts) |
| Distillation | Math Reasoning | DeepMath | [zwhe99/DeepMath](https://github.com/zwhe99/DeepMath) |
| Distillation | Tool Use | ToolAlpaca | [tangqiaoyu/ToolAlpaca](https://github.com/tangqiaoyu/ToolAlpaca) |

All datasets should be pre-processed into `.parquet` format. See `scripts/` for data processing utilities.

---

## 🚀 Quick Start

### Step 1 — Warmup (SFT)

Before distillation, warm up the student with supervised fine-tuning on [OpenThoughts](https://github.com/open-thoughts/open-thoughts) using [LlamaFactory](https://github.com/hiyouga/LlamaFactory):

```bash
# Example with LlamaFactory
llamafactory-cli train path/to/sft_config.yaml
```

### Step 2 — Deploy the Teacher

Launch the teacher as a vLLM inference service. Configure `deploy_vllm.sh`:

```bash
# Set teacher model path and name
model_name_or_path=/path/to/Qwen3-32B
served_model_name=Qwen3-32B
```

Then start the server:

```bash
bash deploy_vllm.sh
```

Note the **server IP address** printed in the terminal — you will need it in the next step.

### Step 3 — Configure the Training Script

Select a launch script:

| Script | Task | Method |
|--------|------|--------|
| `qwen3_8b_aopd_distill.sh` | Math | **AOPD** ⭐ |
| `qwen3_8b_opd_distill.sh` | Math | OPD |
| `qwen3_8b_gkd_distill.sh` | Math | GKD |
| `tool_alpaca_aopd_distill.sh` | Tool Use | **AOPD** ⭐ |
| `tool_alpaca_opd_distill.sh` | Tool Use | OPD |
| `tool_alpaca_gkd_distill.sh` | Tool Use | GKD |

Open your chosen script and fill in the required variables:

```bash
# Teacher server addresses (from Step 2)
IP_POOL="['<teacher_ip_1>', '<teacher_ip_2>']"

# Warmed-up student checkpoint (from Step 1)
POLICY_MODEL_PATH=/path/to/student/checkpoint

# Dataset paths (processed .parquet files)
TRAIN_DATA=/path/to/train.parquet
VAL_DATA=/path/to/val.parquet

# Output directory
SAVE_DIR=/path/to/save/checkpoints
```

### Step 4 — Launch Distillation

Run on the **master node**:

```bash
bash qwen3_8b_aopd_distill.sh
```

For **multi-node training**, run the same script on all worker nodes — each node auto-detects its role via the `NODE_RANK` environment variable (default `0` for the head node):

```bash
# On worker nodes
NODE_RANK=1 MASTER_ADDR=<head_node_ip> bash qwen3_8b_aopd_distill.sh
```

---

## 📊 Evaluation

Evaluation is a two-step process: **inference first, then scoring**.

### Step 1 — Run Inference

Generate model outputs using the inference script:

```bash
bash scripts/infer/infer_general_auto.sh \
    /path/to/model/checkpoint \   # model_name_or_path
    /path/to/input.json \         # json_file (test dataset)
    /path/to/output_result.json \ # output_path
    16 \                          # rollout (number of samples per question)
    32768 \                       # max_new_tokens
    32768 \                       # max_model_len
    0.6 \                         # temperature
    0.95 \                        # top_p
    20                            # top_k
```

This produces a `.json` result file containing the model's generated responses.

### Step 2 — Score Results

Edit `scripts/eval/eval_benchmark.py` to set the paths and datasets, then run:

```python
# In eval_benchmark.py, configure:
RESULT_PATH = "/path/to/directory/containing/result/files"

MODEL_DICT = {
    "model_key": "your/model/path",   # key must match the result filename
}

DATASET_DICT = {
    "aime2024": 6,       # dataset name: number of splits
    "aime2025": 6,
    "hmmt_feb_2025": 1,
}

rollout = 16
```

The result files are expected to follow the naming convention:
```
{dataset}_{model_key}_len{max_token}_t0.6_r{rollout}_{split_idx}_result.json
```

Then run:

```bash
python scripts/eval/eval_benchmark.py
```

Evaluation results (Pass@1, Pass@4, Pass@8, Pass@16) are saved to `{RESULT_PATH}/eval_summary.json`.

Benchmarks supported: `aime2024`, `aime2025`, `hmmt_feb_2025`, `math500`, `gsm8k`.

---

## 🏗️ Repository Structure

```
AOPD/
├── verl/
│   ├── trainer/
│   │   ├── main_ppo.py              # Training entry point
│   │   └── config/
│   │       └── ppo_trainer.yaml     # Main config (distill params here)
│   └── workers/
│       ├── actor/
│       │   ├── dp_actor.py          # FSDP actor + AOPD loss (compute_gkd_loss)
│       │   └── megatron_actor.py    # Megatron TP actor + AOPD loss
│       └── teacher/
│           └── vllm_teacher.py      # Teacher vLLM server interface
├── scripts/
│   └── eval/
│       └── eval_benchmark.py        # Evaluation script
├── qwen3_8b_aopd_distill.sh         # 🚀 Main AOPD launch script (Math)
├── tool_alpaca_aopd_distill.sh      # 🚀 Main AOPD launch script (Tool Use)
└── deploy_vllm.sh                   # Teacher deployment script
```

---

## 🙏 Acknowledgements

We sincerely thank the following open-source projects that made this work possible:

| Project | Role |
|---------|------|
| [VERL](https://github.com/volcengine/verl) | RL training framework this codebase is built upon |
| [vLLM](https://github.com/vllm-project/vllm) | High-throughput inference engine for teacher serving and student rollout |
| [LlamaFactory](https://github.com/hiyouga/LlamaFactory) | SFT warmup training |
| [OpenThoughts](https://github.com/open-thoughts/open-thoughts) | Warmup dataset |
| [DeepMath](https://github.com/zwhe99/DeepMath) | Math reasoning training dataset |
| [ToolAlpaca](https://github.com/tangqiaoyu/ToolAlpaca) | Tool-use training dataset |

---

## 📄 Citation

If you find this work useful, please consider citing our paper:

```bibtex
@misc{jia2026asymmetriconpolicydistillationbridging,
      title={Asymmetric On-Policy Distillation: Bridging Exploitation and Imitation at the Token Level},
      author={Nan Jia and Haojin Yang and Xing Ma and Jiesong Lian and Shuailiang Zhang
              and Weipeng Zhang and Ke Zeng and Xunliang Cai and Zequn Sun},
      year={2026},
      eprint={2605.06387},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2605.06387},
}
```

---

<div align="center">
<sub>Built with ❤️ | Apache 2.0 License</sub>
</div>
