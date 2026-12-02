# KL for a KL: On-Policy Distillation with Control Variate Baseline

**Accepted to NeurIPS 2026.**

[Project page](https://holi-lab.github.io/vOPD/) · [Paper](https://arxiv.org/abs/2605.07865) · [Citation](#citation)

## Motivation

On-policy distillation (OPD) trains a student on its own samples with a dense, token-level signal from a teacher: the reward for each sampled token is the teacher–student log-probability gap. It is usually optimized as policy-gradient RL with a single sampled token per position, so the gradient has high variance. The variance is worst at high-mismatch tokens, where the student is confident but the teacher is not.

Existing fixes compute the KL over the full vocabulary, which is stable but backpropagates through every vocabulary entry, or over the student's top-k tokens, which is cheaper but biases the gradient.

## Method

RL reduces variance by subtracting a baseline from the reward, canonically the value function. In OPD the value function has a closed form: the per-token **negative reverse KL** between student and teacher, already available from the forward pass.

**vOPD** subtracts this value as a detached baseline:

- **Unbiased.** The baseline does not depend on the sampled token, so the expected gradient equals that of OPD.
- **Lightweight.** No critic, no extra rollouts, and no extra backward pass.
- **Top-k baseline.** Approximating only the baseline on the student's top-k tokens keeps the gradient unbiased for any k.

Across seven teacher–student pairs, vOPD improves over OPD by up to +3.6 points in math average and matches full-vocabulary OPD at up to 57.7% lower time per step. See the [project page](https://holi-lab.github.io/vOPD/) for results.

## Setup

```bash
conda env create -f environment.yml
conda activate opd
pip install flash-attn==2.8.3 --no-build-isolation
```

or

```bash
bash install.sh
```

## Training

Run from the repository root after installation. This example trains Qwen3-1.7B-Base with Qwen3-1.7B as teacher on the English DAPO subset, using one GPU:

```bash
CUDA_VISIBLE_DEVICES=0 accelerate launch \
  --config_file configs/accelerate.yaml \
  --num_processes 1 \
  --module src.opd_train \
  training_config=configs/training/vopd-topk.yaml \
  dataset_name=dapo14k \
  model_name_or_path=Qwen/Qwen3-1.7B-Base \
  teacher_model_name_or_path=Qwen/Qwen3-1.7B \
  report_to=none
```

The YAML presets inherit shared settings from [default.yaml](configs/training/default.yaml), and command-line `key=value` arguments override them. By default, prompts use the chat template with thinking disabled, the learning rate is constant, and only the final LoRA adapter is saved to the run directory.

| Method | Training config | Settings |
| --- | --- | --- |
| vOPD, full-vocabulary baseline | [vopd.yaml](configs/training/vopd.yaml) | `use_baseline=true`, `kl_top_k=0` |
| vOPD, top-k baseline | [vopd-topk.yaml](configs/training/vopd-topk.yaml) | `use_baseline=true`, `kl_top_k=20` (paper's main setting) |
| Vanilla OPD | [sample-opd.yaml](configs/training/sample-opd.yaml) | `use_baseline=false` |
| Full-vocabulary OPD | [full-opd.yaml](configs/training/full-opd.yaml) | `distill_mode=gkd_rkl` |
| Top-k OPD | [full-opd.yaml](configs/training/full-opd.yaml) | Add `opd_top_k=20` |

`kl_top_k` controls vOPD's detached baseline; `opd_top_k` restricts the OPD loss itself. Generation sampling uses the separate `top_k` setting.

## Citation

```bibtex
@article{oh2026kl,
  title={KL for a KL: On-Policy Distillation with Control Variate Baseline},
  author={Oh, Minjae and Song, Sangjun and Choi, Gyubin and Choi, Yunho and Jo, Yohan},
  journal={arXiv preprint arXiv:2605.07865},
  year={2026}
}
```
