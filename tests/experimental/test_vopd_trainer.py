# Copyright 2020-2026 The HuggingFace Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import pytest
import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import is_peft_available

from trl.experimental.vopd import VOPDConfig, VOPDTrainer
from trl.experimental.vopd.vopd_trainer import _chunked_vopd_loss

from ..testing_utils import require_peft, require_torch_accelerator, require_vllm


if is_peft_available():
    from peft import LoraConfig


@require_peft
def test_vopd_lora_dropout(tmp_path):
    args = VOPDConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, report_to="none")
    trainer = VOPDTrainer(
        model="trl-internal-testing/tiny-Qwen3ForCausalLM",
        teacher_model="trl-internal-testing/tiny-Qwen3ForCausalLM",
        args=args,
        train_dataset=Dataset.from_dict({"prompt": ["a b", "b c"]}),
        peft_config=LoraConfig(
            r=4,
            lora_alpha=8,
            lora_dropout=0.05,
            target_modules=["q_proj", "v_proj"],
            init_lora_weights=False,
        ),
    )
    dropout_modules = [module for module in trainer.model.modules() if isinstance(module, torch.nn.Dropout)]
    assert dropout_modules
    assert all(module.p == 0.0 for module in dropout_modules)

    # Nonzero LoRA weights make active dropout affect the loss even before the first optimizer step.
    trainer.model.train()
    inputs = {
        "prompt_ids": torch.tensor([[3, 4], [4, 5]]),
        "prompt_mask": torch.ones(2, 2, dtype=torch.long),
        "completion_ids": torch.tensor([[5, 6, 1], [3, 1, 0]]),
        "completion_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
    }
    torch.manual_seed(1)
    first_loss = trainer.compute_loss(trainer.model, inputs).detach()
    torch.manual_seed(2)
    second_loss = trainer.compute_loss(trainer.model, inputs).detach()
    torch.testing.assert_close(first_loss, second_loss, rtol=0, atol=0)


@pytest.mark.parametrize("top_k", [0, 1, 3, 7, 100])
@pytest.mark.parametrize("temperature", [0.7, 1.0])
@pytest.mark.parametrize(
    "kind,alpha",
    [("reverse_kl", 1), ("forward_kl", 0), ("js_divergence", 0.5)]
    + [("alpha_divergence", a) for a in (0, 0.3, 0.5, 1)],
)
def test_vopd_gradient_matches_exact_action_expectation(top_k, temperature, kind, alpha):
    # Enumerate every action at one fixed context. Its probability-weighted vOPD
    # gradient must equal the exact divergence gradient, for ANY detached baseline.
    torch.manual_seed(4)
    vocab = 7
    student = torch.randn(1, 1, vocab, requires_grad=True)
    teacher = torch.randn(1, 1, vocab, requires_grad=True)
    weights = torch.eye(vocab, requires_grad=True)
    teacher_weights = torch.eye(vocab, requires_grad=True)
    probabilities = (student.detach() / temperature).softmax(-1).reshape(-1)
    expected_gradient = torch.zeros_like(student)
    for action in range(vocab):
        loss, _, _ = _chunked_vopd_loss(
            student,
            teacher,
            weights,
            teacher_weights,
            torch.ones(1, 1),
            1,
            completion_ids=torch.tensor([[action]]),
            vopd_top_k=top_k,
            temperature=temperature,
            f_divergence_type=kind,
            f_alpha_divergence_coef=alpha,
        )
        grad = torch.autograd.grad(loss, student, retain_graph=True)[0]
        expected_gradient += probabilities[action] * grad
    p = (student / temperature).log_softmax(-1)
    q = (teacher.detach() / temperature).log_softmax(-1)
    if kind == "js_divergence":
        m = ((p.exp() + q.exp()) / 2).log()
        exact = 0.5 * (p.exp() * (p - m) + q.exp() * (q - m)).sum()
    elif alpha == 1:
        exact = (p.exp() * (p - q)).sum()
    elif alpha == 0:
        exact = (q.exp() * (q - p)).sum()
    else:
        exact = (1 - (p.exp() ** alpha * q.exp() ** (1 - alpha)).sum()) / (alpha * (1 - alpha))
    torch.testing.assert_close(expected_gradient, torch.autograd.grad(exact, student)[0], atol=2e-6, rtol=2e-5)
    loss.backward()
    assert teacher.grad is None and teacher_weights.grad is None


@pytest.mark.parametrize("top_k", [0, 1, 3, 7, 100])
@pytest.mark.parametrize("all_masked", [False, True])
@pytest.mark.parametrize("kind", ["reverse_kl", "forward_kl", "js_divergence", "alpha_divergence"])
def test_vopd_chunk_mask_and_reference(top_k, all_masked, kind):
    torch.manual_seed(10)
    student = torch.randn(2, 4, 7, requires_grad=True)
    teacher = torch.randn(2, 4, 7, requires_grad=True)
    ids = torch.randint(7, (2, 4))
    mask = torch.zeros(2, 4) if all_masked else torch.tensor([[1, 0, 1, 1], [0, 1, 0, 1]])
    loss, _, n_valid = _chunked_vopd_loss(
        student,
        teacher,
        torch.eye(7),
        torch.eye(7),
        mask,
        3,
        num_items_in_batch=None if all_masked else 10,
        f_divergence_type=kind,
        f_alpha_divergence_coef=0.3,
        temperature=0.7,
        completion_ids=ids,
        vopd_top_k=top_k,
    )
    p = (student / 0.7).log_softmax(-1)
    q = (teacher / 0.7).log_softmax(-1)
    p_sample = p.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    q_sample = q.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    if top_k:
        support = student.topk(min(top_k, 7), -1).indices
        p_base = p.gather(-1, support).log_softmax(-1)
        q_base = q.gather(-1, support).log_softmax(-1)
    else:
        p_base, q_base = p, q

    def derivative(log_p, log_q):
        ratio = log_q.exp() / log_p.exp()
        if kind == "reverse_kl":
            return log_p - log_q
        if kind == "forward_kl":
            return -ratio
        if kind == "js_divergence":
            return 0.5 * (2 / (1 + ratio)).log()
        return -(ratio**0.7) / 0.7

    baseline = (p_base.exp() * derivative(p_base, q_base)).sum(-1)
    centered = derivative(p_sample, q_sample) - baseline
    expected = (centered.detach() * p_sample * mask).sum() / (1 if all_masked else 10)
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(torch.autograd.grad(loss, student)[0], torch.autograd.grad(expected, student)[0])
    assert n_valid == mask.sum()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("kind", ["reverse_kl", "forward_kl", "alpha_divergence", "js_divergence"])
def test_vopd_extreme_ratios(kind, dtype):
    # A finite per-token loss can still overflow the reduction, the gradient norm, or the LM head backward.
    student = torch.tensor([[[0.0, -500.0]] * 64], dtype=dtype, requires_grad=True)
    teacher = student.detach().flip(-1)
    weight = torch.eye(2, requires_grad=True)
    loss, _, _ = _chunked_vopd_loss(
        student,
        teacher,
        weight,
        torch.eye(2),
        torch.ones(1, 64),
        chunk_size=17,
        completion_ids=torch.ones(1, 64, dtype=torch.long),
        f_divergence_type=kind,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(student.grad.float().norm())
    assert torch.isfinite(weight.grad.norm())
    assert (student.grad[..., 1] < 0).all()
    assert weight.grad[1, 1] > 0


@pytest.mark.parametrize("kind", ["reverse_kl", "forward_kl", "js_divergence", "alpha_divergence"])
def test_vopd_ignored_padding(kind):
    student = torch.tensor([[[float("nan"), 0.0], [0.0, -10000.0]]], requires_grad=True)
    weight = torch.eye(2, requires_grad=True)
    loss, entropy, count = _chunked_vopd_loss(
        student,
        student.detach().flip(-1),
        weight,
        torch.eye(2),
        torch.zeros(1, 2),
        chunk_size=2,
        completion_ids=torch.tensor([[-100, 1]]),
        f_divergence_type=kind,
        num_items_in_batch=torch.tensor(0),
    )
    assert loss == entropy == count == 0
    loss.backward()
    assert student.grad.count_nonzero() == weight.grad.count_nonzero() == 0


@pytest.mark.parametrize("kind,alpha", [("forward_kl", 1e-9), ("reverse_kl", 1 - 1e-9)])
@pytest.mark.parametrize("top_k", [0, 2])
def test_vopd_alpha_near_endpoints(kind, alpha, top_k):
    student = torch.tensor([[[0.0, -1.0, -2.0]]], requires_grad=True)
    args = (student, student.detach().flip(-1), torch.eye(3), torch.eye(3), torch.ones(1, 1), 1, torch.tensor([[2]]))
    endpoint, _, _ = _chunked_vopd_loss(*args, vopd_top_k=top_k, f_divergence_type=kind)
    loss, _, _ = _chunked_vopd_loss(
        *args, vopd_top_k=top_k, f_divergence_type="alpha_divergence", f_alpha_divergence_coef=alpha
    )
    torch.testing.assert_close(loss, endpoint)
    torch.testing.assert_close(torch.autograd.grad(loss, student)[0], torch.autograd.grad(endpoint, student)[0])


@pytest.mark.parametrize("kind", ["forward_kl", "alpha_divergence"])
def test_vopd_fp16_discarded_sequence_does_not_rescale_batch(kind):
    student = torch.tensor([[[0.0, -1.0]], [[0.0, -200.0]]], dtype=torch.float16, requires_grad=True)
    teacher = student.detach().flip(-1)
    sampled = student.detach().float().log_softmax(-1)[..., 1] - torch.tensor([[2.0], [4.0]]).log()
    loss, _, _ = _chunked_vopd_loss(
        student,
        teacher,
        torch.eye(2),
        torch.eye(2),
        torch.ones(2, 1),
        1,
        torch.ones(2, 1, dtype=torch.long),
        f_divergence_type=kind,
        sampling_per_token_logps=sampled,
    )
    # The retained sequence has weight 2 and the normalizer is 2. The discarded outlier contributes nothing.
    reference, _, _ = _chunked_vopd_loss(
        student[:1].float(),
        teacher[:1].float(),
        torch.eye(2),
        torch.eye(2),
        torch.ones(1, 1),
        1,
        torch.tensor([[1]]),
        f_divergence_type=kind,
    )
    torch.testing.assert_close(loss, reference)
    torch.testing.assert_close(torch.autograd.grad(loss, student)[0], torch.autograd.grad(reference, student)[0])


@pytest.mark.parametrize("ratios", [[1.0, 1.0, 1.0], [2.0, 4.0, 1.0]])
def test_vopd_importance_sampling(ratios):
    torch.manual_seed(10)
    student = torch.randn(3, 4, 7, requires_grad=True)
    teacher = torch.randn(3, 4, 7, requires_grad=True)
    ids = torch.randint(7, (3, 4))
    mask = torch.tensor([[1, 0, 1, 1], [0, 1, 0, 1], [0, 0, 0, 0]])
    p, q = student.log_softmax(-1), teacher.log_softmax(-1)
    p_sample = p.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    q_sample = q.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    ratios = torch.tensor(ratios).unsqueeze(1)
    sampling_logps = p_sample.detach() - ratios.log() / mask.sum(-1, keepdim=True).clamp(min=1)
    sampling_logps[mask == 0] = float("nan")
    sampling_logps.requires_grad_()
    loss, _, n_valid = _chunked_vopd_loss(
        student,
        teacher,
        torch.eye(7),
        torch.eye(7),
        mask,
        chunk_size=2,  # The first sequence spans multiple chunks after packing the valid tokens.
        num_items_in_batch=10,
        completion_ids=ids,
        sampling_per_token_logps=sampling_logps,
    )
    baseline = (p.exp() * (p - q)).sum(-1)
    weights = ratios.masked_fill(ratios > 3.0, 0.0)
    expected = ((p_sample - q_sample - baseline).detach() * p_sample * mask * weights).sum() / 10
    torch.testing.assert_close(loss, expected)
    actual_grad, sampling_grad, teacher_grad = torch.autograd.grad(
        loss, (student, sampling_logps, teacher), allow_unused=True
    )
    torch.testing.assert_close(actual_grad, torch.autograd.grad(expected, student)[0])
    assert sampling_grad is None and teacher_grad is None
    assert n_valid == mask.sum()


@require_vllm
@require_torch_accelerator
def test_vopd_train_vllm(tmp_path):
    trainer = VOPDTrainer(
        model="Qwen/Qwen3-0.6B",  # tiny models are too small for vLLM
        teacher_model="Qwen/Qwen3-0.6B",
        args=VOPDConfig(
            output_dir=str(tmp_path),
            use_vllm=True,
            max_steps=2,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=2,
            max_completion_length=8,
            report_to="none",
            save_strategy="no",
        ),
        train_dataset=Dataset.from_dict({"prompt": ["What is 2 + 2?", "What is 3 * 4?"]}),
    )
    trainer.train()
    assert trainer.state.global_step == 2
    assert torch.isfinite(torch.tensor(trainer.state.log_history[-1]["train_loss"]))


@pytest.mark.parametrize("top_k,kind", [(0, "reverse_kl"), (3, "reverse_kl"), (3, "alpha_divergence")])
@pytest.mark.parametrize("gradient_accumulation_steps", [1, 2])
def test_vopd_real_trainer_step(tmp_path, top_k, kind, gradient_accumulation_steps):
    torch.manual_seed(5)
    model_id = "trl-internal-testing/tiny-Qwen3ForCausalLM"
    student = AutoModelForCausalLM.from_pretrained(model_id)
    teacher = AutoModelForCausalLM.from_pretrained(model_id)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    with torch.no_grad():
        teacher.get_output_embeddings().weight.add_(0.01 * torch.randn_like(teacher.get_output_embeddings().weight))
    teacher_before = {k: v.detach().clone() for k, v in teacher.named_parameters()}
    student_before = student.get_output_embeddings().weight.detach().clone()
    args = VOPDConfig(
        output_dir=str(tmp_path),
        use_cpu=True,
        bf16=False,
        report_to="none",
        vopd_top_k=top_k,
        f_divergence_type=kind,
        f_alpha_divergence_coef=0.3,
        max_steps=1,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_completion_length=3,
        save_strategy="no",
        logging_steps=1,
    )
    trainer = VOPDTrainer(
        model=student,
        teacher_model=teacher,
        args=args,
        processing_class=tokenizer,
        train_dataset=Dataset.from_dict({"prompt": ["a b", "b c", "c d", "d e"]}),
    )
    # Exercise the causal completion alignment and tool mask against a full model forward.
    inputs = {
        "prompt_ids": torch.tensor([[3, 4], [4, 5]]),
        "prompt_mask": torch.ones(2, 2, dtype=torch.long),
        "completion_ids": torch.tensor([[5, 6, 1], [3, 1, 0]]),
        "completion_mask": torch.tensor([[1, 1, 1], [1, 1, 0]]),
        "tool_mask": torch.tensor([[1, 0, 1], [1, 1, 0]]),
    }
    student.eval()
    loss = trainer.compute_loss(student, inputs)
    ids = torch.cat([inputs["prompt_ids"], inputs["completion_ids"]], -1)
    attention = torch.cat([inputs["prompt_mask"], inputs["completion_mask"]], -1)
    p = student(ids, attention_mask=attention).logits[:, 1:-1].float().log_softmax(-1)
    with torch.no_grad():
        q = teacher(ids, attention_mask=attention).logits[:, 1:-1].float().log_softmax(-1)
        sp, tq = p, q
        if top_k:
            support = p.topk(top_k, -1).indices
            sp, tq = p.gather(-1, support).log_softmax(-1), q.gather(-1, support).log_softmax(-1)
        if kind == "alpha_divergence":
            baseline = -(sp.exp() ** 0.3 * tq.exp() ** 0.7).sum(-1) / 0.7
        else:
            baseline = (sp.exp() * (sp - tq)).sum(-1)
    p_action = p.gather(-1, inputs["completion_ids"].unsqueeze(-1)).squeeze(-1)
    q_action = q.gather(-1, inputs["completion_ids"].unsqueeze(-1)).squeeze(-1)
    mask = inputs["completion_mask"] * inputs["tool_mask"]
    derivative = -(0.7 * (q_action - p_action)).exp() / 0.7 if kind == "alpha_divergence" else p_action - q_action
    reference = ((derivative - baseline).detach() * p_action * mask).sum() / mask.sum()
    torch.testing.assert_close(loss, reference, atol=1e-6, rtol=1e-4)
    sampling_logps = p_action.detach() - torch.tensor(2.0).log() / mask.sum(-1, keepdim=True)
    corrected_loss = trainer.compute_loss(student, {**inputs, "sampling_per_token_logps": sampling_logps})
    torch.testing.assert_close(corrected_loss, 2 * reference, atol=1e-6, rtol=1e-4)
    trainer.train()
    assert trainer.state.global_step == 1
    assert not torch.equal(student_before, student.get_output_embeddings().weight)
    for name, parameter in teacher.named_parameters():
        assert parameter.grad is None
        torch.testing.assert_close(parameter, teacher_before[name])
    assert any("entropy" in entry for entry in trainer.state.log_history)
    trainer.save_model(str(tmp_path / "saved"))
    restored = AutoModelForCausalLM.from_pretrained(tmp_path / "saved")
    torch.testing.assert_close(restored.get_output_embeddings().weight, student.get_output_embeddings().weight)


@pytest.mark.parametrize(
    "override",
    [{"temperature": value} for value in (0, float("inf"), float("nan"))]
    + [{"vopd_top_k": -1}, {"vopd_top_k": 1.5}, {"f_divergence_type": "unknown"}]
    + [{"f_divergence_type": "alpha_divergence", "f_alpha_divergence_coef": a} for a in (-0.1, 1.1, float("nan"))],
)
def test_vopd_rejects_invalid_config(tmp_path, override):
    with pytest.raises(ValueError):
        VOPDConfig(output_dir=str(tmp_path), use_cpu=True, bf16=False, **override)


@pytest.mark.parametrize("top_k", [0, 3])
def test_vopd_projection_matches_full_logits(top_k):
    torch.manual_seed(2)
    student = torch.randn(2, 4, 3, requires_grad=True)
    teacher = torch.randn(2, 4, 5, requires_grad=True)
    student_weight = torch.randn(7, 3, requires_grad=True)
    teacher_weight = torch.randn(7, 5, requires_grad=True)
    student_bias = torch.randn(7, requires_grad=True)
    teacher_bias = torch.randn(7, requires_grad=True)
    # Token 6 is outside the student's top-3 support; its log probability still uses the full vocabulary.
    with torch.no_grad():
        student_bias[6] = -20
    ids = torch.full((2, 4), 6)
    mask = torch.tensor([[1, 0, 1, 1], [0, 1, 0, 1]])
    loss, entropy, n_valid = _chunked_vopd_loss(
        student,
        teacher,
        student_weight,
        teacher_weight,
        mask,
        chunk_size=3,
        num_items_in_batch=torch.tensor(10),
        student_lm_head_bias=student_bias,
        teacher_lm_head_bias=teacher_bias,
        student_logit_scale=1.3,
        teacher_logit_scale=0.8,
        student_final_logit_softcapping=4.0,
        teacher_final_logit_softcapping=3.0,
        temperature=0.7,
        completion_ids=ids,
        vopd_top_k=top_k,
    )
    p_logits = 4.0 * torch.tanh((student @ student_weight.T + student_bias) * 1.3 / 4.0) / 0.7
    q_logits = 3.0 * torch.tanh((teacher @ teacher_weight.T + teacher_bias) * 0.8 / 3.0) / 0.7
    p, q = p_logits.log_softmax(-1), q_logits.log_softmax(-1)
    p_sample = p.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    q_sample = q.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    if top_k:
        support = p_logits.topk(top_k, -1).indices
        assert not (support == 6).any()
        p_base = p.gather(-1, support).log_softmax(-1)
        q_base = q.gather(-1, support).log_softmax(-1)
    else:
        p_base, q_base = p, q
    kl = (p_base.exp() * (p_base - q_base)).sum(-1)
    expected = ((p_sample - q_sample - kl).detach() * p_sample * mask).sum() / 10
    torch.testing.assert_close(loss, expected)
    torch.testing.assert_close(entropy, (-(p.exp() * p).sum(-1) * mask).sum())
    assert n_valid == mask.sum()
    parameters = (student, student_weight, student_bias)
    actual_grads = torch.autograd.grad(loss, parameters, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, parameters)
    for actual, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual, expected_grad)
    loss.backward()
    assert teacher.grad is None and teacher_weight.grad is None and teacher_bias.grad is None
