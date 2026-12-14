"""Testes completos de MoE Sparse Upcycling, Load-Balancing, Congelamento e Multi-Agent Debate."""

from __future__ import annotations

from pathlib import Path
import torch
from torch.utils.data import Dataset

from lloavece.agent.debate import MultiAgentDebate
from lloavece.agent.loop import CodingAgent
from lloavece.eval_code import CodeEvalTask, evaluate_model, evaluate_model_debate
from lloavece.model.config import LloaveceConfig
from lloavece.model.moe_upcycle import (
    expand_context_window,
    upcycle_checkpoint_to_moe,
    upcycle_dense_to_moe,
    verify_upcycle_identity,
)
from lloavece.model.transformer import LloaveceModel, MoEFeedForward
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.runtime.engine import LloaveceEngine
from lloavece.self_improve.challenges import extract_task_forbidden_names, is_contaminated
from lloavece.self_improve.sandbox import has_valid_python_blocks
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dpo import DPOConfig, DPOPairDataset, train_dpo
from lloavece.train.export import export_model
from lloavece.train.hardware import detect_gpu_profile
from lloavece.train.trainer import TrainConfig, find_latest_checkpoint, load_model_from_checkpoint, save_checkpoint, train_model


class _TinySeqDataset(Dataset):
    def __init__(self, vocab_size: int, seq_len: int = 16, n_items: int = 8) -> None:
        g = torch.Generator().manual_seed(123)
        self.data = torch.randint(0, vocab_size, (n_items, seq_len + 1), generator=g)

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.data[idx]
        return row[:-1], row[1:]


def _tiny_dense_config() -> LloaveceConfig:
    return LloaveceConfig(
        vocab_size=256,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=64,
    )


def test_sparse_upcycle_step0_exact_identity_and_param_counts(tmp_path: Path) -> None:
    torch.manual_seed(0)
    dense_cfg = _tiny_dense_config()
    dense_model = LloaveceModel(dense_cfg)
    dense_model.eval()

    moe_model = upcycle_dense_to_moe(
        dense_model,
        n_routed_experts=4,
        n_experts_per_tok=2,
        expert_hidden_dim=64,
        aux_loss_coef=0.01,
    )
    moe_model.eval()

    probe = torch.randint(0, dense_cfg.vocab_size, (2, 12))
    with torch.inference_mode():
        dense_logits, _, _ = dense_model(probe)
        moe_logits, _, _ = moe_model(probe)

    assert torch.allclose(dense_logits, moe_logits, atol=1e-5)
    assert verify_upcycle_identity(dense_model, moe_model) < 1e-5
    assert moe_model.count_parameters() > dense_model.count_parameters()
    assert dense_model.count_parameters() < moe_model.count_active_parameters() < moe_model.count_parameters()

    # Verifica conversão em disco (checkpoint atômico)
    dense_ckpt = tmp_path / "dense.pt"
    opt = torch.optim.AdamW(dense_model.parameters(), lr=1e-4)
    save_checkpoint(dense_ckpt, dense_model, opt, step=10, loss=1.5)
    moe_ckpt, stats = upcycle_checkpoint_to_moe(
        dense_ckpt,
        tmp_path / "init_moe.pt",
        n_routed_experts=4,
        n_experts_per_tok=2,
        expert_hidden_dim=64,
    )
    assert moe_ckpt.exists()
    assert stats["step0_max_logit_diff"] < 1e-5
    assert stats["moe_total_params"] == moe_model.count_parameters()
    assert stats["moe_active_params"] == moe_model.count_active_parameters()


def test_production_24l_moe_parameter_math() -> None:
    """Valida a contagem exata de parâmetros da arquitetura oficial 24L MoE (616.8M / 277.0M ativos)."""
    cfg = LloaveceConfig(
        vocab_size=16384,
        dim=768,
        n_layers=24,
        n_heads=12,
        n_kv_heads=4,
        hidden_dim=2048,
        max_seq_len=4096,
        use_moe=True,
        n_routed_experts=8,
        n_experts_per_tok=2,
        expert_hidden_dim=1024,
        use_shared_expert=True,
    )
    with torch.device("meta"):
        model = LloaveceModel(cfg)
    assert model.count_parameters() == 616_750_848
    assert model.count_active_parameters() == 277_012_224


def test_moe_aux_loss_and_gradients_with_and_without_checkpointing() -> None:
    for use_gc in (False, True):
        torch.manual_seed(7)
        dense_model = LloaveceModel(_tiny_dense_config())
        moe_model = upcycle_dense_to_moe(
            dense_model,
            n_routed_experts=4,
            n_experts_per_tok=2,
            expert_hidden_dim=64,
            aux_loss_coef=0.05,
        )
        moe_model.train()
        moe_model.gradient_checkpointing = use_gc

        x = torch.randint(0, 256, (2, 16))
        y = torch.randint(0, 256, (2, 16))
        _, loss, _ = moe_model(x, targets=y)
        assert loss is not None
        assert moe_model.last_aux_loss > 0.5
        loss.backward()

        for layer in moe_model.layers:
            assert isinstance(layer.ffn, MoEFeedForward)
            assert layer.ffn.router.weight.grad is not None
            assert layer.ffn.router.weight.grad.abs().sum().item() > 0.0
            # Pelo menos algum especialista roteado recebeu gradiente não-nulo em w_down já no passo 1
            down_grad_sum = sum(
                (e.w_down.weight.grad.abs().sum().item() if e.w_down.weight.grad is not None else 0.0)
                for e in layer.ffn.experts
            )
            assert down_grad_sum > 0.0


def test_freeze_non_moe_keeps_base_and_shared_expert_exact(tmp_path: Path) -> None:
    torch.manual_seed(11)
    dense_model = LloaveceModel(_tiny_dense_config())
    moe_model = upcycle_dense_to_moe(
        dense_model,
        n_routed_experts=4,
        n_experts_per_tok=2,
        expert_hidden_dim=64,
    )

    emb_before = moe_model.embed_tokens.weight.detach().clone()
    attn_before = moe_model.layers[0].attn.wq.weight.detach().clone()
    assert isinstance(moe_model.layers[0].ffn, MoEFeedForward)
    assert moe_model.layers[0].ffn.shared_expert is not None
    shared_before = moe_model.layers[0].ffn.shared_expert.w_down.weight.detach().clone()
    router_before = moe_model.layers[0].ffn.router.weight.detach().clone()

    ds = _TinySeqDataset(vocab_size=256, seq_len=16, n_items=8)
    train_model(
        moe_model,
        ds,
        TrainConfig(
            output_dir=str(tmp_path / "moe_warmup"),
            batch_size=2,
            grad_accum_steps=1,
            learning_rate=1e-2,
            min_lr=1e-3,
            warmup_steps=1,
            max_steps=4,
            save_every=4,
            log_every=2,
            dtype="fp32",
            gradient_checkpointing=False,
            freeze_non_moe=True,
        ),
    )

    assert torch.equal(moe_model.embed_tokens.weight, emb_before)
    assert torch.equal(moe_model.layers[0].attn.wq.weight, attn_before)
    assert torch.equal(moe_model.layers[0].ffn.shared_expert.w_down.weight, shared_before)
    assert not torch.equal(moe_model.layers[0].ffn.router.weight, router_before)
    expert_moved = any(
        e.w_down.weight.abs().sum().item() > 0.0 for e in moe_model.layers[0].ffn.experts
    )
    assert expert_moved


def test_moe_fp16_export_and_engine_inference(tmp_path: Path) -> None:
    tok = CodeTokenizer.train(
        ["def sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n"] * 10,
        vocab_size=320,
        min_frequency=1,
    )
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)

    cfg = LloaveceConfig(
        vocab_size=tok.vocab_size,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=128,
        use_moe=True,
        n_routed_experts=4,
        n_experts_per_tok=2,
        expert_hidden_dim=64,
        use_shared_expert=True,
    )
    model = LloaveceModel(cfg)
    ckpt_path = tmp_path / "moe.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    save_checkpoint(ckpt_path, model, opt, step=1, loss=1.0)

    export_dir = export_model(ckpt_path, tok_path, tmp_path / "exported_fp16", precision="fp16")
    engine = LloaveceEngine(export_dir, device="cpu")
    assert engine.config.use_moe is True

    msgs = [{"role": "user", "content": "def sum_even(nums):"}]
    single = engine.chat(msgs, max_new_tokens=8, temperature=0.0)
    streamed = "".join(engine.stream_chat(msgs, max_new_tokens=8, temperature=0.0))
    batched = engine.chat_batch(msgs, num_samples=3, max_new_tokens=8, temperature=0.5)

    assert isinstance(single, str)
    assert streamed == single
    assert len(batched) == 3


class _MockDebateEngine:
    """Engine determinístico para testar o fluxo Propositores -> Sandbox -> Crítico -> Refinador."""

    def __init__(self, refine_fixes_bug: bool = True) -> None:
        self.refine_fixes_bug = refine_fixes_bug
        self.critic_saw_traceback = False

    def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
        sys_msg = messages[0]["content"]
        user_msg = messages[-1]["content"]
        if "Adversarial QA" in sys_msg:
            return "```python\nassert sum_even([1, 2, 3, 4]) == 6\nassert sum_even([]) == 0\n```"
        if "Reviewer" in sys_msg:
            if "AssertionError" in user_msg:
                self.critic_saw_traceback = True
            return "- Bug: soma todos os elementos sem filtrar pares (`x % 2 == 0`)."
        # Propositor algorítmico determinístico (comete bug lógico intencional na Rodada 1)
        return "```python\ndef sum_even(nums):\n    return sum(nums)\n```"

    def chat_batch(self, messages: list[dict[str, str]], num_samples: int = 2, **kwargs) -> list[str]:
        sys_msg = messages[0]["content"]
        if "Refiner" in sys_msg:
            if self.refine_fixes_bug:
                return [
                    "```python\ndef sum_even(nums):\n    return sum(x for x in nums if x % 2 == 0)\n```",
                    "```python\ndef sum_even(nums):\n    return sum(nums)\n```",
                ][:num_samples]
            # Simula refinador quebrado para testar a garantia monotônica
            return ["```python\ndef sum_even(nums):\n    return ((((\n```"] * num_samples
        # Propositores defensivo / idiomático falhando na Rodada 1
        return [
            "```python\ndef sum_even(nums):\n    return len(nums)\n```",
            "```python\ndef sum_even(nums):\n    se len(nums) == 0: retornar 0\n```",
        ][:num_samples]


def test_multi_agent_debate_recovers_via_critic_and_sandbox() -> None:
    mock_eng = _MockDebateEngine(refine_fixes_bug=True)
    debate = MultiAgentDebate(mock_eng, max_rounds=2, refine_samples=2)

    prompt = "def sum_even(nums: list[int]) -> int:\n    \"\"\"Soma pares.\"\"\"\n"
    tests = "assert sum_even([1, 2, 3, 4]) == 6\nassert sum_even([]) == 0\n"
    res = debate.solve(task_prompt=prompt, tests=tests, code_prefix=prompt)

    assert res.passed is True
    assert res.syntax_error is False
    assert res.rounds_used == 2
    assert res.winning_role == "refiner"
    assert mock_eng.critic_saw_traceback is True
    assert res.dpo_pair is not None
    assert "x % 2 == 0" in res.dpo_pair["chosen"]

    # Testa modo aberto (sem testes fornecidos -> QA Adversário gera asserts)
    res_open = debate.solve(task_prompt=prompt, tests="", code_prefix=prompt)
    assert res_open.passed is True
    assert "assert sum_even" in res_open.tests_used

    # Testa evaluate_model_debate
    metrics = evaluate_model_debate(
        mock_eng,
        tasks=[CodeEvalTask(name="sum_even", prompt=prompt, tests=tests)],
        max_rounds=2,
        refine_samples=2,
    )
    assert metrics["passed"] == 1
    assert metrics["pass_at_1"] == 1.0


def test_multi_agent_debate_monotonic_never_regresses() -> None:
    mock_eng = _MockDebateEngine(refine_fixes_bug=False)
    debate = MultiAgentDebate(mock_eng, max_rounds=2, refine_samples=2)

    prompt = "def sum_even(nums: list[int]) -> int:\n    \"\"\"Soma pares.\"\"\"\n"
    tests = "assert sum_even([1, 2, 3, 4]) == 6\n"
    res = debate.solve(task_prompt=prompt, tests=tests, code_prefix=prompt)

    assert res.passed is False
    # Mantém candidato compilável da Rodada 1 em vez de aceitar o SyntaxError da Rodada 2
    assert res.syntax_error is False
    assert "return sum(nums)" in res.code or "return len(nums)" in res.code


def test_ptbr_pseudocode_filter_catches_retornar() -> None:
    assert has_valid_python_blocks("```python\ndef f(x):\n    retornar x + 1\n```") is False
    assert (
        has_valid_python_blocks(
            "Vamos retornar o dobro do número em Python:\n```python\ndef f(x):\n    return x * 2\n```"
        )
        is True
    )


def test_checkpoint_resume_prefers_newer_step_and_strips_final_optimizer(tmp_path: Path) -> None:
    cfg = _tiny_dense_config()
    model = LloaveceModel(cfg)
    ds = _TinySeqDataset(cfg.vocab_size)
    out_dir = tmp_path / "ckpt_phase"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)

    # Simula latest.pt travado em step=1 enquanto step_000003.pt avançou
    save_checkpoint(out_dir / "latest.pt", model, opt, step=1, loss=1.5)
    save_checkpoint(out_dir / "step_000003.pt", model, opt, step=3, loss=1.1)
    # Simula step_000004.pt corrompido (ex.: queda no meio do copy)
    (out_dir / "step_000004.pt").write_bytes(b"corrupted-bytes")

    resolved = find_latest_checkpoint(out_dir)
    assert resolved == out_dir / "step_000004.pt"

    final_path = train_model(
        model,
        ds,
        TrainConfig(
            output_dir=str(out_dir),
            batch_size=2,
            grad_accum_steps=1,
            max_steps=5,
            save_every=2,
            log_every=1,
            gradient_checkpointing=False,
        ),
        resume_from=out_dir / "latest.pt",
    )
    assert final_path == out_dir / "final.pt"
    assert final_path.exists()
    final_ckpt = torch.load(final_path, map_location="cpu", weights_only=False)
    assert final_ckpt["step"] == 5
    assert "optimizer_state" not in final_ckpt
    assert not (out_dir / "latest.pt").exists()
    assert not any(out_dir.glob("step_*.pt"))


def test_generate_prompts_batch_matches_single_greedy_for_dense_and_moe(tmp_path: Path) -> None:
    torch.manual_seed(7)
    dense = LloaveceModel(_tiny_dense_config())
    moe = upcycle_dense_to_moe(dense, n_routed_experts=4, n_experts_per_tok=2, expert_hidden_dim=64)
    # Perturba levemente pesos dos experts para garantir roteamento não-uniforme no MoE
    for layer in moe.layers:
        if isinstance(layer.ffn, MoEFeedForward):
            with torch.no_grad():
                layer.ffn.router.weight.add_(0.05 * torch.randn_like(layer.ffn.router.weight))
                layer.ffn.experts[0].w_down.weight.add_(0.02 * torch.randn_like(layer.ffn.experts[0].w_down.weight))

    prompts = [[5, 12, 33], [9, 17, 25, 41, 60, 72, 88, 99, 105]]
    for model in (dense, moe):
        model.eval()
        expected_a = model.generate(prompts[0], max_new_tokens=6, temperature=0.0, repetition_penalty=1.0)
        expected_b = model.generate(prompts[1], max_new_tokens=6, temperature=0.0, repetition_penalty=1.0)
        grouped = model.generate_prompts_batch(
            prompts,
            samples_per_prompt=2,
            max_new_tokens=6,
            temperature=0.0,
            repetition_penalty=1.0,
            pad_token_id=0,
        )
        assert len(grouped) == 2
        assert grouped[0] == [expected_a, expected_a]
        assert grouped[1] == [expected_b, expected_b]


def test_hardware_profile_selection_and_batched_eval(tmp_path: Path) -> None:
    p80 = detect_gpu_profile("auto", vram_gb_override=80.0, device_name_override="A100-80GB")
    p40 = detect_gpu_profile("auto", vram_gb_override=40.0, device_name_override="A100-40GB")
    pl4 = detect_gpu_profile("auto", vram_gb_override=22.5, device_name_override="L4")
    pcpu = detect_gpu_profile("auto", vram_gb_override=0.0, device_name_override="CPU")

    assert p80.name == "a100_80" and p80.gradient_checkpointing is False and p80.rft_batch_size == 8
    assert p80.rollout_prompt_batch == 8 and p80.eval_prompt_batch == 20
    assert p40.name == "a100_40" and p40.gradient_checkpointing is False and p40.rft_batch_size == 4
    assert pl4.name == "l4" and pl4.gradient_checkpointing is True and pl4.rft_batch_size == 4
    assert pcpu.name == "cpu" and pcpu.eval_prompt_batch == 1
    ptpu = detect_gpu_profile("tpu_v6e", vram_gb_override=32.0, device_name_override="Google Cloud TPU v6e-1")
    assert ptpu.name == "tpu_v6e" and ptpu.rft_batch_size == 12 and ptpu.eval_prompt_batch == 20 and ptpu.gradient_checkpointing is False

    tok = CodeTokenizer.train(["def f(x):\n    return x\n" * 6], vocab_size=300, min_frequency=1)
    tok_path = tmp_path / "tokenizer.json"
    tok.save(tok_path)
    cfg = LloaveceConfig(
        vocab_size=tok.vocab_size,
        dim=64,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=128,
        max_seq_len=128,
        use_moe=True,
        n_routed_experts=4,
        n_experts_per_tok=2,
        expert_hidden_dim=64,
    )
    model = LloaveceModel(cfg)
    ckpt = tmp_path / "moe.pt"
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    save_checkpoint(ckpt, model, opt, step=1, loss=1.0)
    exp = export_model(ckpt, tok_path, tmp_path / "moe_fp16", precision="fp16")
    eng = LloaveceEngine(exp, device="cpu")

    tasks = [
        CodeEvalTask(name="t1", prompt="def f(x):\n", tests="assert True"),
        CodeEvalTask(name="t2", prompt="def g(a, b):\n    \"\"\"doc\"\"\"\n", tests="assert False"),
    ]
    res1 = evaluate_model(eng, tasks=tasks, max_new_tokens=6, batch_size=1)
    res2 = evaluate_model(eng, tasks=tasks, max_new_tokens=6, batch_size=2)
    assert res1 == res2


def test_dpo_precompute_and_step_resume(tmp_path: Path) -> None:
    import json

    tok = CodeTokenizer.train(["def add(a, b): return a + b\n" * 4], vocab_size=300, min_frequency=1)
    dpo_file = tmp_path / "dpo.jsonl"
    pair = {
        "prompt": [{"role": "user", "content": "Write add(a, b)"}],
        "chosen": "```python\ndef add(a, b): return a + b\n```",
        "rejected": "```python\ndef add(a, b): return a - b\n```",
    }
    dpo_file.write_text("\n".join(json.dumps(pair) for _ in range(4)) + "\n", encoding="utf-8")
    ds = DPOPairDataset(dpo_file, tok, seq_len=64)

    cfg = LloaveceConfig(
        vocab_size=tok.vocab_size,
        dim=32,
        n_layers=2,
        n_heads=4,
        n_kv_heads=2,
        hidden_dim=64,
        max_seq_len=64,
        use_moe=True,
        n_routed_experts=4,
        n_experts_per_tok=2,
        expert_hidden_dim=32,
    )
    policy = LloaveceModel(cfg)
    ref = LloaveceModel(cfg)
    ref.load_state_dict(policy.state_dict())
    ref_before = ref.layers[0].attn.wq.weight.detach().clone()

    dpo_dir = tmp_path / "dpo_resume"
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-5)
    save_checkpoint(dpo_dir / "step_000001.pt", policy, opt, step=1, loss=0.5)

    final_ckpt = train_dpo(
        policy,
        ref,
        ds,
        DPOConfig(
            output_dir=str(dpo_dir),
            batch_size=2,
            grad_accum_steps=1,
            max_steps=3,
            save_every=1,
            log_every=1,
            gradient_checkpointing=False,
            precompute_ref_logprobs=True,
        ),
        resume_from=find_latest_checkpoint(dpo_dir),
    )
    assert final_ckpt == dpo_dir / "final.pt"
    loaded = torch.load(final_ckpt, map_location="cpu", weights_only=False)
    assert loaded["step"] == 3
    assert "optimizer_state" not in loaded
    assert torch.equal(ref_before, ref.layers[0].attn.wq.weight.detach())


def test_debate_primary_fastpass_never_underperforms_singleshot() -> None:
    class _PrimaryOnlyEngine:
        def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
            if messages[0]["content"] == CHAT_SYSTEM_PROMPT:
                return "```python\ndef add1(x):\n    return x + 1\n```"
            return "```python\ndef add1(x):\n    return x - 99\n```"

        def chat_batch(self, messages: list[dict[str, str]], num_samples: int = 2, **kwargs) -> list[str]:
            return ["```python\ndef add1(x):\n    return x - 99\n```"] * num_samples

    debate = MultiAgentDebate(_PrimaryOnlyEngine(), max_rounds=2, refine_samples=2)
    res = debate.solve(task_prompt="def add1(x: int) -> int:\n", tests="assert add1(2) == 3\n", code_prefix="def add1(x: int) -> int:\n")
    assert res.passed is True
    assert res.winning_role == "primary"
    assert res.rounds_used == 1
    assert res.candidates_tested == 1


def test_expand_context_window_and_humaneval_decontamination(tmp_path: Path) -> None:
    cfg = _tiny_dense_config()
    dense = LloaveceModel(cfg)
    moe = upcycle_dense_to_moe(dense, n_routed_experts=4, n_experts_per_tok=2, expert_hidden_dim=64)
    src_ckpt = tmp_path / "moe_2k.pt"
    opt = torch.optim.AdamW(moe.parameters(), lr=1e-4)
    save_checkpoint(src_ckpt, moe, opt, step=1, loss=1.0)

    out_8k = expand_context_window(src_ckpt, tmp_path / "moe_8k.pt", new_max_seq_len=256, new_rope_theta=500000.0)
    expanded = load_model_from_checkpoint(out_8k)
    assert expanded.config.max_seq_len == 256
    assert expanded.config.rope_theta == 500000.0
    assert expanded.count_parameters() == moe.count_parameters()

    long_probe = torch.randint(0, cfg.vocab_size, (1, 200))
    with torch.inference_mode():
        logits, _, _ = expanded(long_probe)
    assert logits.shape == (1, 200, cfg.vocab_size)

    he_task = CodeEvalTask(name="HumanEval/0:has_close_elements", prompt="def has_close_elements(numbers, threshold):\n", tests="check(has_close_elements)")
    forbidden = extract_task_forbidden_names([he_task])
    assert "has_close_elements" in forbidden
    assert is_contaminated("Write def has_close_elements(nums, t):", extra_forbidden=forbidden) is True


def test_coding_agent_traceback_recovery(tmp_path: Path) -> None:
    import json

    target_py = tmp_path / "calc.py"
    target_py.write_text("def double(n):\n    return n + 1\n", encoding="utf-8")

    class _MockAgentEngine:
        def __init__(self) -> None:
            self.turn = 0
            self.saw_recovery_hint = False

        def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
            self.turn += 1
            if self.turn == 1:
                args = json.dumps({"command": "python3 -c 'import calc; assert calc.double(3) == 6'"})
                return f'<|tool_call|>{{"name": "run_command", "arguments": {args}}}<|/tool_call|>'
            if self.turn == 2:
                last_tool = messages[-1]["content"]
                if "[Agent Check] Execution failed" in last_tool:
                    self.saw_recovery_hint = True
                args = json.dumps({"path": "calc.py", "target": "return n + 1", "replacement": "return n * 2"})
                return f'<|tool_call|>{{"name": "edit_file", "arguments": {args}}}<|/tool_call|>'
            if self.turn == 3:
                args = json.dumps({"command": "python3 -c 'import calc; assert calc.double(3) == 6'"})
                return f'<|tool_call|>{{"name": "run_command", "arguments": {args}}}<|/tool_call|>'
            return "Corrigido e validado com sucesso."

    eng = _MockAgentEngine()
    agent = CodingAgent(eng, workspace=tmp_path, auto_approve=True, max_turns=5)
    out = agent.run("Corrija double em calc.py")
    assert "Corrigido" in out
    assert eng.saw_recovery_hint is True
    assert "return n * 2" in target_py.read_text(encoding="utf-8")
