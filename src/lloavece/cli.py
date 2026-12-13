"""CLI oficial da Lloavece."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from lloavece.agent.debate import MultiAgentDebate
from lloavece.agent.loop import CodingAgent
from lloavece.eval_code import evaluate_model, evaluate_model_debate
from lloavece.model.config import LloaveceConfig
from lloavece.prompts import CHAT_SYSTEM_PROMPT
from lloavece.model.transformer import LloaveceModel
from lloavece.runtime.engine import LloaveceEngine
from lloavece.server.api import create_app
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import BinaryTokenDataset, SFTDataset, build_pretrain_bin, iter_code_texts
from lloavece.train.export import export_model
from lloavece.train.trainer import TrainConfig, load_model_from_checkpoint, train_model


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lloavece", description="Lloavece — IA local de programação feita do zero")
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. train-tokenizer
    p_tok = sub.add_parser("train-tokenizer", help="Treina o tokenizador Byte-Level BPE em código")
    p_tok.add_argument("--source", required=True, help="Diretório ou arquivo .jsonl de código")
    p_tok.add_argument("--out", default="models/tokenizer.json")
    p_tok.add_argument("--vocab-size", type=int, default=8192)
    p_tok.add_argument("--min-freq", type=int, default=2)

    # 2. prepare-data
    p_prep = sub.add_parser("prepare-data", help="Tokeniza código para binário memmap (.bin)")
    p_prep.add_argument("--source", required=True)
    p_prep.add_argument("--tokenizer", required=True)
    p_prep.add_argument("--out", default="data/pretrain.bin")
    p_prep.add_argument("--fim-rate", type=float, default=0.35)

    # 3. pretrain
    p_pre = sub.add_parser("pretrain", help="Pré-treina o Lloavece-Koder do zero")
    p_pre.add_argument("--data", required=True, help="Arquivo .bin gerado pelo prepare-data")
    p_pre.add_argument("--tokenizer", required=True)
    p_pre.add_argument("--out", default="checkpoints/pretrain")
    p_pre.add_argument("--steps", type=int, default=1000)
    p_pre.add_argument("--seq-len", type=int, default=2048, help="Comprimento de sequência no pré-treino")
    p_pre.add_argument("--batch-size", type=int, default=8)
    p_pre.add_argument("--grad-accum", type=int, default=4)
    p_pre.add_argument("--lr", type=float, default=3e-4)
    p_pre.add_argument("--resume", default=None)

    # 4. sft
    p_sft = sub.add_parser("sft", help="Fine-tuning para chat e uso de ferramentas")
    p_sft.add_argument("--data", required=True, help="Arquivo .jsonl de conversas")
    p_sft.add_argument("--tokenizer", required=True)
    p_sft.add_argument("--ckpt", required=True, help="Checkpoint pré-treinado")
    p_sft.add_argument("--out", default="checkpoints/sft")
    p_sft.add_argument("--steps", type=int, default=500)
    p_sft.add_argument("--batch-size", type=int, default=4)
    p_sft.add_argument("--lr", type=float, default=1e-4)

    # 5. export
    p_exp = sub.add_parser("export", help="Exporta modelo para inferência local (FP16, FP32 ou INT8)")
    p_exp.add_argument("--ckpt", required=True)
    p_exp.add_argument("--tokenizer", required=True)
    p_exp.add_argument("--out", default="models/Lloavece-Koder")
    p_exp.add_argument("--fp16", action="store_true", help="Exporta em FP16 (~327 MB sem perda de quantização)")
    p_exp.add_argument("--int8", action="store_true")

    # 6. chat
    p_chat = sub.add_parser("chat", help="Inicia chat interativo no terminal com a Lloavece")
    p_chat.add_argument("--model", required=True, help="Diretório do modelo exportado")

    # 7. agent
    p_agent = sub.add_parser("agent", help="Executa o agente de programação no workspace")
    p_agent.add_argument("--model", required=True)
    p_agent.add_argument("--workspace", default=".")
    p_agent.add_argument("--goal", required=True)
    p_agent.add_argument("--auto-approve", action="store_true")

    # 8. serve
    p_srv = sub.add_parser("serve", help="Sobe API local compatível com OpenAI")
    p_srv.add_argument("--model", required=True)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)

    # 9. eval
    p_eval = sub.add_parser("eval", help="Roda benchmarks (Lloavece-Eval, MBPP, HumanEval)")
    p_eval.add_argument("--model", required=True)
    p_eval.add_argument(
        "--benchmark",
        default="eval",
        choices=["eval", "mbpp", "humaneval", "all"],
        help="Suíte de avaliação",
    )
    p_eval.add_argument("--mbpp-limit", type=int, default=50)
    p_eval.add_argument("--humaneval-limit", type=int, default=164)
    p_eval.add_argument("--batch-size", type=int, default=10)
    p_eval.add_argument("--debate", action="store_true", help="Ativa Multi-Agent Debate ancorado em Sandbox")
    p_eval.add_argument("--rounds", type=int, default=2, help="Número máximo de rodadas de debate")

    # 10. debate
    p_deb = sub.add_parser("debate", help="Resolve uma tarefa de código via Multi-Agent Debate + Sandbox")
    p_deb.add_argument("--model", required=True)
    p_deb.add_argument("--goal", required=True, help="Descrição ou assinatura da tarefa Python")
    p_deb.add_argument("--tests", default="", help="Asserts Python opcionais para validação no Sandbox")
    p_deb.add_argument("--rounds", type=int, default=2, help="Número máximo de rodadas de debate")

    args = parser.parse_args(argv)

    if args.command == "train-tokenizer":
        tok = CodeTokenizer.train(
            iter_code_texts(args.source),
            vocab_size=args.vocab_size,
            min_frequency=args.min_freq,
        )
        tok.save(args.out)
        print(f"Tokenizador salvo em {args.out} (vocab_size={tok.vocab_size})")
        return 0

    if args.command == "prepare-data":
        tok = CodeTokenizer.load(args.tokenizer)
        total = build_pretrain_bin(args.source, tok, args.out, fim_rate=args.fim_rate)
        print(f"Dataset binário salvo em {args.out} ({total} tokens)")
        return 0

    if args.command == "pretrain":
        tok = CodeTokenizer.load(args.tokenizer)
        cfg = LloaveceConfig(vocab_size=tok.vocab_size)
        model = LloaveceModel(cfg)
        print(f"Modelo {cfg.model_name} criado com {model.count_parameters():,} parâmetros.")
        ds = BinaryTokenDataset(args.data, seq_len=min(args.seq_len, cfg.max_seq_len), vocab_size=tok.vocab_size)
        tcfg = TrainConfig(
            output_dir=args.out,
            batch_size=args.batch_size,
            grad_accum_steps=args.grad_accum,
            learning_rate=args.lr,
            max_steps=args.steps,
        )
        ckpt = train_model(model, ds, tcfg, resume_from=args.resume)
        print(f"Pré-treinamento concluído: {ckpt}")
        return 0

    if args.command == "sft":
        tok = CodeTokenizer.load(args.tokenizer)
        model = load_model_from_checkpoint(args.ckpt)
        ds = SFTDataset(args.data, tok, seq_len=model.config.max_seq_len)
        tcfg = TrainConfig(
            output_dir=args.out,
            batch_size=args.batch_size,
            grad_accum_steps=1,
            learning_rate=args.lr,
            max_steps=args.steps,
            warmup_steps=20,
        )
        ckpt = train_model(model, ds, tcfg)
        print(f"SFT concluído: {ckpt}")
        return 0

    if args.command == "export":
        precision = "fp16" if args.fp16 else "fp32"
        out = export_model(args.ckpt, args.tokenizer, args.out, quantize_int8=args.int8, precision=precision)
        print(f"Modelo exportado para {out}")
        return 0

    if args.command == "chat":
        engine = LloaveceEngine(args.model)
        history: list[dict[str, str]] = [
            {"role": "system", "content": CHAT_SYSTEM_PROMPT}
        ]
        print("Lloavece Chat (digite 'sair' para encerrar)")
        while True:
            user_input = input("\nVocê: ").strip()
            if user_input.lower() in {"sair", "exit", "quit"}:
                break
            history.append({"role": "user", "content": user_input})
            reply = engine.chat(history)
            history.append({"role": "assistant", "content": reply})
            print(f"\nLloavece: {reply}")
        return 0

    if args.command == "agent":
        engine = LloaveceEngine(args.model)
        agent = CodingAgent(engine, workspace=args.workspace, auto_approve=args.auto_approve)
        print(agent.run(args.goal))
        return 0

    if args.command == "serve":
        engine = LloaveceEngine(args.model)
        app = create_app(engine)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "eval":
        from lloavece.self_improve.challenges import load_humaneval_tasks, load_mbpp_eval_tasks

        engine = LloaveceEngine(args.model)
        suites: list[tuple[str, list | None]] = []
        if args.benchmark in ("eval", "all"):
            suites.append(("Lloavece-Eval", None))
        if args.benchmark in ("mbpp", "all"):
            suites.append((f"MBPP ({args.mbpp_limit})", load_mbpp_eval_tasks(limit=args.mbpp_limit)))
        if args.benchmark in ("humaneval", "all"):
            suites.append((f"HumanEval ({args.humaneval_limit})", load_humaneval_tasks(limit=args.humaneval_limit)))

        for label, tasks in suites:
            if args.debate:
                metrics = evaluate_model_debate(engine, tasks=tasks, max_rounds=args.rounds, refine_samples=2)
                print(
                    f"{label} (Multi-Agent Debate): passed={metrics['passed']}/{metrics['total']} "
                    f"| pass@1={metrics['pass_at_1']:.2%} | syntax_errors={metrics['syntax_errors']} "
                    f"| avg_rounds={metrics['avg_rounds']:.2f}"
                )
            else:
                metrics = evaluate_model(engine, tasks=tasks, batch_size=args.batch_size)
                print(
                    f"{label}: passed={metrics['passed']}/{metrics['total']} "
                    f"| pass@1={metrics['pass_at_1']:.2%} | syntax_errors={metrics['syntax_errors']}"
                )
        return 0

    if args.command == "debate":
        engine = LloaveceEngine(args.model)
        debate = MultiAgentDebate(engine, max_rounds=args.rounds)
        res = debate.solve(task_prompt=args.goal, tests=args.tests)
        print(
            f"[Lloavece Debate] winner={res.winning_role} | passed={res.passed} "
            f"| rounds={res.rounds_used} | tested={res.candidates_tested}\n"
        )
        print(res.code)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
