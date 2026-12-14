"""Motor de inferência local rápido para CPU (e GPU opcional) da Lloavece."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator

import torch

from lloavece.model.config import LloaveceConfig
from lloavece.model.transformer import LloaveceModel
from lloavece.tokenizer.bpe import CodeTokenizer
from lloavece.train.dataset import format_chat_messages
from lloavece.train.hardware import get_xla_device, is_xla_device


class LloaveceEngine:
    """Carrega um pacote exportado da Lloavece e executa inferência com KV-Cache."""

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "auto",
        num_threads: int | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.tokenizer = CodeTokenizer.load(self.model_dir / "tokenizer.json")
        self.config = LloaveceConfig.load(self.model_dir / "config.json")

        if device == "auto":
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
            else:
                xla_dev = get_xla_device()
                self.device = xla_dev if xla_dev is not None else torch.device("cpu")
        else:
            self.device = torch.device(device)

        if self.device.type == "cpu":
            threads = num_threads or max(1, (os.cpu_count() or 4) - 2)
            torch.set_num_threads(threads)
        elif self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.set_float32_matmul_precision("high")

        int8_path = self.model_dir / "model_int8.pt"
        fp16_path = self.model_dir / "weights_fp16.pt"
        weights_path = self.model_dir / "weights.pt"

        if fp16_path.exists():
            self.model = LloaveceModel(self.config)
            state = torch.load(fp16_path, map_location="cpu", weights_only=False)
            self.model.load_state_dict(state)
            if self.device.type == "cuda":
                self.model.half().to(self.device)
            elif is_xla_device(self.device):
                self.model.bfloat16().to(self.device)
            else:
                self.model.float().to(self.device)
        elif int8_path.exists() and self.device.type == "cpu":
            self.model = torch.load(int8_path, map_location="cpu", weights_only=False)
        elif weights_path.exists():
            self.model = LloaveceModel(self.config)
            state = torch.load(weights_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(state)
            self.model.to(self.device)
        else:
            raise FileNotFoundError(
                f"Nenhum arquivo de pesos encontrado em {self.model_dir} (esperado weights_fp16.pt, weights.pt ou model_int8.pt)"
            )

        self.model.eval()
        self.stop_ids = {self.tokenizer.eos_token_id}

    def stream_complete(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
    ) -> Iterator[str]:
        prompt_ids = self.tokenizer.encode(prompt, allow_special=True)
        generated: list[int] = []
        prev_len = 0
        for tid in self.model.stream_generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=self.stop_ids,
        ):
            generated.append(tid)
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            delta = text[prev_len:]
            if delta:
                prev_len = len(text)
                yield delta

    def complete(
        self,
        prompt: str,
        max_new_tokens: int = 256,
        temperature: float = 0.2,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
    ) -> str:
        prompt_ids = self.tokenizer.encode(prompt, allow_special=True)
        out_ids = self.model.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=self.stop_ids,
        )
        return self.tokenizer.decode(out_ids, skip_special_tokens=False)

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
    ) -> Iterator[str]:
        prompt_ids, _ = format_chat_messages(messages, self.tokenizer, add_generation_prompt=True)
        generated: list[int] = []
        prev_len = 0
        for tid in self.model.stream_generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=self.stop_ids,
        ):
            generated.append(tid)
            text = self.tokenizer.decode(generated, skip_special_tokens=False)
            delta = text[prev_len:]
            if delta:
                prev_len = len(text)
                yield delta

    def chat(
        self,
        messages: list[dict[str, str]],
        max_new_tokens: int = 512,
        temperature: float = 0.2,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
    ) -> str:
        prompt_ids, _ = format_chat_messages(messages, self.tokenizer, add_generation_prompt=True)
        out_ids = self.model.generate(
            prompt_ids=prompt_ids,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=self.stop_ids,
        )
        return self.tokenizer.decode(out_ids, skip_special_tokens=False)

    def chat_batch(
        self,
        messages: list[dict[str, str]],
        num_samples: int = 8,
        max_new_tokens: int = 384,
        temperature: float = 0.6,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
    ) -> list[str]:
        """Gera `num_samples` respostas em paralelo na GPU/CPU compartilhando o prefill."""
        prompt_ids, _ = format_chat_messages(messages, self.tokenizer, add_generation_prompt=True)
        batch_ids = self.model.generate_batch(
            prompt_ids=prompt_ids,
            num_samples=num_samples,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=self.stop_ids,
        )
        return [self.tokenizer.decode(ids, skip_special_tokens=False) for ids in batch_ids]

    def chat_prompts_batch(
        self,
        messages_list: list[list[dict[str, str]]],
        samples_per_prompt: int = 1,
        max_new_tokens: int = 384,
        temperature: float = 0.6,
        top_k: int = 40,
        top_p: float = 0.95,
        repetition_penalty: float = 1.12,
    ) -> list[list[str]]:
        """Gera respostas para múltiplos prompts distintos em paralelo na GPU."""
        if not messages_list:
            return []
        prompts_ids = [
            format_chat_messages(msgs, self.tokenizer, add_generation_prompt=True)[0]
            for msgs in messages_list
        ]
        grouped_ids = self.model.generate_prompts_batch(
            prompts_ids=prompts_ids,
            samples_per_prompt=samples_per_prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
            stop_token_ids=self.stop_ids,
            pad_token_id=self.tokenizer.pad_token_id,
        )
        return [
            [self.tokenizer.decode(ids, skip_special_tokens=False) for ids in sample_group]
            for sample_group in grouped_ids
        ]
