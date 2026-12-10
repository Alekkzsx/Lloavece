"""Configuração da arquitetura única Lloavece-Koder."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path


@dataclass
class LloaveceConfig:
    """Hiperparâmetros do modelo Lloavece-Koder."""

    model_name: str = "Lloavece-Koder"
    vocab_size: int = 16384
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    hidden_dim: int = 2048
    max_seq_len: int = 4096
    rope_theta: float = 100000.0
    norm_eps: float = 1e-5
    dropout: float = 0.0
    tie_word_embeddings: bool = True
    use_qk_norm: bool = True
    # Configuração nativa de Mixture-of-Experts (use_moe=False mantém 100% compatibilidade densa)
    use_moe: bool = False
    n_routed_experts: int = 8
    n_experts_per_tok: int = 2
    expert_hidden_dim: int = 1024
    use_shared_expert: bool = True
    aux_loss_coef: float = 0.01

    def __post_init__(self) -> None:
        if self.dim % self.n_heads != 0:
            raise ValueError(f"dim ({self.dim}) deve ser divisível por n_heads ({self.n_heads})")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(f"n_heads ({self.n_heads}) deve ser divisível por n_kv_heads ({self.n_kv_heads})")
        if self.use_moe:
            if self.n_routed_experts < 1:
                raise ValueError(f"n_routed_experts ({self.n_routed_experts}) deve ser >= 1")
            if not (1 <= self.n_experts_per_tok <= self.n_routed_experts):
                raise ValueError(
                    f"n_experts_per_tok ({self.n_experts_per_tok}) deve estar entre 1 e "
                    f"n_routed_experts ({self.n_routed_experts})"
                )
            if self.expert_hidden_dim < 1:
                raise ValueError(f"expert_hidden_dim ({self.expert_hidden_dim}) deve ser >= 1")

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def to_dict(self) -> dict:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "LloaveceConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(**data)
