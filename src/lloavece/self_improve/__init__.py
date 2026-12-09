"""Módulo de Auto-Aperfeiçoamento Guiado por Execução Real da Lloavece-Koder."""

from lloavece.self_improve.challenges import (
    CodingChallenge,
    is_contaminated,
    load_curriculum_challenges,
    load_mbpp_eval_tasks,
    parse_unit_tests,
)
from lloavece.self_improve.sandbox import (
    SandboxResult,
    evaluate_candidates_parallel,
    is_clean_sft_replay_example,
    run_code_with_feedback,
)

__all__ = [
    "CodingChallenge",
    "SandboxResult",
    "evaluate_candidates_parallel",
    "is_clean_sft_replay_example",
    "is_contaminated",
    "load_curriculum_challenges",
    "load_mbpp_eval_tasks",
    "parse_unit_tests",
    "run_code_with_feedback",
]
