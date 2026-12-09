"""Pipeline de curadoria de dados de referência da Lloavece-Koder."""

from lloavece.data.dedup import ExactDeduplicator
from lloavece.data.repos import ELITE_REPOS, RepoSpec, clone_elite_repos, iter_elite_repo_code
from lloavece.data.hf_loaders import (
    convert_commitpack_to_sft,
    convert_magicoder_to_sft,
    convert_opencodeinstruct_to_sft,
    convert_swesmith_to_sft,
    export_magicoder_sft,
    export_opencodeinstruct_sft,
    export_swesmith_agent_sft,
    stream_commitpack_diffs,
    stream_the_stack_smol_xl,
)
from lloavece.data.synthetic_sft import (
    generate_local_tool_trajectories,
    generate_verified_sft_with_teacher,
)
from lloavece.data.senior_sources import (
    SENIOR_KNOWLEDGE_REPOS,
    clone_senior_knowledge_repos,
    convert_opencode_reasoning_to_sft,
    convert_opencoder_stage2_to_sft,
    export_opencode_reasoning_sft,
    export_opencoder_stage2_sft,
    extract_git_commits_from_repo,
    format_commit_for_pretrain,
    format_commit_for_review_sft,
    iter_senior_docs,
    mix_with_replay,
)
from lloavece.data.v2_sources import (
    build_v2_pretrain_bin,
    convert_canarim_pt_to_sft,
    convert_evol_pt_to_sft,
    export_ptbr_coding_sft,
    is_ptbr_coding_or_logic,
    stream_v2_pretrain_texts,
)
from lloavece.data.ptbr_sft import CORE_PTBR_ANCHORS, build_ptbr_from_verified_english

__all__ = [
    "ELITE_REPOS",
    "ExactDeduplicator",
    "RepoSpec",
    "clone_elite_repos",
    "convert_commitpack_to_sft",
    "convert_magicoder_to_sft",
    "convert_opencodeinstruct_to_sft",
    "convert_swesmith_to_sft",
    "export_magicoder_sft",
    "export_opencodeinstruct_sft",
    "export_swesmith_agent_sft",
    "generate_local_tool_trajectories",
    "generate_verified_sft_with_teacher",
    "iter_elite_repo_code",
    "stream_commitpack_diffs",
    "stream_the_stack_smol_xl",
]
