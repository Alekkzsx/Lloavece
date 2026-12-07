# Lloavece-Koder

**Lloavece-Koder** é uma IA local **100% feita do zero** e dedicada exclusivamente à programação — sem forks de outros modelos, com tokenizador próprio, arquitetura neural própria, pipeline de treino para **Google Colab (T4/A100) + Google Drive**, servidor compatível com **OpenAI API** e **agente autônomo de código**.

## Arquitetura Própria (`Lloavece-Koder`)

1. **Tokenizador Byte-Level BPE (`lloavece.tokenizer`)**:
   - Base de 256 bytes UTF-8 (zero `<unk>` em qualquer linguagem de programação).
   - Pré-tokenização pensada para código (preserva indentação, dígitos e operadores).
   - Tokens especiais nativos para chat, raciocínio, FIM (*Fill-in-the-Middle*) e chamadas de ferramentas (`<|tool_call|>`, `<|tool_result|>`).
2. **Modelo Transformer Decoder-Only (`lloavece.model`)**:
   - **RMSNorm**, **RoPE** (*Rotary Positional Embeddings*), **GQA** (*Grouped-Query Attention* com **KV-Cache**), e **SwiGLU**.
   - Configuração única do **Lloavece-Koder** (`dim=768`, `12` camadas, `12` cabeças / `4` KV-heads, `max_seq_len=2048`): treina no Colab T4/A100 e roda leve na CPU local com quantização `INT8`.
3. **Treinamento & Exportação (`lloavece.train`)**:
   - Pré-treinamento em arquivos `.bin` via `numpy.memmap` + FIM + AMP (`bf16`/`fp16`).
   - SFT (*Supervised Fine-Tuning*) com máscara de loss apenas nos turnos do assistente.
   - Exportação para pacote local com quantização `INT8` para rodar rápido na CPU.
4. **Inferência, API OpenAI e Agente (`lloavece.runtime`, `lloavece.server`, `lloavece.agent`)**:
   - `lloavece serve`: sobe `/v1/chat/completions` e `/v1/completions` localmente como `Lloavece-Koder`.
   - `lloavece agent`: loop agêntico com `read_file`, `write_file`, `list_files` e `run_command` confinado ao workspace.

## Uso Rápido

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest
```

No **Google Colab** com **Google Drive** montado (ou abra diretamente [Lloavece_Koder_Colab.ipynb](notebooks/Lloavece_Koder_Colab.ipynb)):

```bash
pip install -e ".[data]"

# 1. Preparar datasets de referência (starter | standard | massive)
python scripts/prepare_datasets.py \
  --drive-dir /content/drive/MyDrive/Lloavece \
  --profile starter

# 2. Treinar em 3 estágios (Base WSD -> Annealing Projetos Elite -> SFT Bilíngue PT-BR/EN)
python scripts/colab_train.py \
  --drive-dir /content/drive/MyDrive/Lloavece
```
