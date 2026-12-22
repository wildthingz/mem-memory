# Third-party licences

mem itself is MIT-licensed (see `LICENSE`). It uses the software, models and data below, each under
its own terms. "Checked" gives where the licence was read and when. Anything marked **not verified**
was not checked at its source and should be checked before you rely on it.

## Benchmark data and code

### LongMemEval

- Used by: `bench/fixtures/lme/` (`lme_s_mini.json`, `lme_m_mini.json`: made-up test data in the
  dataset's format), the `bench/adapters/` and `bench/datasets/` code that reads the dataset, and
  `bench/metrics/upstream_lme.py`, which is vendored from LongMemEval's
  `src/retrieval/eval_utils.py` (one change, described in the file).
- Licence: MIT, "Copyright (c) 2024 Di Wu". The dataset card of `xiaowu0162/longmemeval-cleaned`
  on Hugging Face also declares `mit`.
  Checked: `github.com/xiaowu0162/LongMemEval` (LICENSE) and the Hugging Face dataset card, 2026-10-25.
- The MIT notice that travels with the vendored file:

  > MIT License
  >
  > Copyright (c) 2024 Di Wu
  >
  > Permission is hereby granted, free of charge, to any person obtaining a copy of this software
  > and associated documentation files (the "Software"), to deal in the Software without
  > restriction, including without limitation the rights to use, copy, modify, merge, publish,
  > distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the
  > Software is furnished to do so, subject to the following conditions:
  >
  > The above copyright notice and this permission notice shall be included in all copies or substantial
  > portions of the Software.
  >
  > THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT
  > LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO
  > EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
  > IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR
  > THE USE OR OTHER DEALINGS IN THE SOFTWARE.
- Cite the paper if you report numbers from the benchmark:

  ```bibtex
  @article{wu2024longmemeval,
    title   = {LongMemEval: Benchmarking Chat Assistants on Long-Term Interactive Memory},
    author  = {Di Wu and Hongwei Wang and Wenhao Yu and Yuwei Zhang and Kai-Wei Chang and Dong Yu},
    year    = {2024},
    eprint  = {2410.10813},
    archivePrefix = {arXiv},
    primaryClass  = {cs.CL},
    url     = {https://arxiv.org/abs/2410.10813}
  }
  ```

  (The upstream README says the paper was accepted at ICLR 2025.)
- **Not verified:** the licences of the sources LongMemEval's own sessions were built from. The full
  dataset is not shipped here; `bench fetch` downloads it from the official location.

### LoCoMo

- Used by: `bench/locomo.py`, which follows the scoring of the dataset repository's `task_eval/evaluation.py` and
  reuses its answer prompt (`task_eval/gpt_utils.py`), and `bench/datasets/locomo.py`, which downloads
  `data/locomo10.json`. The dataset is not shipped; `bench/fixtures/locomo/locomo_mini.json` is made up.
- Licence: **CC BY-NC 4.0** (`github.com/snap-research/locomo`, `LICENSE.txt`): attribution, **non-commercial use
  only**. mem's MIT licence does not cover what comes from there. Leave these two files out of a commercial use.
- Attribution: Adyasha Maharana et al., *Evaluating Very Long-Term Conversational Memory of LLM Agents*, ACL 2024,
  arXiv 2402.17753.
- The judge prompt in `bench/locomo.py` is the one printed in the Mem0 paper (Chhikara et al., 2025, arXiv
  2504.19413, appendix). Its licence is **not verified**.

## Models (downloaded by you; no weights are redistributed)

### Qwen3-Embedding-0.6B (`Qwen/Qwen3-Embedding-0.6B`), the default embedder

- Licence: Apache-2.0. Not gated. Checked: the model card front matter (`license: apache-2.0`),
  2026-10-26, and the Hugging Face API (`gated: false`), 2026-10-30.

### EmbeddingGemma (`google/embeddinggemma-300m`), optional (`models.embedder: embeddinggemma-300m`)

- Licence: the Gemma Terms of Use, <https://ai.google.dev/gemma/terms>, with the Gemma Prohibited
  Use Policy, <https://ai.google.dev/gemma/prohibited_use_policy>. The Hugging Face repository is
  gated: you accept the terms on its page with your own Hugging Face account, then `hf auth login`.
  mem downloads the weights to your Hugging Face cache and never copies them into this repository.
  Checked: the model card, 2026-10-25. The terms are not MIT: read them.

### bge-reranker-v2-m3 (`BAAI/bge-reranker-v2-m3`)

- Licence: Apache-2.0. Not gated. Checked: the model card (`License: apache-2.0`), 2026-10-25, and the
  Hugging Face API (`gated: false`), 2026-10-30.

## Python dependencies

Declared in `pyproject.toml`, locked in `uv.lock`. Licences read from the package metadata of the
locked versions, and, for the first four, from the project's repository on 2026-10-25.

| Package | Licence | Notes |
|---|---|---|
| sqlite-vec | MIT or Apache-2.0 (dual: `LICENSE-MIT`, `LICENSE-APACHE`) | vector index in SQLite; checked at the repository |
| torch | BSD-3-Clause | the `models` extra, via sentence-transformers; checked at the repository |
| sentence-transformers | Apache-2.0 | the `models` extra; checked at the repository |
| mcp (MCP Python SDK) | MIT | checked at the repository |
| transformers | Apache-2.0 (**not verified**) | pulled in by sentence-transformers; not checked this time |
| huggingface-hub | Apache-2.0 | package metadata |
| numpy | BSD-3-Clause, with bundled 0BSD, MIT, Zlib, CC0-1.0 parts | package metadata |
| scikit-learn | BSD-3-Clause | package metadata |
| jsonschema | MIT | package metadata |
| jinja2 | BSD-3-Clause | package metadata |
| markdown-it-py | MIT | package metadata |
| pyyaml | MIT | package metadata |
| ijson | BSD-3-Clause and ISC | package metadata |
| typer | MIT | package metadata |
| uvicorn | BSD-3-Clause | package metadata |
| cryptography | Apache-2.0 or BSD-3-Clause | encrypted backups; a declared dependency; package metadata |
| httpx2 | BSD-3-Clause | package metadata |
| nltk | Apache-2.0 | optional `llm` extra: the stemmer of LoCoMo's F1; package metadata |
| dateparser | BSD-3-Clause | optional `dryrun` extra; package metadata |
| spacy, en-core-web-sm | MIT (**not verified**) | optional `nlp` extra; not checked this time |
| anthropic | MIT (**not verified**) | optional `llm` extra, used only by paid benchmark legs; not checked this time |
| pytest, ruff | MIT | development only; package metadata |

The lock file also pins their transitive dependencies (`uv.lock` lists every one with its version);
those were not reviewed one by one.
