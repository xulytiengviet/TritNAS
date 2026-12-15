# TritNAS — Ternary Neural Architecture Search

**Long Ngo · v0.1.0 Research Core** — Tìm kiếm kiến trúc AI tam phân cho tiếng Việt và thiết bị giới hạn tài nguyên.

TritNAS combines ENAS-inspired weight sharing and policy-gradient search, named tensor contraction, Plan/Run, a JEPA-inspired joint latent predictor, and independent packed ternary export. It links CVNSS4.0, Base27 (B27), TritCore, TinyKk, ViNano, JEPA, QJEPA-Micro and jepa.cpp through pinned source references. It does not claim compatible upstream checkpoints, production accuracy or hardware acceleration.

## Quick start (CPU, Windows/Linux/macOS)

    python -m pip install -e ".[test]"
    python -m pytest -q
    python -m tritnas.cli --data data/smoke.jsonl --out runs/demo --steps 60 --budget 125000

Use a new output directory. The CLI trains actual shared weights on a tiny synthetic fixture, ranks 24 candidate combinations (or fewer under the weight budget), exports TNAS1 weights and compares NumPy inference with PyTorch. Budget is weights only. No independent test or production benchmark is claimed.

## Reuse upstreams

    python scripts/bootstrap.py cvnss base27
    python scripts/bootstrap.py --all

Opt-in source checkout to vendor/ at pinned commits; no automatic dependency installs. Review each project's license. Use the authorized converter locally; calculate its SHA-256 from trusted bytes, then (shell supporting redirection):

    node scripts/convert.cjs /path/to/converter.cjs <trusted-sha256> < data/smoke.jsonl > private/converted.jsonl

Create private/ first. Use converted JSONL with the CLI. Unsupported characters fail explicitly. Features are Unicode byte-frequency + B27 histogram, not the official TinyKk feature ABI. Original text remains in dataset; no claim of lossless histogram reconstruction.

## Core modules

| Module | Function |
|---|---|
| tritnas/model.py | shared prefix widths 27/54/81/108, depths 1–3, trit/FP32, joint embedding loss |
| tritnas/search.py | REINFORCE controller, budget and proxy ranking |
| tritnas/ternary.py | absmean row-wise QAT STE, packed trits |
| tritnas/ir.py | deterministic named-axis einsum, reusable execution plan |
| tritnas/export.py | TNAS1 manifest, checksums, reference parity |
| tritnas/features.py | independent Unicode and Base27 feature contract |
| upstreams.lock.json | pinned source registry |

See [architecture and limitations](docs/ARCHITECTURE.md). ENAS: [Pham et al., ICML 2018](https://proceedings.mlr.press/v80/pham18a.html); [FlashInfer](https://github.com/flashinfer-ai/flashinfer); [Einsum concept](https://github.com/hyhieu/einsum_prototype). Original CVNSS4.0 authors: Kiều Trường Lâm and Trần Tư Bình; software ecosystem development: Long Ngo. Third-party rights unchanged. No license grant for other repositories or datasets; repository owner should choose a license for original TritNAS code.

## Native reference and structured interoperability

    cmake -S . -B build
    cmake --build build --config Release
    ctest --test-dir build -C Release --output-on-failure

The C99 kernel computes packed ternary matvec without full unpacking. Optional TinyKk/ViNano bridge checks real four-component features via both upstream APIs. See [interoperability guide](docs/INTEROP.md). It is not yet the training feature ABI or a device-certified native model runtime.
