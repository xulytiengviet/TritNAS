# TritNAS v0.1 architecture and boundaries

CVNSS4.0 -> optional hash-checked local conversion -> Unicode + B27 histogram feature ABI -> shared-weight search -> joint embedding predictor -> TNAS1 -> reference inference.

## Source integration contracts

- CVNSS4.0: converter self-test and SHA256 required; original source retained. Converter supplied by authorized user, no copied converter.
- B27: alphabet a-z + space. Not B27N compression or balanced-digit ABI.
- TritCore: independent native ABI (TCW1/TCB1). TNAS1 is NOT compatible; adapter requires verified tensor/layout/scale conversion and parity. Do not redistribute restricted code.
- TinyKk: architecture/data reference; independent feature IDs and checkpoint. No automatic weight conversion.
- ViNano: distillation and model packing reference; TNAS1 is not VNN1 and no teacher API called.
- JEPA / QJEPA-Micro: research objective and collapse checks; local feature-pair JEPA-inspired model, not original world model or federated implementation.
- jepa.cpp: optional future vision backend; not a Vietnamese ASR or TNAS1 runtime.
- ENAS: shared subnet weights + trainable categorical REINFORCE controller. Not reproduction of 2018 LSTM controller.
- Einsum: original named-axis parser, deterministic first occurrence order. No copied unlicensed prototype.
- FlashInfer: original CPU reference Plan/Run, not a CUDA kernel. No claim of FlashInfer acceleration.

All repositories pinned in upstreams.lock.json; bootstrap fetches only when explicitly requested. No vendor code executes automatically. Review license and data rights before use.

## Evaluation contract
Search uses train split for weights, valid for controller and proxy ranking. Test reserved for independent retraining and evaluation; smoke is not real benchmark. Weight estimates count five trits/byte per tensor and per-row float32 scale. Activation is a lower bound, not peak RAM. No energy/latency estimates represented as measurements. Report actual latency, peak RAM, energy and quality on target before deployment. Effective rank and mean std are diagnostics, not proof against collapse. No robot actuation in this release.

## Roadmap
v0.2 structured ABI adapter, real corpus rights gates, independent retraining and test, random-search comparison, multi-seed Pareto; v0.3 native C ABI and target benchmark (ESP32-S3, ARM, WASM, CPU), verified downstream export; v0.4 optional CUDA FlashInfer attention where applicable. Do not label release production until parity and device tests pass.

## Optional bridge and scalar native kernel
See [INTEROP](INTEROP.md) for TinyKk/ViNano four-component feature verification and TNAS1 C99 matvec. These are distinct from official downstream model formats. The structured records are not yet fed into supernet training.
