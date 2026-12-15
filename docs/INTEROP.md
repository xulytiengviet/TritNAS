# Interop and native ABI

Pinned checkout: python scripts/bootstrap.py tinykk vinano. After reviewing upstream code and installing its required Python dependencies in an isolated environment, run:

    python scripts/interop.py --trust-pinned-code --data data/smoke.jsonl --out runs/linguistic.jsonl

It verifies both clean checked-out revisions, the TinyKk ABI fingerprint, ViNano's frozen converter/core, exact original spans and four-component IDs against both APIs. This is an optional actual linguistic bridge; the search model still consumes its own TNAS-FEATURE-v1 representation. ViNano prompt/answer JSONL is accepted. It never casts token IDs or loads weights. This bridge needs independent integration CI.

Native C99 reference:

    cmake -S . -B build
    cmake --build build --config Release
    ctest --test-dir build -C Release --output-on-failure

tnas_matvec reads TNAS1 packed linear weights directly, without unpacking entire tensor. It is scalar, float activation and accumulation, not a SIMD/GPU or full model backend. Caller validates manifest digest and owns buffers (non-overlapping x/y). CPU/ARM/ESP32 port requires target compilation and memory/latency measurements. No claim of TritCore/TCW1 binary compatibility.
