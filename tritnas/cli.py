import argparse
import json
from dataclasses import asdict
from pathlib import Path
import torch
import numpy as np
from .features import features
from .search import search
from .export import export, predict_reference

def pairs(path):
    rows=[json.loads(s) for s in Path(path).read_text(encoding="utf-8").splitlines() if s.strip()]
    splits={}
    seen={}
    for r in rows:
        split=r["split"]
        if split not in ("train","valid","test"):
            raise ValueError("unknown split")
        for text in (r["context"],r["target"]):
            key=__import__("unicodedata").normalize("NFC",text)
            if key in seen and seen[key]!=split:
                raise ValueError("exact text leakage across splits")
            seen[key]=split
        splits.setdefault(split,[]).append((features(r["context"],r.get("context_cvss"))[0],features(r["target"],r.get("target_cvss"))[0]))
    return {k:tuple(torch.tensor(np.stack(v)) for v in zip(*rs)) for k,rs in splits.items()}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True)
    p.add_argument("--out",required=True)
    p.add_argument("--steps",type=int,default=60)
    p.add_argument("--budget",type=int,default=125000,help="weight bytes only")
    p.add_argument("--seed",type=int,default=42)
    args=p.parse_args()
    torch.set_num_threads(1)
    ds=pairs(args.data)
    m,rows=search(ds["train"],ds["valid"],args.steps,args.budget,args.seed)
    best=rows[0]["arch"]
    out=Path(args.out)
    export(m,best,out)
    with torch.no_grad():
        x=ds["valid"][0]
        error=float(np.max(np.abs(m(x,best).numpy()-predict_reference(out,x.numpy()))))
    report={"schema":"TNAS-search-v1","seed":args.seed,"steps":args.steps,
            "data_sha256":__import__("hashlib").sha256(Path(args.data).read_bytes()).hexdigest(),
            "scope":"shared-weight validation proxy; no independent test or hardware certification",
            "export_max_abs_error":error,
            "candidates":[{**r,"arch":asdict(r["arch"])} for r in rows]}
    if error>1e-5:
        raise RuntimeError("export parity failed")
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False),encoding="utf-8")
    print(json.dumps(report["candidates"][0],ensure_ascii=False))

if __name__=="__main__":
    main()
