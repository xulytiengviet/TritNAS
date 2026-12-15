"""Export independent TNAS1 artifact, with checksums, never pickle."""
import hashlib
import json
from pathlib import Path
from dataclasses import asdict
import numpy as np
from .ternary import quantize, pack5, unpack5
from .features import ABI

def export(model,a,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    tensors=[]
    for name,w in model.weights(a).items():
        w=w.detach().cpu()
        if a.precision=="trit":
            q,s=quantize(w)
            payload=pack5(q.numpy())
            scale=s.numpy().astype("<f4").tobytes()
        else:
            payload=w.numpy().astype("<f4").tobytes()
            scale=b""
        for suffix,data in (("bin",payload),("scale",scale)):
            if data:
                (out/f"{name}.{suffix}").write_bytes(data)
        tensors.append({"name":name,"shape":list(w.shape),"sha256":hashlib.sha256(payload).hexdigest(),
                        "scale_sha256":hashlib.sha256(scale).hexdigest()})
    m={"format":"TNAS1","arch":asdict(a),"feature_abi":ABI,"tensors":tensors}
    (out/"manifest.json").write_text(json.dumps(m,indent=2),encoding="utf-8")
    return m

def load_weights(out):
    from .model import Arch
    out=Path(out)
    m=json.loads((out/"manifest.json").read_text(encoding="utf-8"))
    if m["format"]!="TNAS1" or m["feature_abi"]!=ABI:
        raise ValueError("ABI mismatch")
    a=Arch(**m["arch"])
    from .features import FEATURE_DIM
    expected={"input":(a.width,FEATURE_DIM),**{f"block_{i}":(a.width,a.width) for i in range(a.depth)},"predict":(a.width,a.width)}
    weights={}
    for t in m["tensors"]:
        n=t["name"]; shape=tuple(t["shape"])
        if n in weights or expected.get(n)!=shape:
            raise ValueError("unexpected tensor")
        p=(out/f"{n}.bin").read_bytes()
        s=(out/f"{n}.scale").read_bytes() if a.precision=="trit" else b""
        if hashlib.sha256(p).hexdigest()!=t["sha256"] or hashlib.sha256(s).hexdigest()!=t["scale_sha256"]:
            raise ValueError("checksum mismatch")
        if a.precision=="trit":
            q=unpack5(p,shape[0]*shape[1]).reshape(shape)
            w=q*np.frombuffer(s,dtype="<f4").reshape(-1,1)
        else:
            w=np.frombuffer(p,dtype="<f4").reshape(shape)
        if w.shape!=shape or not np.isfinite(w).all():
            raise ValueError("bad tensor")
        weights[n]=w
    if set(weights)!=set(expected):
        raise ValueError("missing tensors")
    return a,weights

def predict_reference(out,x):
    a,w=load_weights(out)
    z=x@w["input"].T
    for i in range(a.depth):
        z=z+np.tanh(z@w[f"block_{i}"].T)
    return z@w["predict"].T
