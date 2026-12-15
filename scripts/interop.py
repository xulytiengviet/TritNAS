"""Explicit trusted-source bridge for TinyKk + ViNano; run after bootstrap.
This exports linguistic records, not downstream checkpoint or token-ID conversion.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[1]
EXPECTED={"schema":"tinykk.structured/2","sizes":[26,174,8,23363],
          "rules_sha256":"4508676a7ff5ec2334f626173c5e53e1b6b44e3d5885569b6e566cd5ce75c60b",
          "inventory_sha256":"47c981762523f5e443b51de98552bfe99b23d25bd04a7f570b3bb432a6566fa8",
          "converter_sha256":"8137cdf0949444f5e7cec215befc9391d768701c9dafc5f93adcf3d0e58ba708",
          "surface_policy":"nfc-lower-title-marked-upper-ascii-acronyms-literal-v1"}
def checked(name):
    lock=json.loads((ROOT/"upstreams.lock.json").read_text())["sources"][name]
    folder=ROOT/"vendor"/name
    def git(*args):
        return subprocess.check_output(["git","-C",str(folder),*args],text=True).strip()
    if git("rev-parse","HEAD")!=lock["sha"] or git("status","--porcelain"):
        raise RuntimeError("unverified upstream checkout: "+name)
    return folder

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",required=True,help="JSONL context/target or prompt/answer")
    p.add_argument("--out",required=True)
    p.add_argument("--trust-pinned-code",action="store_true",required=True,
                   help="explicitly allow executing reviewed local vendor Python")
    a=p.parse_args()
    tiny=checked("tinykk"); vi=checked("vinano")
    sys.path[:0]=[str(tiny),str(vi)]
    from tinykk.linguistic import analyze,feature_abi
    from vinano.tinykk_bridge import verify,encode,validate_interchange
    if feature_abi()!=EXPECTED:
        raise RuntimeError("TinyKk fingerprint mismatch")
    verify()
    rows=[]
    for line in Path(a.data).read_text(encoding="utf-8").splitlines():
        if not line.strip(): continue
        r=json.loads(line)
        texts=[r["context"],r["target"]] if "context" in r else [r["prompt"],r["answer"]]
        converted=[]
        for text in texts:
            obj=encode(text)
            validate_interchange(obj)
            for span in obj["spans"]:
                raw=span["text"]
                if len(raw)<=8192 and list(analyze(raw).ids)!=span["ids"]:
                    raise RuntimeError("TinyKk/ViNano feature drift")
            converted.append(obj)
        rows.append({"schema":"tritnas.linguistic-bridge/1","feature_abi":EXPECTED,
                     "split":r.get("split"),"context":converted[0],"target":converted[1]})
    out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("x",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    print("validated records",len(rows))
if __name__=="__main__":
    main()
