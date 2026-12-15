"""Explicit opt-in checkout of pinned sources; no execution/install of vendor code."""
import argparse
import json
from pathlib import Path
import subprocess
ROOT=Path(__file__).resolve().parents[1]
def run(*args):
    return subprocess.check_output(args,text=True).strip()
def main():
    sources=json.loads((ROOT/"upstreams.lock.json").read_text())["sources"]
    p=argparse.ArgumentParser()
    p.add_argument("names",nargs="*")
    p.add_argument("--all",action="store_true")
    args=p.parse_args()
    names=list(sources) if args.all else args.names
    if not names or any(n not in sources for n in names):
        p.error("select upstream names: "+", ".join(sources))
    for name in names:
        r=sources[name]
        dest=ROOT/"vendor"/name
        dest.parent.mkdir(exist_ok=True)
        url="https://github.com/"+r["repo"]+".git"
        if not dest.exists():
            run("git","init",str(dest))
            run("git","-C",str(dest),"remote","add","origin",url)
        if run("git","-C",str(dest),"remote","get-url","origin")!=url:
            raise RuntimeError("remote mismatch "+name)
        if run("git","-C",str(dest),"status","--porcelain"):
            raise RuntimeError("dirty checkout "+name)
        run("git","-C",str(dest),"fetch","--depth=1","origin",r["sha"])
        run("git","-C",str(dest),"checkout","--detach","FETCH_HEAD")
        if run("git","-C",str(dest),"rev-parse","HEAD")!=r["sha"]:
            raise RuntimeError("pin mismatch "+name)
        print(name,r["sha"])
if __name__=="__main__":
    main()
