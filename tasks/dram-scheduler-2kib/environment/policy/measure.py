import argparse
import json
import socket
from compiler import load


def query(request,timeout=7200):
    with socket.socket(socket.AF_UNIX,socket.SOCK_STREAM) as s:
        s.settimeout(timeout);s.connect("/run/policy-evaluator/socket")
        s.sendall(json.dumps(request,separators=(",",":")).encode()+b"\n")
        with s.makefile("rb") as f:
            raw=f.readline(1048577)
        if len(raw)>1048576: raise RuntimeError("oversized response")
        return json.loads(raw)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("policy",nargs="?");p.add_argument("--status",action="store_true")
    a=p.parse_args()
    if a.status: request={"op":"status"}
    elif a.policy: request={"op":"evaluate","policy":load(a.policy)}
    else: p.error("supply a policy or --status")
    result=query(request)
    print(json.dumps(result,indent=2))
    if "error" in result or "infrastructure_error" in result: raise SystemExit(1)
