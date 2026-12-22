"""Validate a finite unsigned-integer policy and emit trusted C# source.

No candidate string is copied into C#. Branches only go forward. Generated
methods have no allocation, calls to candidate functions, or external I/O.
"""
import json
import os
from pathlib import Path
import stat

HOOKS = ("compare", "tick", "issue", "enqueue", "dequeue")
BINARY = {"add": "+", "sub": "-", "mul": "*", "and": "&", "or": "|", "xor": "^"}
RELATION = {"eq": "==", "lt": "<", "le": "<="}
ARITY = {**{x: 4 for x in (*BINARY, *RELATION, "shl", "shr", "min", "max")},
         "imm": 3, "feature": 3, "load": 3, "store": 3, "mov": 3,
         "jnz": 3, "ret": 2}


def integer(x, lo, hi):
    if type(x) is not int or not lo <= x <= hi:
        raise ValueError(f"expected integer in [{lo}, {hi}]")
    return x


def validate(p):
    if not isinstance(p, dict) or set(p) != {"version", "initial", "hooks"}:
        raise ValueError("expected version, initial, hooks")
    if type(p["version"]) is not int or p["version"] != 1:
        raise ValueError("unsupported policy version")
    if not isinstance(p["initial"], list) or len(p["initial"]) > 512:
        raise ValueError("initial state exceeds 512 words")
    for x in p["initial"]:
        integer(x, 0, 2**32 - 1)
    h = p["hooks"]
    if not isinstance(h, dict) or "compare" not in h or set(h) - set(HOOKS):
        raise ValueError("unknown or missing hook")
    total = 0
    for name, code in h.items():
        if not isinstance(code, list) or len(code) > 256:
            raise ValueError("hook exceeds 256 instructions")
        total += len(code)
        for pc, ins in enumerate(code):
            if not isinstance(ins, list) or not ins or not isinstance(ins[0], str):
                raise ValueError("instruction must be an array beginning with an opcode")
            op = ins[0]
            if op not in ARITY or len(ins) != ARITY[op]:
                raise ValueError("unknown opcode or wrong arity")
            for r in ins[1:]:
                integer(r, 0, 2**32 - 1)
            if op == "imm":
                integer(ins[1], 0, 15)
            elif op == "feature":
                integer(ins[1], 0, 15)
                integer(ins[2], 0, 23)
                if ins[2] in (6, 7, 14, 15, 22, 23):
                    raise ValueError("reserved feature")
            elif op == "jnz":
                integer(ins[1], 0, 15)
                integer(ins[2], pc + 1, len(code))
            else:
                for r in ins[1:]:
                    integer(r, 0, 15)
            if name == "compare" and op == "store":
                raise ValueError("compare cannot change persistent state")
    if total > 1024:
        raise ValueError("policy exceeds 1024 instructions")
    return p


def load(path):
    path = Path(path)
    directory = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fd = os.open(path.name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK,
                     dir_fd=directory)
    finally:
        os.close(directory)
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise ValueError("policy must be a regular file")
        if info.st_size > 65536:
            raise ValueError("policy file exceeds 65536 bytes")
        data = handle.read(65537)
    if len(data) > 65536:
        raise ValueError("policy file exceeds 65536 bytes")
    return validate(json.loads(data.decode("utf-8")))


def emit(p):
    validate(p)
    methods = []
    for hook in HOOKS:
        code = p["hooks"].get(hook, [])
        lines = [f"private uint H_{hook}(Req a, Req b) {{ unchecked {{",
                 "uint " + ",".join(f"r{i}=0" for i in range(16)) + ";"]
        for pc, ins in enumerate(code):
            op, *args = ins
            rs = [f"r{x}" for x in args]
            d = rs[0]
            if op == "imm": s = f"{d}={args[1]}u;"
            elif op == "feature": s = f"{d}=Feature({args[1]},a,b);"
            elif op == "mov": s = f"{d}={rs[1]};"
            elif op == "load": s = f"{d}=state[{rs[1]} & 511u];"
            elif op == "store": s = f"state[{d} & 511u]={rs[1]};"
            elif op in BINARY: s = f"{d}={rs[1]} {BINARY[op]} {rs[2]};"
            elif op in RELATION: s = f"{d}=({rs[1]} {RELATION[op]} {rs[2]})?1u:0u;"
            elif op in ("min", "max"):
                symbol = "<" if op == "min" else ">"
                s = f"{d}=({rs[1]} {symbol} {rs[2]})?{rs[1]}:{rs[2]};"
            elif op in ("shl", "shr"):
                symbol = "<<" if op == "shl" else ">>"
                s = f"{d}={rs[1]} {symbol} (int)({rs[2]} & 31u);"
            elif op == "jnz": s = f"if({d}!=0) goto L{args[1]};"
            else: s = f"return {d};"
            lines.append(f"L{pc}: {s}")
        lines.extend([f"L{len(code)}: return 0;", "} }"])
        methods.append("\n".join(lines))
    initial = "\n".join(f"state[{i}]={x}u;" for i, x in enumerate(p["initial"]) if x)
    return '''using Ramulator.MemReq;
using Ramulator.Sim;
namespace Ramulator.MemSched {
public class Candidate : MemSched {
 private readonly uint[] state = new uint[512];
 public Candidate(MemCtrl.MemCtrl m, MemCtrl.MemCtrl[] all):base(m,all) { INITIAL }
 private uint Feature(int f, Req a, Req b) {
  unchecked {
   if(f==0) return (uint)Config.N;
   if(f==1) return Config.mem.chan_max;
   if(f==2) return Mctrl.cid;
   if(f==3) return (uint)Mctrl.Cycles;
   if(f==4) return (uint)Mctrl.Rload;
   if(f==5) return (uint)Mctrl.Wload;
   Req q = f>=16 ? b : a;
   if(q==null) return 0;
   switch(f & 7) {
    case 0: return (uint)q.Pid;
    case 1: return q.Addr.rid;
    case 2: return q.Addr.bid;
    case 3: return (uint)(Mctrl.Cycles-q.TsArrival);
    case 4: return is_row_hit(q)?1u:0u;
    case 5: return q.Type==ReqType.WRITE?1u:0u;
    default: return 0;
   }
  }
 }
 public override Req better_req(Req a,Req b) { return H_compare(a,b)!=0?a:b; }
 public override void Tick() { H_tick(null,null); }
 public override void issue_req(Req q) { if(q!=null) H_issue(q,null); }
 public override void enqueue_req(Req q) { if(q!=null) H_enqueue(q,null); }
 public override void dequeue_req(Req q) { if(q!=null) H_dequeue(q,null); }
 METHODS
} }
'''.replace("INITIAL", initial).replace("METHODS", "\n".join(methods))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("policy")
    ap.add_argument("--output")
    args = ap.parse_args()
    p = load(args.policy)
    if args.output:
        Path(args.output).write_text(emit(p))
    else:
        print(json.dumps({"valid_format": True, "persistent_bytes": 2048,
                          "instructions": sum(map(len, p["hooks"].values()))}))
