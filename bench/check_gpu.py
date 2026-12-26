"""Functional checks only, reuse Python imports. No gate wall time enters benchmark."""
import gc
import json
from pathlib import Path
import sys
BASE=Path(__file__).resolve().parents[1]
def source(kind,model):return BASE/f"trial/{kind}-{model}.zarr"
def write(path,data):path.write_text(json.dumps(data,indent=2))

if __name__ == "__main__":
    import worker
    from compare import compare
    import torch

    cases = [("edge","fine",0),("edge","coarse",1),("edge","fine",1),("blank","coarse",1),
             ("small","fine",1),("small","coarse",0)]
    worker.instrument()
    torch.set_num_interop_threads(1)
    # This gate re-enters the command in a single process. The setter is single-use.
    torch.set_num_interop_threads=lambda n: None
    worker.instrument=lambda: None
    for kind,model,reverse in cases:
        name=f"{kind}-{model}-{reverse}"
        src=source(kind,model)
        bundles=[]
        for mode in "MPS":
            root=BASE/"runs"/(name+"-"+mode+"g2")
            root.mkdir()
            fine=model=="fine"
            sys.argv=["worker",mode,str(src),str(root/"bundle"),"2.399" if fine else "9.596",
                      str(reverse),"2" if fine else "8","fp32" if kind=="blank" else "bf16",str(root/"stats.json")]
            print("BEGIN",name,mode,flush=True)
            worker.COUNTS.clear()
            worker.OPS.clear()
            torch.cuda.reset_peak_memory_stats()
            worker.main()
            bundles.append(root/"bundle")
            if mode!="M":
                parity=compare(bundles[0],bundles[-1])
                write(root/"compare.json",parity)
                print("MATCH",name,mode,parity["ok"],parity["file_digest_mismatches"],parity["nonempty_arrays"],flush=True)
                if not parity["ok"]:raise RuntimeError("disagreement")
            gc.collect()
            torch.cuda.empty_cache()
