"""One read-only Win32 snapshot of logical and allocated temporary storage.
Uses an explicit file stat rather than stale Windows directory enumeration sizes.
"""
import ctypes
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import psutil

def sample(root):
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    blocks=kernel.GetCompressedFileSizeW
    blocks.argtypes=(ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_uint32))
    blocks.restype=ctypes.c_uint32
    items={}
    for p in (root/"tmp").rglob("*"):
        if not p.is_file(): continue
        high=ctypes.c_uint32()
        ctypes.set_last_error(0)
        low=blocks(str(p.resolve()),ctypes.byref(high))
        if low==0xffffffff and ctypes.get_last_error():
            raise ctypes.WinError(ctypes.get_last_error())
        items[p.name]=[p.stat().st_size,low+high.value*2**32]
    active=[]
    for ps in psutil.process_iter(["name","pid"]):
        if ps.info["name"].lower()!="python.exe": continue
        try:
            if ps.cwd().casefold()!=str(root.resolve()).casefold():continue
            mem=ps.memory_info()
            counters=ps.io_counters()
            active.append(dict(rss=mem.rss,high=mem.peak_wset,read=counters.read_bytes,
                               write=counters.write_bytes,faults=mem.num_page_faults))
        except (psutil.NoSuchProcess,psutil.AccessDenied):continue
    return dict(at=datetime.now(timezone.utc).isoformat(),file_sizes=items,
                logical=sum(x[0] for x in items.values()),allocated=sum(x[1] for x in items.values()),
                processes=active)

if __name__=="__main__":
    job=Path(sys.argv[1])
    out=sample(job)
    print(json.dumps(out))
    with (job/"snapshots.jsonl").open("a",encoding="utf8") as f:
        print(json.dumps(out),file=f)
