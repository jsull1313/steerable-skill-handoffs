"""Submit verified Slurm stages, and recover a failed shard from its own checkpoints."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

R=Path(os.environ["PLUNGER_RUN"]).resolve()
SRC=R/"source/studies/dense_grid"
TRACK=R/"receipts/jobs.json"
COMPLETE={"COMPLETED"}
BAD={"BOOT_FAIL","CANCELLED","DEADLINE","FAILED","NODE_FAIL","OUT_OF_MEMORY","PREEMPTED","TIMEOUT","REVOKED"}
def load(path,default=None):
    return json.loads(path.read_text()) if path.is_file() else default
def save(path,obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2)+"\n")
    tmp.replace(path)
def cmd(*args):
    return subprocess.check_output([str(a) for a in args],text=True,cwd=R).strip()

def submit(kind,indices=None):
    args=["sbatch","--parsable","--requeue","-N1","-n1","--export=ALL,PLUNGER_RUN="+str(R),
          "-J","pbc-"+kind,"-o","logs/%x-%A_%a.log"]
    if kind=="cpu":
        args+=["-p","batch","-c10","--mem=38G","-t","2-00:00:00"]
    elif kind=="gpu":
        args+=["-p","gpu","--gres=gpu:1","-c2","--mem=24G","-t","1-00:00:00"]
    elif kind=="report":
        args+=["-p","batch","-c2","--mem=7G","-t","02:00:00"]
    else:
        raise ValueError(kind)
    if indices is not None:
        args+=["--array="+",".join(map(str,indices))]
        args+=[SRC/"job.sh",kind]
    else:
        args+=[SRC/"report.sh"]
    jid=cmd(*args).split(";")[0]
    assert jid.isdigit()
    print("Submitted",kind,jid,indices,flush=True)
    return jid

def outcomes(ledger):
    ids=sorted({x["id"] for history in ledger.values() for x in history})
    if not ids:return {}
    rows=cmd("sacct","-X","-n","-P","-j",",".join(ids),"-o","JobIDRaw,JobID,State")
    states={}
    for row in rows.splitlines():
        raw,job,state=row.split("|")
        states[job]=state.split()[0].split("+")[0]
    return states

def push(ledger,kind,items,first=False):
    jid=submit(kind,items if kind!="report" else None)
    for index in items:
        key=f"{kind}-{index}"
        ledger.setdefault(key,[]).append(dict(id=jid,at=time.time()))
    save(TRACK,ledger)
    if first:(R/"receipts"/(kind+".id")).write_text(jid+"\n")

def launch(ledger,kind):
    if f"{kind}-0" in ledger:return
    device="cuda" if kind=="gpu" else "cpu"
    proof=load(R/f"pilot/staged-{device}.json")
    if not proof or not proof["reference_128_match"] or proof["episodes"]!=7680000:
        raise RuntimeError(f"Missing validated full-data {device} pilot")
    cmd("sha256sum","--quiet","-c","source.sha256")
    push(ledger,kind,list(range(2 if kind=="gpu" else 6)),first=True)

def enough_receipts():
    return (sum(1 for _ in (R/"fits").glob("*/complete.json"))==100 and
            sum(1 for _ in (R/"evaluation").glob("*/complete.json"))==100)

def arm():
    info=load(R/"receipts/next-watch.json",{})
    prev=info.get("id")
    current=os.environ.get("SLURM_JOB_ID")
    if prev and prev!=current:
        # Older job IDs can age out of squeue. Absence is the expected case.
        q=subprocess.run(["squeue","-h","-j",prev,"-o","%i"],text=True,capture_output=True)
        if q.stdout.strip():return
    jid=cmd("sbatch","--parsable","--begin=now+1hour","-p","batch","-N1","-n1","-c1","--mem=1G",
            "--time=00:05:00","--export=ALL,PLUNGER_RUN="+str(R),"-J","pbc-watch","-o","logs/%x-%j.log",SRC/"watch.sh").split(";")[0]
    save(R/"receipts/next-watch.json",dict(id=jid,submitted=time.time()))
    print("Scheduled cluster health check",jid,flush=True)

def reconcile(ledger):
    states=outcomes(ledger)
    for kind in ("cpu","gpu","report"):
        retry=[]
        for key,hist in list(ledger.items()):
            prefix,idx=key.split("-")
            if prefix!=kind:continue
            jid=hist[-1]["id"]
            state=states.get(jid if kind=="report" else jid+"_"+idx)
            if state in BAD:
                print("Failed shard",key,jid,state,flush=True)
                if len(hist)<3:retry.append(int(idx))
        if retry:push(ledger,kind,retry)
    if "report-0" not in ledger and enough_receipts():push(ledger,"report",[0],first=True)

def main(mode):
    os.chdir(R)
    with (R/"receipts/control.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        ledger=load(TRACK,{})
        if mode.startswith("launch-"):launch(ledger,mode.split("-")[1]);return
        if (R/"results/complete.json").is_file():return
        if mode=="arm":arm();return
        if mode!="watch":raise ValueError(mode)
        # Arm first so that a transient accounting or filesystem error still gets a later check.
        arm()
        if "gpu-0" not in ledger and (R/"pilot/staged-cuda.json").exists():launch(ledger,"gpu")
        reconcile(ledger)
    subprocess.run([sys.executable,SRC/"status.py"],check=True)
if __name__=="__main__":main(sys.argv[1])
