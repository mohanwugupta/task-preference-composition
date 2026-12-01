"""Offline-only CLI. Each audit is retained; acquisition is intentionally unavailable."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from .design import build, sha, save_json, HERE
from .workflow import replay, preflight, seal
from .sources import audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['design','check','review','replay','audit-sources','preflight','seal'])
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--repository',type=Path,default=Path.cwd())
    parser.add_argument('--seed',type=int,default=42)
    args = parser.parse_args()
    started = time.perf_counter()
    if args.stage == 'design':
        result = build(args.run,args.seed)
    elif args.stage == 'audit-sources':
        target = args.run/'source_manifest.json'
        if target.exists(): raise FileExistsError('Audit already exists; use a new run for a new audit')
        result = audit(args.repository)
        save_json(target,result)
    elif args.stage == 'check':
        replay(args.run)
        target = args.run/'sweetpea_check.txt'
        if target.exists(): raise FileExistsError('Audit output already exists')
        command = [sys.executable,str(HERE/'vendor/check_design.py'),str(args.run/'sequences/sweetpea_audit.csv'),
                   '--compare','action','content','stance','wording','--balance','action','content','stance','wording']
        proc = subprocess.run(command,text=True,capture_output=True)
        target.write_text(proc.stdout+'\n'+proc.stderr)
        result = dict(status='pass' if proc.returncode==0 else 'failed',returncode=proc.returncode,command=command,output_sha256=sha(target),runtime_seconds=time.perf_counter()-started)
        save_json(args.run/'sweetpea_check.json',result)
    elif args.stage == 'seal':
        result = seal(args.run)
    elif args.stage == 'preflight':
        result = preflight(args.run)
    elif args.stage == 'review':
        replay(args.run)
        result = dict(path=str((args.run/'stimulus_review.html').resolve()),manifest_sha256=sha(args.run/'sequences/tasks.jsonl'))
    else: result = replay(args.run)
    print(json.dumps(result,indent=2) if args.stage != 'design' else json.dumps(dict(status='generated',path=str(args.run))))
    if result.get('status') in ('blocked','failed'): return 2
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
