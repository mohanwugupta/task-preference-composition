import argparse,json
from pathlib import Path
from .core import verify_public

p=argparse.ArgumentParser(description='Verify public aggregates, or replay a separately held private audit bundle offline')
p.add_argument('stage',choices=['verify','replay'])
p.add_argument('--audit-root',type=Path)
a=p.parse_args()
if a.stage=='verify':result=verify_public()
else:
    if a.audit_root is None:p.error('Full raw replay requires --audit-root pointing to the separately held private audit bundle. The public repository contains aggregates only.')
    from . import private_replay
    private_replay.RUN=a.audit_root.resolve()
    result=private_replay.replay_results()
print(json.dumps(result,indent=2))
