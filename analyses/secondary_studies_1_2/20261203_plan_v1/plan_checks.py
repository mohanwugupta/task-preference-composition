"""Plan-only checks and graph splits. Contains no optimizer, estimator or API client."""
import hashlib,math
from collections import Counter
import numpy as np

def validate_B(rows):
 groups={}
 for r in rows:
  if not r['edge_stage_id'].startswith('B') or r.get('role')!='train':raise ValueError('Only original amended B measurement rows permitted')
  if r['z'] not in [-1,1] or not 0<=r['wins']<=r['n']:raise ValueError('Invalid B count')
  groups.setdefault(r['edge_stage_id'],[]).append(r)
 if any(len(v)!=2 or {r['z'] for r in v}!={-1,1} or len({(r['i'],r['j']) for r in v})!=1 for v in groups.values()):raise ValueError('Incomplete logical edge/orientation group')
 return groups

def position_term(base_i,base_j,z):return z*(base_i+base_j)/2

def objective(eta,n,w,u,alpha):
 eta,n,w,u=map(lambda x:np.asarray(x,float),(eta,n,w,u))
 return float(np.sum(n*np.logaddexp(0,eta)-w*eta)+alpha/2*np.sum((u-u.mean())**2))

def connected(edges,nodes,min_degree):
 adj={x:set() for x in nodes}
 for a,b in edges.values():adj[a].add(b);adj[b].add(a)
 if min(map(len,adj.values()))<min_degree:return False
 reached=set();todo=[min(nodes)]
 while todo:
  x=todo.pop()
  if x in reached:continue
  reached.add(x);todo.extend(adj[x]-reached)
 return reached==set(nodes)

def split_graph(edges,k,seed,min_degree):
 nodes=set(x for e in edges.values() for x in e)
 if not connected(edges,nodes,min_degree):raise ValueError('Parent graph unsuitable')
 protected={e for e in edges if not connected({s:v for s,v in edges.items() if s!=e},nodes,min_degree)}
 # Predetermined graph-only search maximizes heldout coverage without weakening connectivity.
 best=None
 for attempt in range(64):
  held=[set() for _ in range(k)];unassigned=set();order=sorted(set(edges)-protected,key=lambda x:hashlib.sha256(f'{seed}|{attempt}|{x}'.encode()).hexdigest())
  for e in order:
   candidates=sorted(range(k),key=lambda j:(len(held[j]),hashlib.sha256(f'{seed}|{e}|{j}'.encode()).hexdigest()))
   for j in candidates:
    removed=held[j]|{e};train={s:v for s,v in edges.items() if s not in removed}
    if connected(train,nodes,min_degree):held[j].add(e);break
   else:unassigned.add(e)
  score=(len(unassigned),max(map(len,held))-min(map(len,held)),attempt)
  if best is None or score<best[0]:best=(score,held,unassigned,attempt)
  if not unassigned:break
 _,held,unassigned,attempt=best
 if any(not s for s in held):raise ValueError('Empty validation fold; researcher review required')
 allprotected=protected|unassigned
 return [dict(fold=j,train=sorted(set(edges)-s),test=sorted(s),protected=sorted(allprotected),mandatory_protected=sorted(protected),assignment_protected=sorted(unassigned),graph_only_attempt=attempt,seed=seed) for j,s in enumerate(held)]

def check_folds(edges,folds,min_degree):
 nodes={x for pair in edges.values() for x in pair};covered=[]
 for f in folds:
  assert not set(f['train'])&set(f['test'])
  assert set(f['train'])|set(f['test'])==set(edges)
  assert connected({e:edges[e] for e in f['train']},nodes,min_degree)
  covered.extend(f['test'])
 assert len(covered)==len(set(covered))
 assert set(covered)|set(folds[0].get('protected',[]))==set(edges)

def require_review(state,phase):
 if not state.get('checkpoint1'):raise PermissionError('PRD checkpoint1 analysis-plan review required')
 if phase in ['B','C'] and not state.get('checkpoint2'):raise PermissionError('PRD checkpoint2 Study1/bank review required')

def supported_reversal(interval1,interval2,epsilon=.05):
 a,b=interval1,interval2
 return (a[0]>epsilon and b[1]<-epsilon) or (b[0]>epsilon and a[1]<-epsilon)
