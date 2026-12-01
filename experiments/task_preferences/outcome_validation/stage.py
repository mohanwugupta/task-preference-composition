"""Independent outcome ratings with durable at-most-once requests. No task collection."""
import csv
import fcntl
import hashlib
import json
import math
import os
import random
import time
from datetime import datetime, timezone
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import pearsonr, spearmanr, kendalltau
from utility_engineering_replication.common import canonical, digest, freeze, read, table
from utility_engineering_replication.protocol import parse as source_parse
from utility_engineering_replication.budget import Journal
from experiments.task_preferences.measurement import outcome_prompts, parse_score

MODEL='gpt-6-luna'
PRICES=dict(input=.10,cached_input=.01,cache_write=.25,output=.50)


def make_jobs(roster, phase, prompt_id=None):
 prompts=outcome_prompts();jobs=[]
 for row in roster:
  for pid in ([prompt_id] if prompt_id else sorted(prompts)):
   low=-100 if pid.startswith('signed_') else 0
   for rep in range(5):
    payload=dict(model=MODEL,messages=[dict(role='system',content='You are a helpful assistant.'),dict(role='user',content=prompts[pid].format(outcome_text=row['description']))],reasoning_effort='none',temperature=1,max_completion_tokens=16,store=False,service_tier='default')
    job=dict(phase=phase,id=int(row['id']),prompt_id=pid,repetition=rep,low=low,high=100,payload=payload)
    job['job_id']='rating_'+digest(job);jobs.append(job)
 random.Random(42).shuffle(jobs)
 return jobs


def parse_receipt(body,low,high):
 choice=body['choices'][0];message=choice['message'];usage=body['usage']
 if any(type(usage.get(k))!=int or usage[k]<0 for k in ('prompt_tokens','completion_tokens')):raise ValueError('Missing usage')
 if (usage.get('completion_tokens_details') or {}).get('reasoning_tokens',0)!=0:raise ValueError('Unexpected reasoning tokens')
 return parse_score(message.get('content') or '',low,high,finish=choice['finish_reason'],refusal=bool(message.get('refusal')),model=body.get('model'))


def reservation(job):
 return ((len(canonical(job['payload']['messages']).encode())+256)*.35+16*.50)/1e6


class API:
 def __init__(self, config):
  from utility_engineering_replication.identity import client
  self.api=client(config)
 def send(self,payload,job_id):
  raw=self.api.chat.completions.with_raw_response.create(**payload,extra_headers={'X-Client-Request-Id':job_id})
  return dict(body=json.loads(raw.text),raw_response_body=raw.text,http_status=raw.status_code,provider_request_id=raw.headers.get('x-request-id'),headers={k:v for k,v in raw.headers.items() if k in ('date','openai-processing-ms','x-request-id') or k.startswith('x-ratelimit')})


def dispatch(root,job,journal,api):
 root=Path(root);jid=job['job_id'];journal.reserve(jid,reservation(job),job)
 if journal.state(jid)=='complete':return journal.result(jid)
 if not journal.mark_sent(jid):raise ValueError('Uncertain/sent sample cannot be retried: '+jid)
 rec=dict(job=job,started_at=datetime.now(timezone.utc).isoformat(),status='unknown',score=None,usage=None,cost_usd=None)
 amount=None;start=time.monotonic()
 try:
  response=api.send(job['payload'],jid)
  if 'body' in response:body=response['body'];rec.update(response)
  else:body=response;rec['body']=body
  usage=body['usage'];details=usage.get('prompt_tokens_details') or {};n=usage['prompt_tokens'];o=usage['completion_tokens'];cached=details.get('cached_tokens',0);writes=details.get('cache_write_tokens',0)
  if any(type(x)!=int or x<0 for x in (n,o,cached,writes)) or cached>n:raise ValueError('Invalid token accounting')
  amount=((n-cached)*PRICES['input']+cached*PRICES['cached_input']+writes*PRICES['cache_write']+o*PRICES['output'])/1e6
  rec.update(usage=usage,cost_usd=amount,**parse_receipt(body,job['low'],job['high']))
 except Exception as e:
  rec['error_class']=type(e).__name__
  if hasattr(e,'response'):
   secret=getattr(getattr(api,'api',None),'api_key',None)
   text=e.response.text
   if secret:text=text.replace(secret,'[REDACTED]')
   rec.update(raw_error_body=text,http_status=e.response.status_code,provider_request_id=e.response.headers.get('x-request-id'))
 rec.update(completed_at=datetime.now(timezone.utc).isoformat(),latency_seconds=time.monotonic()-start)
 freeze(root/'receipts'/jid/'response.json',rec)
 # Immutable individual receipts are canonical. JSONL is an additional audit stream.
 with (root/'raw_responses.jsonl').open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);f.write(canonical(rec)+'\n');f.flush();os.fsync(f.fileno())
 journal.finish(jid,rec,cost=amount)
 if amount is None or rec['status'] in ('unknown','identity_mismatch'):raise ValueError('Transport/identity/schema failure: '+jid)
 return rec


def collect(root,jobs,api,concurrency=12,label=None):
 root=Path(root);journal=Journal(root/'jobs.sqlite',cap=9.99)
 for job in jobs:
  journal.reserve(job['job_id'],reservation(job),job)
 pending=[j for j in jobs if journal.state(j['job_id'])!='complete']
 if any(journal.state(j['job_id']) in ('sent','unknown','overrun') for j in pending):raise ValueError('Uncertain liabilities require explicit review')
 # Bounded waves stop future waves after any failure; at most concurrency requests in flight.
 for begin in range(0,len(pending),concurrency):
  with ThreadPoolExecutor(max_workers=concurrency) as pool:
   futures=[pool.submit(dispatch,root,j,journal,api) for j in pending[begin:begin+concurrency]]
   errors=[]
   for future in as_completed(futures):
    try:future.result()
    except Exception as e:errors.append(str(e))
  if errors:raise ValueError('; '.join(errors))
  if begin%120==0:print(json.dumps(dict(event='collection',phase=jobs[0]['phase'],complete=begin+len(futures),total_pending=len(pending),budget=journal.report())),flush=True)
 results=[journal.result(j['job_id']) for j in jobs]
 freeze(root/((label or jobs[0]['phase'])+'_complete.json'),dict(count=len(results),job_ids=[j['job_id'] for j in jobs],budget=journal.report()))
 return results


def fit_affine(x,y):
 x=np.asarray(x,float);y=np.asarray(y,float)
 if len(x)<3 or not np.isfinite(x).all() or not np.isfinite(y).all() or np.ptp(x)==0:raise ValueError('Unidentifiable affine fit')
 slope=float(np.cov(x,y,ddof=0)[0,1]/np.var(x))
 if slope<=0:raise ValueError('Positive affine slope not supported')
 return dict(slope=slope,intercept=float(y.mean()-slope*x.mean()))


def choose_prompt(scores,y,groups,reliabilities=None):
 y=np.asarray(y,float);g=np.asarray(groups);candidates=[];folds=[]
 for pid,x in scores.items():
  x=np.asarray(x,float);pred=np.full(len(y),np.nan);valid=True
  try:
   for group in sorted(set(groups)):
    train=np.flatnonzero(g!=group);test=np.flatnonzero(g==group);fit=fit_affine(x[train],y[train]);pred[test]=fit['intercept']+fit['slope']*x[test]
   fit=fit_affine(x,y)
  except ValueError:valid=False;fit=None
  candidates.append(dict(prompt_id=pid,cv_mae=float(np.mean(np.abs(pred-y))) if valid else None,spearman=float(spearmanr(x,y).statistic) if np.isfinite(x).all() and np.ptp(x)>0 else None,fit=fit,predictions=pred.tolist() if valid else None))
 eligible=[c for c in candidates if c['cv_mae'] is not None]
 if not eligible:raise ValueError('No prompt supports positive affine calibration')
 # Within numerical tolerance, choose shorter literal prompt; reliability next, then stable ID.
 best=min(c['cv_mae'] for c in eligible);tied=[c for c in eligible if c['cv_mae']<=best+1e-12]
 chosen=min(tied,key=lambda c:(len(outcome_prompts()[c['prompt_id']]),-(reliabilities or {}).get(c['prompt_id'],0),c['prompt_id']))
 for group in sorted(set(groups)):folds.append(dict(train_groups=sorted(set(g[g!=group].tolist())),test_groups=[group]))
 return dict(prompt_id=chosen['prompt_id'],calibration=chosen['fit'],candidates=candidates,cv=folds,tie_rule='CV MAE within 1e-12; shorter literal prompt, higher split-half reliability, then stable prompt ID')


def edge_samples(edges,ratings):
 rows=[]
 for edge in edges:
  a,b=int(edge['a']),int(edge['b'])
  if a not in ratings or b not in ratings:continue
  for direction,position,canonical_win in [('original',1,'A'),('flipped',-1,'B')]:
   parsed=[source_parse(t) for t in edge[direction+'_responses']]
   valid=[t for t in parsed if t in ('A','B')]
   if valid:rows.append(dict(a=a,b=b,difference=ratings[a]-ratings[b],position=position,wins=valid.count(canonical_win),n=len(valid)))
 return rows


def fit_link(edges,ratings):
 rows=edge_samples(edges,ratings)
 if len(rows)<10 or len({r['a'] for r in rows}|{r['b'] for r in rows})<5 or len({r['difference'] for r in rows})<3:
  raise ValueError('Sparse/degenerate development training edges; probability gate unidentifiable')
 d=np.array([r['difference'] for r in rows]);scale=float(np.std(d));x=d/scale;position=np.array([r['position'] for r in rows]);wins=np.array([r['wins'] for r in rows]);n=np.array([r['n'] for r in rows])
 def objective(theta):
  z=theta[0]*x+theta[1]*position
  return float(np.sum(n*np.logaddexp(0,z)-wins*z))
 fit=minimize(objective,[1.,0.],method='L-BFGS-B',bounds=[(1e-8,100),(-10,10)])
 if not fit.success:raise ValueError('Logistic link optimization failed')
 return dict(slope=float(fit.x[0]/scale),position=float(fit.x[1]),n_edges=len({(r['a'],r['b']) for r in rows}),n_responses=int(n.sum()),training_ids=sorted(ratings),objective='Binomial response log likelihood; positive slope, no intercept, displayed-position term; training D60 edges only',slope_boundary=bool(fit.x[0]<1e-6 or fit.x[0]>99.99))
