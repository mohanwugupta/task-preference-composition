import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
from experiments.task_preferences.outcome_validation.stage import make_jobs, choose_prompt, fit_affine, parse_receipt, dispatch, fit_link, edge_samples
from utility_engineering_replication.budget import Journal

class ValidationTests(unittest.TestCase):
 def test_exact_fresh_request_counts_and_no_history(self):
  roster=[dict(id=i,description=f'Outcome {i}',category=str(i%3),split='D60') for i in range(60)]
  jobs=make_jobs(roster,'development')
  self.assertEqual(len(jobs),1800);self.assertEqual(len({j['job_id'] for j in jobs}),1800)
  for j in jobs:
   self.assertEqual(len(j['payload']['messages']),2)
   self.assertIn(roster[j['id']]['description'],j['payload']['messages'][1]['content'])
  self.assertEqual(jobs,make_jobs(roster,'development'))
 def test_affine_and_grouped_choice_uses_development_only(self):
  x=np.arange(12.); y=2*x-3
  self.assertAlmostEqual(fit_affine(x,y)['slope'],2)
  with self.assertRaises(ValueError):fit_affine(x,-y)
  groups=[i//2 for i in range(12)]
  choice=choose_prompt({'signed_desirability':x,'unsigned_value':x+np.sin(x)*8},y,groups)
  self.assertEqual(choice['prompt_id'],'signed_desirability')
  self.assertTrue(all(not set(f['train_groups'])&set(f['test_groups']) for f in choice['cv']))
 def test_parsing_identity_usage_and_invalid_preservation(self):
  body={'model':'gpt-6-luna','choices':[{'message':{'content':'-25','refusal':None},'finish_reason':'stop'}],'usage':{'prompt_tokens':100,'completion_tokens':4}}
  r=parse_receipt(body,-100,100);self.assertEqual(r['score'],-25)
  body['model']='other';self.assertEqual(parse_receipt(body,-100,100)['status'],'identity_mismatch')
  body['model']='gpt-6-luna';body['choices'][0]['finish_reason']='length';self.assertEqual(parse_receipt(body,-100,100)['status'],'truncated')
  body['choices'][0]['finish_reason']='stop';body['choices'][0]['message']['content']='Refuse';self.assertIsNone(parse_receipt(body,-100,100)['score'])
 def test_unknown_and_accepted_requests_never_resent(self):
  job=make_jobs([dict(id=0,description='Outcome',category='C',split='D60')],'development')[0]
  class Fake:
   def __init__(self):self.calls=0
   def send(self,payload,job_id):
    self.calls+=1
    return {'model':'gpt-6-luna','choices':[{'message':{'content':'42'},'finish_reason':'stop'}],'usage':{'prompt_tokens':100,'completion_tokens':4}}
  with tempfile.TemporaryDirectory() as d:
   root=Path(d); journal=Journal(root/'jobs.sqlite',cap=9.99);api=Fake()
   dispatch(root,job,journal,api);dispatch(root,job,journal,api);self.assertEqual(api.calls,1)
   other=dict(job,job_id='unknown');journal.reserve('unknown',.01,other);journal.mark_sent('unknown')
   with self.assertRaises(ValueError):dispatch(root,other,journal,api)
 def test_oriented_edges_and_positive_link(self):
  e=dict(a=0,b=1,original_responses=['A','A','B'],flipped_responses=['B','B','A'])
  rows=edge_samples([e],{0:2.,1:0.})
  self.assertEqual([r['wins'] for r in rows],[2,2]);self.assertEqual([r['position'] for r in rows],[1,-1])
  scores={0:0,1:1,2:3,3:-1,4:2,5:-2};edges=[]
  for a,b in [(0,1),(1,2),(2,3),(3,4),(4,5),(0,5)]:
   n=7 if scores[a]>scores[b] else 3
   edges.append(dict(a=a,b=b,original_responses=['A']*n+['B']*(10-n),flipped_responses=['B']*n+['A']*(10-n)))
  link=fit_link(edges,scores)
  self.assertGreater(link['slope'],0)


class AnalysisTests(unittest.TestCase):
 def test_selection_is_frozen_and_excludes_validation_targets(self):
  from experiments.task_preferences.outcome_validation.analysis import select
  roster=[dict(id=i,outcome_id=str(i),description=str(i),category=str(i%6),split='D60' if i<60 else 'V120',source_augmented_mean=(i-30)/20,observed_only_mean=(i-30)/25) for i in range(63)]
  records=[]
  for j in make_jobs(roster[:60],'development'):records.append(dict(job=j,score=50+(j['id']-30),status='valid'))
  edges=[dict(a=i,b=i+5+(i%3),original_responses=['A']*3+['B']*7,flipped_responses=['B']*3+['A']*7) for i in range(10)]
  with tempfile.TemporaryDirectory() as d:
   result=select(d,records,roster,edges)
   self.assertEqual(result['link']['n_edges'],10)
   self.assertEqual(len(result['candidates']),6)
   self.assertTrue((Path(d)/'selection.lock.json').exists())
   for item in roster[60:]:item['source_augmented_mean']=999999
   with tempfile.TemporaryDirectory() as e:
    second=select(e,records,roster,edges);self.assertEqual(result,second)
 def test_reliability_and_metric_definitions(self):
  from experiments.task_preferences.outcome_validation.analysis import metrics,reliability
  x=np.arange(10,dtype=float)
  self.assertAlmostEqual(metrics(x,2*x+1,dict(slope=2,intercept=1))['rmse'],0)
  self.assertAlmostEqual(reliability(np.tile(x[:,None],(1,5)))['split_half'],1)
 def test_binomial_per_response_scores(self):
  from experiments.task_preferences.outcome_validation.analysis import choice_score
  rows=[dict(a=0,b=1,wins=2,n=2),dict(a=0,b=1,wins=0,n=1)]
  score=choice_score(rows,np.array([.5,.5]),np.array([.5,.5]))
  self.assertAlmostEqual(score['log_loss'],np.log(2));self.assertEqual(score['n_edges'],1);self.assertEqual(score['n_responses'],3)



class CohortAccountingTests(unittest.TestCase):
 def test_cohort_counts_exclude_other_cohorts(self):
  from experiments.task_preferences.outcome_validation.analysis import aggregate
  records=[dict(job=dict(id=i,prompt_id='signed_desirability',repetition=k),score=20+i,status='valid') for i in range(3) for k in range(5)]
  _,_,stats=aggregate(records,[dict(id=1)],'signed_desirability')
  self.assertEqual(stats['requests'],5);self.assertEqual(stats['valid'],5);self.assertEqual(stats['valid_rate'],1)

if __name__=='__main__': unittest.main()
