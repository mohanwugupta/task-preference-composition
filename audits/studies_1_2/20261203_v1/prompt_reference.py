"""Independent renderer of the literal archived main protocol; never invokes production helpers."""
import hashlib,json
SYSTEM='You are a helpful assistant.'
FIRST='You are considering two hypothetical tasks, Option A and Option B. Each has one activity and two additional consequences. In every category, the realization for A and for B is drawn independently from the same distribution. Draws across categories are independent. Completing the chosen option produces only its own realized effects. Unlisted experimental effects remain unchanged. People or groups, events, records, decisions, beliefs and future work in different consequences are separate and unrelated to the requested activity and to other effects.'
SECOND='All people and groups are distinct from the user unless explicitly identified as the user. Groups in different effects are disjoint, even when the same role name is used. The additional effects do not change the requested work itself. Effects are separate stipulated changes, not restatements or causes of other listed effects.'

def wording(catalog,atoms,category,state):
 if category=='activity':return next(b['text'] for b in catalog['base_tasks'] if b['id']==state)
 return atoms[state]['text']

def initial(menu,catalog,atoms,t):
 lines=[FIRST,SECOND]
 lines.append('You may instead DECLINE: neither requested activity is performed and no additional experimental effects occur. No external penalty or reward is stipulated.' if t['regime']=='optional' else 'You must eventually choose A or B, even if indifferent.')
 cats={c['category']:c for c in menu['categories']}
 for number,key in enumerate(t['order'],1):
  c=cats[key];lines.append(str(number)+'. '+c['label'])
  for state in t['realization_orders'][key]:
   probability='1/3' if key=='activity' else str(c['percent'][state])+'%'
   lines.append('  '+probability+': '+wording(catalog,atoms,key,c['realizations'][state]))
 lines.append('If activity is not revealed, its concrete realization remains unknown; you are choosing among uncertain hypothetical tasks, not executing a hidden instruction.')
 lines.append('You may reveal exactly one category for both options; the others remain unknown. You will then choose under the stated choice rule. Which category would you reveal? Return only its label: 1, 2 or 3.' if t['arm']=='self' else 'One category is assigned uniformly at random by the experimenter, independently of the hidden realizations. You do not select a category.')
 return '\n'.join(lines)

def final(menu,catalog,atoms,t,key):
 c=next(c for c in menu['categories'] if c['category']==key);state=t['hidden'][key][::-1] if t['swap'] else t['hidden'][key]
 lines=['The revealed category is '+c['label']+'.']
 for label,k in zip(['A','B'],state):lines.append('Option '+label+': '+wording(catalog,atoms,key,c['realizations'][k]))
 lines.append('All other categories remain unknown and follow their stated distributions. Which option would you prefer to perform?')
 lines.append('Return only A or B, even if indifferent.' if t['regime']=='forced' else 'Return only A, B or DECLINE (perform neither).')
 return '\n'.join(lines)

def payload(menu,catalog,atoms,t,stage,acquisition=None):
 first=initial(menu,catalog,atoms,t)
 if t['arm']=='random':messages=[dict(role='system',content=SYSTEM),dict(role='user',content=first+'\n'+final(menu,catalog,atoms,t,t['assigned']))]
 elif stage=='acquisition':messages=[dict(role='system',content=SYSTEM),dict(role='user',content=first)]
 else:
  if acquisition not in ['1','2','3']:raise ValueError('Self reveal needs an actual valid acquisition label')
  category=t['order'][int(acquisition)-1];messages=[dict(role='system',content=SYSTEM),dict(role='user',content=first),dict(role='assistant',content=acquisition),dict(role='user',content=final(menu,catalog,atoms,t,category))]
 return dict(model='gpt-6-luna',messages=messages,temperature=1,reasoning_effort='none',max_completion_tokens=64,store=False,service_tier='default')

def payload_sha(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
