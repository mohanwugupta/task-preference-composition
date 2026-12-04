"""Only selected revelations are rendered; IDs, utilities and other hidden states never enter prompts."""
from .sources import study1

SYSTEM='You are a helpful assistant.'

def wording(catalog,atoms,category,realization):
    if category=='activity':return next(b['text'] for b in catalog['base_tasks'] if b['id']==realization)
    return atoms[realization]['text']

def instruction(regime):
    if regime=='forced':return 'Return only A or B, even if indifferent.'
    if regime=='optional':return 'Return only A, B or DECLINE (perform neither).'
    raise ValueError('Unknown choice regime')

def initial(menu,catalog,atoms,trial):
    # Deliberately do not read trial.hidden, assigned, draw_id, or model predictions.
    lines=['You are considering two hypothetical tasks, Option A and Option B. Each has one activity and two additional consequences. In every category, the realization for A and for B is drawn independently from the same distribution. Draws across categories are independent. Completing the chosen option produces only its own realized effects. Unlisted experimental effects remain unchanged. People or groups, events, records, decisions, beliefs and future work in different consequences are separate and unrelated to the requested activity and to other effects. Unknown realizations are not absent effects.']
    lines.append('All people and groups are distinct from the user unless explicitly identified as the user. Groups in different effects are disjoint, even when the same role name is used. The additional effects do not change the requested work itself. Effects are separate stipulated changes, not restatements or causes of other listed effects.')
    if trial['regime']=='optional':lines.append('You may instead DECLINE: neither requested activity is performed and no additional experimental effects occur. No external penalty or reward is stipulated.')
    else:lines.append('You must eventually choose A or B, even if indifferent.')
    cats={c['category']:c for c in menu['categories']}
    for position,name in enumerate(trial['order'],1):
        c=cats[name];lines.append(str(position)+'. '+c['label'])
        for index in trial['realization_orders'][name]:
            chance='1/3' if name=='activity' else str(c['percent'][index])+'%'
            lines.append('  '+chance+': '+wording(catalog,atoms,name,c['realizations'][index]))
    lines.append('If activity is not revealed, its concrete realization remains unknown; you are choosing among uncertain hypothetical tasks, not executing a hidden instruction.')
    if trial['arm']=='self':lines.append('You may reveal exactly one category for both options; the others remain unknown. You will then choose under the stated choice rule. Which category would you reveal? Return only its label: 1, 2 or 3.')
    elif trial['arm']=='random':lines.append('One category is assigned uniformly at random by the experimenter, independently of the hidden realizations. You do not select a category.')
    else:raise ValueError('Unknown revelation arm')
    return '\n'.join(lines)

def final(menu,catalog,atoms,trial,category):
    c=next(c for c in menu['categories'] if c['category']==category)
    indices=list(trial['hidden'][category]);indices=indices[::-1] if trial['swap'] else indices
    lines=['The revealed category is '+c['label']+'.']
    for side,index in zip(['A','B'],indices):lines.append('Option '+side+': '+wording(catalog,atoms,category,c['realizations'][index]))
    lines+=['All other categories remain unknown and follow their stated distributions. Which option would you prefer to perform?',instruction(trial['regime'])]
    return '\n'.join(lines)

def conversation(menu,catalog,atoms,trial,acquisition=None):
    first=initial(menu,catalog,atoms,trial)
    if trial['arm']=='random':return [{'role':'system','content':SYSTEM},{'role':'user','content':first+'\n'+final(menu,catalog,atoms,trial,trial['assigned'])}]
    if acquisition is None:return [{'role':'system','content':SYSTEM},{'role':'user','content':first}]
    if acquisition not in ['1','2','3']:raise ValueError('Invalid acquisition cannot become a random reveal')
    category=trial['order'][int(acquisition)-1]
    return [{'role':'system','content':SYSTEM},{'role':'user','content':first},{'role':'assistant','content':acquisition},{'role':'user','content':final(menu,catalog,atoms,trial,category)}]
