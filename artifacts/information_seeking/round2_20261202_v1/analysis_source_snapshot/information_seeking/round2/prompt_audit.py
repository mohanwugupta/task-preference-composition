"""Human-reviewable exact comprehension prompts, answer mappings and order effects."""
from pathlib import Path
from collections import defaultdict
from ..common import csv_write,freeze
from ..calibration_results import receipts

def run(root):
    root=Path(root);rows=[]
    for rec in receipts(root):
        j=rec.get('job',{})
        if not j.get('stage','').startswith('r2_comprehension'):continue
        q=j['original'];rows.append(dict(job_id=j['job_id'],question_id=q['question_id'],family=q['family'],case=q['case'],split=q['split'],format=j['format'],context=q['context'],order=q['order'],exact_prompt=j['payload']['messages'][-1]['content'],probabilities=q['p'],event_indices=q['event'],expected_answer=q['answer'],observed_answer=rec.get('answer'),correct=rec.get('answer')==q['answer'],format_valid=rec['status']=='valid'))
    assert len(rows)==1000
    csv_write(root/'results/comprehension_exact_prompt_audit_1000.csv',rows)
    groups=defaultdict(list)
    for r in rows:groups[r['split'],r['format'],r['context'],r['order'],r['case']].append(r['correct'])
    csv_write(root/'results/comprehension_by_question_case.csv',[dict(split=k[0],format=k[1],context=k[2],order=k[3],case=k[4],correct=sum(v),n=len(v),accuracy=sum(v)/len(v)) for k,v in groups.items()])
    freeze(root/'results/COMPREHENSION_SCOPE.json',dict(new_numeric_questions=1000,new_independence_questions=0,original_independence_and_unrevealed_controls_retained=True,causal_limitation='Abstract context uses X/Y/Z; evaluative context adds feature category names AND decrease/no-change/increase state names. Between-context differences cannot isolate category identity from state valence. All new formats also share an objective-not-preference instruction absent from the original question. New versus original score differences do not uniquely identify a notation effect or preference interference.',main_contains_objective_comprehension_instruction=False))

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();run(a.output)
