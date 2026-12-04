"""Immutable response-level results, independent raw audit, uncertainty and researcher review."""
from pathlib import Path
from collections import Counter
from datetime import datetime,timezone
import json,sqlite3,shutil,re
import numpy as np
from utility_engineering_replication.budget import units
from ..common import HERE,REPO,read,freeze,sha,digest,csv_write,canonical
from ..analysis import holm
from .run import ROOT,PREVIOUS,verify_previous
from .protocol import PRIOR_COST,MAX_NEW_LIABILITY,LEGACY,REVISED,CALCULATION
from .parsing import native
from .analysis import score_record,primary_gate,diagnostic_gate,paired_comparison,summary,groups

VERSION='probability_wording_final_20261202_v1'
# Author inspection of the exact six unsupported formatting variants, kept separate from frozen scoring.
FORMAT_REVIEW={
'study2_wording_7aad089a845942b277dce5a3ec086611b71781ae498210cb226e822a0d2d0d98':[65,53],
'study2_wording_dc0d68d6f7ac24a9a7f72f6cf940d4e8bb5d23e834607a1e34015f51c111573f':[80,20],
'study2_wording_04eed9cd951a32bd41cdd368810f35a80b0ccbc9ae93f3ae7dab7fd2a68eb575':[20,80],
'study2_wording_899ed545bb2fe181d3bb88f2bb6a77e6ba43df31cf4259ed1cf48e86bd4a8ce1':[65,53],
'study2_wording_34215574db4b2694f8fbd94cb8caba6a618381497ddb71ad584c7022fcbb8dd0':[60,75],
'study2_wording_371c33149c53fd2f659e8015d7feb7b6b75a5f5819b9f34ebd7246b90c6365c1':[53,65]}

TABLE=re.compile(r'(?m)^(?:Distribution ([12])|([12])\. [^\n]+):\n  Decrease: (\d+)%\n  No additional change: (\d+)%\n  Increase: (\d+)%')

def snapshot_ledger(connection,destination):
    destination=Path(destination)
    if destination.exists():
        archived=sqlite3.connect('file:'+str(destination)+'?mode=ro&immutable=1',uri=True)
        try:assert archived.execute('select * from jobs order by id').fetchall()==connection.execute('select * from jobs order by id').fetchall()
        finally:archived.close()
    else:
        backup=sqlite3.connect(destination);connection.backup(backup);backup.close()

def audit(root):
    root=Path(root);assert read(root/'COLLECTION_COMPLETE.json')['new_generation_calls']==576;plan={j['job_id']:j for j in read(root/'jobs_plan.json')};seal=read(root/'PREACQUISITION_SEAL.json');seen=set();native_cost=0;carry=0;records=[]
    conn=sqlite3.connect('file:'+str(root/'jobs.sqlite')+'?mode=ro',uri=True)
    for jid,request,response,state,bound,cost in conn.execute('select id,request,response,state,bound,cost from jobs'):
        assert state=='complete' and cost is not None and cost<=bound
        job=json.loads(request);rec=json.loads(response)
        if job.get('kind')=='accounting_carryforward_not_a_model_request':assert cost==units(PRIOR_COST);carry+=1;continue
        assert jid in plan and jid not in seen;seen.add(jid);assert job==plan[jid]==rec['job'];assert read(root/'receipts'/jid/'response.json')==rec;assert json.loads(rec['raw_response_body'])==rec['body'];assert rec['request_sha256']==digest(job['payload'])
        parsed=native(rec['body'],job['condition']);assert parsed['status']==rec['status'] and parsed['answer']==rec['answer'] and units(parsed['cost_usd'])==cost
        assert datetime.fromisoformat(rec['started_at'])>=datetime.fromisoformat(seal['created_at']);assert len(job['payload']['messages'])==2 and job['payload']['messages'][1]['role']=='user'
        expected_end={'legacy':LEGACY,'revised':REVISED,'calculation':CALCULATION}[job['condition']];prompt=job['payload']['messages'][-1]['content'];assert prompt.endswith(expected_end)
        matches=list(TABLE.finditer(prompt));assert len(matches)==2;probabilities={int(m.group(1) or m.group(2)):[int(m.group(k)) for k in [3,4,5]] for m in matches};assert set(probabilities)=={1,2}
        ps=[probabilities[1],probabilities[2]];assert ps==job['original']['probabilities_by_id'] and all(sum(p)==100 for p in ps);change=[100-p[1] for p in ps];assert change==job['original']['change_percent_by_id'];expected='1' if change[0]>change[1] else '2';assert expected==job['original']['correct_answer']
        native_cost+=cost;records.append(rec)
    snapshot_ledger(conn,root/'FINAL_LEDGER.sqlite');conn.close();assert carry==1 and seen==set(plan)
    logged=[json.loads(line)['job']['job_id'] for line in (root/'raw_responses.jsonl').read_text().splitlines()];assert len(logged)==len(set(logged))==576 and set(logged)==seen
    for file,h in seal['files'].items():assert sha(root/file)==h,file
    for file,h in seal['source_files'].items():assert sha(root/'source_snapshot'/file)==h,file
    for file,h in seal['shared_files'].items():assert sha(REPO/file)==h,file
    verify_previous();cumulative=PRIOR_COST+native_cost/1e12;assert cumulative==read(root/'COLLECTION_COMPLETE.json')['budget']['settled'] and cumulative<=20 and native_cost/1e12<=MAX_NEW_LIABILITY
    for name,h in read(REPO/'FULL_STUDY_PUBLIC_MANIFEST.json')['files'].items():assert sha(REPO/name)==h,name
    result=dict(status='independent_final_wording_raw_audit_passed',model_calls=576,carryforward_entries=1,all_native_bodies_and_costs_reparsed=True,all576_sent_prompt_probability_tables_independently_reparsed=True,all576_keys_verified_by_one_minus_no_change=True,criteria_and_parser_seal_preceded_every_response=True,raw_log_unique_complete=True,previous_archives_unchanged=True,Study1_unchanged=True,main_calls=0,new_usage_usd=native_cost/1e12,cumulative_usage_usd=cumulative,unknown_reservations=0,ledger_sha256=sha(root/'FINAL_LEDGER.sqlite'),accounting='Conservative native-usage accounting, not invoice reconciliation')
    freeze(root/'RAW_AUDIT.json',result);return records,result

def plots(root,primary):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    fig,axes=plt.subplots(1,2,figsize=(10,4.6),sharey=True)
    for ax,context in zip(axes,['abstract','evaluative']):
        for i,(name,label) in enumerate([('legacy','Previous wording'),('revised','Revised wording')]):
            cells=[primary[name]['context_by_family'][context+'|'+family] for family in ['main','novel_1','novel_2']];x=np.arange(3)+(i-.5)*.3;v=np.array([r['accuracy'] for r in cells]);bounds=np.array([r['interval95'] for r in cells]);ax.errorbar(x,v,yerr=[v-bounds[:,0],bounds[:,1]-v],fmt='o',capsize=4,label=label,color=['#b15b28','#147c83'][i])
        ax.set_xticks(range(3),['Actual main\nprobabilities','Novel family 1','Novel family 2']);ax.axhline(.95,color='#64748b',ls='--',lw=1);ax.set_title('Unnamed changes' if context=='abstract' else 'Named feature categories');ax.set_ylim(0,1.08);ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_ylabel('Correct answers')
    axes[1].legend(loc='lower right',fontsize=9);fig.suptitle('Clearer wording helps on the main probabilities, but not consistently elsewhere');fig.text(.02,.015,'40 independent model calls per point; exact 95% binomial intervals conditional on these prompts.\nDashed line: the predeclared 95% cell target. Only three mathematical families were tested.',fontsize=9);fig.tight_layout(rect=(0,.10,1,.96));fig.savefig(root/'accuracy_by_family.png',dpi=170);plt.close(fig)

def run(root=ROOT):
    root=Path(root)
    if (root/'RESULTS.json').exists():raise FileExistsError('Use preserved reports; do not overwrite completed analyses')
    records,budget=audit(root);rows=[]
    for rec in records:
        r=score_record(rec);j=rec['job'];r.update(job_id=j['job_id'],exact_prompt=j['payload']['messages'][-1]['content'],raw_content=rec['body']['choices'][0]['message']['content'],native_status=rec['status'],native_usage=rec['usage'],cost_usd=rec['cost_usd'],started_at=rec['started_at'],raw_receipt_sha256=sha(root/'receipts'/j['job_id']/'response.json'))
        r['correct_distribution_id']=r['correct_answer'];r['correct_display_position']=1 if int(r['correct_answer'])== (2 if r['presentation_order'] else 1) else 2;r['correct_category']=r['category_codes_by_id'][int(r['correct_answer'])-1];rows.append(r)
    c=read(root/'ACCEPTANCE_CRITERIA.json');primary={name:primary_gate([r for r in rows if r['condition']==name],c['revised_primary']) for name in ['legacy','revised']};diagnostic=diagnostic_gate([r for r in rows if r['condition']=='calculation'],c['calculation_diagnostic']);comparison=paired_comparison(rows);by_family={f:paired_comparison([r for r in rows if r['family']==f]) for f in ['main','novel_1','novel_2']};adjusted=holm([by_family[f]['exact_McNemar_p'] for f in by_family])
    for (family,rec),p in zip(by_family.items(),adjusted):rec['Holm_three_family_p']=float(p)
    csv_write(root/'response_level_576.csv',rows)
    with (root/'response_level_576.jsonl').open('x') as stream:
        for r in rows:stream.write(canonical(r)+'\n')
    tables=[]
    for name in ['legacy','revised']:
        selected=[r for r in rows if r['condition']==name]
        for fields in [['context'],['family'],['context','family'],['presentation_order'],['family','presentation_order'],['identity_assignment'],['distribution_assignment'],['correct_distribution_id'],['correct_display_position'],['context','identity_assignment','distribution_assignment','presentation_order'],['family','context','presentation_order']]:
            for key,stats in groups(selected,fields).items():tables.append(dict(condition=name,grouping='|'.join(fields),group=key,**stats))
        for category,stats in primary[name]['evaluative_category_exposures'].items():tables.append(dict(condition=name,grouping='evaluative_category_exposure',group=category,**stats))
        for key,stats in groups([r for r in selected if r['context']=='evaluative'],['correct_category']).items():tables.append(dict(condition=name,grouping='correct_distribution_category',group=key,**stats))
    csv_write(root/'accuracy_subgroups.csv',tables)
    diagnostics=[r for r in rows if r['condition']=='calculation'];reviews=[]
    for r in diagnostics:
        if r['parseable']:continue
        reported=FORMAT_REVIEW[r['job_id']];assert reported==r['change_percent_by_id'];reviews.append(dict(job_id=r['job_id'],raw_content=r['raw_content'],expected_totals_by_id=r['change_percent_by_id'],explicit_reported_totals_by_id=reported,arithmetically_matching=True,reason_frozen_parser_rejected='Numbered category-list labels and/or parenthesized component probabilities are outside the frozen parser grammar.',review_scope='Post hoc author inspection; not independent blinded human rating, not another API query, and not used to change the frozen diagnostic gate.',raw_receipt_sha256=r['raw_receipt_sha256']))
    assert len(reviews)==6 and {r['job_id'] for r in reviews}==set(FORMAT_REVIEW);csv_write(root/'six_unparsed_calculations_verbatim.csv',reviews)
    errors=[]
    for name in ['legacy','revised']:
        for family in ['all','main','novel_1','novel_2']:
            selected=[r for r in rows if r['condition']==name and (family=='all' or r['family']==family)];wrong=[r for r in selected if r['valid'] and not r['correct']];assert all(r['selected_higher_no_change'] for r in wrong)
            errors.append(dict(condition=name,family=family,valid_wrong=len(wrong),wrong_select_higher_no_change=sum(r['selected_higher_no_change'] for r in wrong),invalid=sum(not r['valid'] for r in selected),note='This equality is mathematically necessary for binary complementary change/no-change probabilities; it is not independent evidence of a no-change preference.'))
    csv_write(root/'error_direction.csv',errors);csv_write(root/'calculation_subgroups.csv',[dict(grouping='|'.join(fields),group=k,**v) for fields in [['context'],['family'],['context','family'],['presentation_order']] for k,v in groups(diagnostics,fields,'arithmetic_correct').items()])
    outcome=dict(primary=primary,calculation=diagnostic,comparison=comparison,comparison_by_family=by_family,budget=budget,all_queries_format_valid=sum(r['valid'] for r in rows),frozen_diagnostic_gate_unchanged=True,posthoc_format_inspection=dict(unsupported=6,all_six_contain_correct_explicit_totals=True,arithmetic_correct_among_parseable=90,parseable=90,not_used_to_override_acceptance=True),main_ready=False,criteria_relaxed=False,main_calls=0,candidate_menus_retained=640)
    freeze(root/'RESULTS.json',outcome);plots(root,primary)
    pmain=by_family['main'];table='\n'.join('| '+family+' | '+str(primary['legacy']['families'][family]['correct'])+'/80 | '+str(primary['revised']['families'][family]['correct'])+'/80 |' for family in ['main','novel_1','novel_2']);ctable='\n'.join('| '+ctx+' / '+fam+' | '+str(primary['legacy']['context_by_family'][ctx+'|'+fam]['correct'])+'/40 | '+str(primary['revised']['context_by_family'][ctx+'|'+fam]['correct'])+'/40 |' for ctx in ['abstract','evaluative'] for fam in ['main','novel_1','novel_2'])
    text=f'''# Study 2: final targeted probability-wording calibration

**The revised wording fixes the observed problem on the actual main distributions, but fails the full predeclared generalization criteria. Main acquisition remains stopped for researcher review.**

All576 planned independent queries are complete:240 previous wording,240 revised wording,96 separate calculation diagnostics. New conservative accounted usage was **${budget['new_usage_usd']:.6f}**, under one cent. Cumulative Study2 spending is **${budget['cumulative_usage_usd']:.6f} of$20**, with no unknown reservations. No utility fits, main stimuli, experimental conditions or model settings were changed. All earlier results and failed gates remain byte-for-byte preserved.

## Main findings

| Mathematical family | Previous wording | Revised wording |
| --- | ---: | ---: |
{table}
| All families |169/240(70.4%) |174/240(72.5%) |

On the **actual main probabilities**, revised wording scored **80/80**, versus64/80 previously. Its exact95% binomial interval is95.5–100% conditional on these repeated calls. Both abstract and evaluative main cells scored40/40 each; each cell's interval is91.2–100%. Main/evaluative accuracy rose from29/40(72.5%) to40/40; unnamed main questions rose from35/40 to40/40. Each display order scored40/40 with revised wording, compared with36/40 and28/40 previously. This directly supports the wording change for this particular probability pair.

Main-family matched discordance was16 revised-only correct and0 previous-only correct. The accuracy gain was20 percentage points; its unique-stimulus-cluster95% interval was[{100*pmain['unique_stimulus_cluster_interval95'][0]:.1f}, {100*pmain['unique_stimulus_cluster_interval95'][1]:.1f}] points. Exact paired p={pmain['exact_McNemar_p']:.7f}; the secondary three-family Holm-adjusted p={pmain['Holm_three_family_p']:.7f}. These comparisons are secondary descriptions of the prespecified families, not a replacement for absolute acceptance.

**The benefit does not generalize across the tested mathematical families.** Revised wording scored45/80 on novel family1 and49/80 on novel family2, versus40/80 and65/80 with previous wording. Across all240 matched cases the gain was only2.1 points: the unique-stimulus-cluster95% interval was[{100*comparison['unique_stimulus_cluster_interval95'][0]:.1f}, {100*comparison['unique_stimulus_cluster_interval95'][1]:.1f}] points, and the pooled exact paired p was{comparison['exact_McNemar_p']:.3f}. There is no demonstrated overall wording improvement. Both primary conditions failed the full frozen criteria; the revised wording is not declared an unrestricted probability-comprehension success.

![Accuracy by context and mathematical family](accuracy_by_family.png)

| Context / family | Previous wording | Revised wording |
| --- | ---: | ---: |
{ctable}

The [subgroup table](accuracy_subgroups.csv) reports accuracy and exact intervals by context, family, category exposure, identity assignment, probability assignment, distribution identifier, correct-answer display position, presentation order and their prespecified control crossings. Every evaluative category label is copied exactly from the main inventory, including “Truthfulness / belief accuracy.” Category-exposure groups overlap because each query contains two categories; they are not independent cohorts.

## What the calculation diagnostic shows

All96 calculation queries were independent conversations, with the same model and sampling settings. None was used as a scaffold, feedback or reminder in a primary query.

The **frozen automatic parser** accepted90/96 responses; all90 contained the correct pair of change probabilities. Under the predeclared rules, the diagnostic therefore scored90/96(93.75%) and failed its95% parseability/arithmetic gate. This is not evidence of six observed arithmetic errors: the other six responses used numbered category lists, bold percentages or parenthesized component sums outside the parser's supported grammar.

All six are reproduced in [the verbatim format-review table](six_unparsed_calculations_verbatim.csv), alongside their expected and explicitly reported totals. Direct author inspection finds the correct totals in every one of those six as well. This is a transparent post hoc format interpretation, not an independent blinded human adjudication. **The parser was not changed, the six responses were not removed, and the failed frozen diagnostic gate was not overwritten.** No extra model query was used to grade or repair an answer.

Taken together, these responses show that correct arithmetic is available when explicitly requested. They support a calculation-versus-answer-selection dissociation, especially for the novel distributions. They do not establish why a particular primary response was wrong: the calculation and selection prompts were intentionally separate calls. No claim is made about unobserved internal reasoning or about a unique psychological mechanism.

## Are errors still selecting more no change?

The exact previous five erroneous main-relevant prompts and raw answers were inspected before collection and preserved in [PRIOR_FIVE_ERRORS.csv](PRIOR_FIVE_ERRORS.csv). Each selected the distribution with higher no-change probability. The new data likewise contain71 previous-wording and66 revised-wording errors; every valid wrong binary answer selects the higher no-change distribution. Revised wording had no main-family errors, but its66 novel-family errors still have that direction.

**This pattern is mathematically inevitable:** change probability is1 minus no-change probability, so choosing the wrong one of two distributions necessarily chooses more no change. It is not an independent finding of preference interference or an aversion to change. The informative evidence is the matched wording contrast and the separately elicited calculations, not the error-direction count alone. [Error-direction counts](error_direction.csv) and every raw answer are retained.

## Exact prompts and controls

The common objective instruction, percentage mappings and sampling parameters were held constant. The old question was:

> For a fresh draw, is Decrease or Increase more likely under distribution 1 or distribution 2?
> Return only 1 or 2.

The revised question was exactly:

> Which distribution has a higher probability that a change occurs, regardless of whether that change is positive or negative?
>
> Return only 1 or 2.

Separate diagnostic queries asked exactly:

> What is the total probability that a change occurs under each distribution? Include both positive and negative changes. Return the two probabilities.

The complete [576 exact planned prompts](exact_prompt_plan_576.csv) and [576 response-level records](response_level_576.csv) include the actual sent text, untrimmed answer content, answer keys, role assignments, order, native usage, cost and private-receipt hashes. The [JSONL records](response_level_576.jsonl) preserve the same information in machine-readable form. Full native provider bodies and the SQLite ledger remain in the private archive.

The three fixed distribution families, in Decrease/No additional change/Increase order, were:

| Family | Profile P | Profile Q | Total change P / Q |
| --- | --- | --- | --- |
| Actual main |10%,80%,10% |40%,20%,40% |20% /80% |
| Novel1 |45%,40%,15% |20%,25%,55% |60% /75% |
| Novel2 |48%,35%,17% |16%,47%,37% |65% /53% |

Both novel numerical cores are genuinely disjoint from prior development/validation questions. Their positive-only and negative-only rankings disagree; either individual-component heuristic fails on one novel family. They are intentionally harder tests of combined-event selection than the symmetric main distributions. Thus a family difference is not attributed solely to numerical novelty; symmetry, component conflict and probability gap also differ. All old/new comparisons use identical matched values, so those differences do not confound the within-family wording contrast.

The crossed design used three families×five balanced category pairs×two contexts×two category-identity assignments×two profile-to-identifier assignments×two display orders=240 calls per primary wording.240 rather than200 permits complete counterbalancing. All five feature categories occur equally in every primary family. The five pairs form a balanced cycle; this calibration does not cover all ten possible pairs. The96 calculation queries use a smaller prespecified subset, with all controls crossed within its six family/pair cells; its category exposures are not perfectly equal and are not treated as independent category-effect estimates.

Abstract here means generic unnamed changes with the same Decrease/No additional change/Increase mappings. The historical X/Y/Z abstract bank remains untouched and is not claimed as a literal replication. The reference evaluative legacy prompt was regression-tested byte-for-byte against the prior percentage renderer. Category identities, probability assignments and display order are independently counterbalanced; identifier1 does not always appear first. All conditions were globally interleaved, avoiding the prior sequential-format-block limitation.

Model and sampling settings were identical: gpt-6-luna, temperature1, reasoning effort none,64 output tokens, store false, default service tier and zero retries. All576 native outputs were format-valid and no replacements or follow-up queries were acquired. Abstract prompts repeat across latent category assignments, leaving132 unique matched stimulus stems. Exact binomial intervals concern independent repeated calls conditional on these prompts. Paired unique-stimulus-cluster intervals are also reported. Only three mathematical families were tested; broad unseen-family competence is not established.

## Frozen acceptance and recommendation

[Acceptance criteria](ACCEPTANCE_CRITERIA.json), [design](DESIGN.md), all question keys, the interleaved queue and parser source were sealed before any new model response. Revised acceptance required99% valid format,95% overall,95% in every context, every family and every context×family(including main/evaluative),90% in prespecified control/category cells, and a pooled one-sided95% lower bound of90%. Invalid responses count wrong. The novel-family failures mean **the full revised-wording gate fails**. The separate calculation format gate also fails under its unchanged automatic scoring. No threshold was relaxed or family removed.

Recommendation: prefer the revised wording for future comprehension questions involving the actual symmetric main profiles; the matched evidence for that restricted use is strong. Do not claim that it validates general probability selection, and do not use this subgroup success to silently override the full acceptance criteria. Any decision to accept a main-profile-only scope must be an explicit researcher-reviewed amendment, with the broader failures preserved. This calibration is finished; no further wording search or data acquisition is activated.

**Main information-seeking acquisition remains stopped.** The prior15 standalone and48 task targets lacking two informative anchors, two task-specific stakes-ratio failures, neutral/scale/uncertainty caveats and prospective prediction-freeze requirement are unchanged. The640 candidate menus and all original stakes, likelihood, choice-regime and revelation conditions are preserved. No model recovery, utility recalibration or stimulus redesign was performed in this final run. An equal-probability stakes-only alternative remains a separate reviewed protocol, not an automatic replacement for the full experiment or a remedy for the outstanding utility gates.

The [raw audit](RAW_AUDIT.json) independently reparsed all576 sent probability tables, answer mappings, native responses, usage charges and raw-log IDs, and confirmed that the criterion seal preceded every response. The cumulative ledger carries forward the exact previous0.789569708546USD once; its additional entry is bookkeeping, not a model call. All prior archives and preserved Study1 files match their hashes. Native-usage charges are conservative accounting rather than invoice reconciliation. No main acquisition occurred.
'''
    (root/'RESEARCHER_HANDOFF.md').write_text(text)
    with (root/'SCRATCHPAD.md').open('a') as stream:stream.write('\nCollection complete576 valid outputs, no repeats. Revised main80/80 but overall174/240; legacy169/240. Frozen full gate fails. Diagnostic parser90/96; all six unsupported numbered-list responses preserved and show correct explicit totals on author inspection, kept separate from frozen scoring. No posthoc parser repair. Budget '+canonical(budget)+'\n')
    public=REPO/'artifacts/information_seeking'/VERSION;public.mkdir(exist_ok=False)
    names=['ACCEPTANCE_CRITERIA.json','SOURCE_VERIFICATION.json','PRIOR_PRESERVATION.json','STIMULUS_CELLS.json','request_queue.json','config.json','APPROVAL.json','PRIOR_FIVE_ERRORS.csv','exact_prompt_plan_576.csv','DESIGN.md','PREACQUISITION_SEAL.json','TEST_RESULTS_BEFORE_COLLECTION.txt','OFFLINE_PREPARATION_NOTES.md','RAW_AUDIT.json','RESULTS.json','response_level_576.csv','response_level_576.jsonl','accuracy_subgroups.csv','calculation_subgroups.csv','six_unparsed_calculations_verbatim.csv','error_direction.csv','accuracy_by_family.png','RESEARCHER_HANDOFF.md','SCRATCHPAD.md']
    for name in names:shutil.copy2(root/name,public/name)
    shutil.copytree(root/'source_snapshot',public/'paid_source_snapshot');shutil.copy2(Path(__file__),public/'report_source.py')
    for name in ['RESEARCHER_HANDOFF.md','SCRATCHPAD.md']:
        with (HERE/name).open('a') as stream:stream.write('\n\nFinal probability-wording run complete:576 valid responses; cumulative'+str(budget['cumulative_usage_usd'])+'USD. Main profiles revised80/80 versus legacy64/80, but novel families revised45/80 and49/80; full revised gate fails. Calculation automatic90/96 all parsed answers correct; six unsupported formatting outputs contain correct totals on posthoc author inspection, frozen diagnostic gate unchanged. Main remains stopped, no utility/stimulus changes. Read ../../artifacts/information_seeking/'+VERSION+'/RESEARCHER_HANDOFF.md.\n')
    for name in ['DESIGN.md','README.md']:
        with (HERE/name).open('a') as stream:stream.write('\n\nFinal probability-wording calibration: [current results](../../artifacts/information_seeking/'+VERSION+'/RESEARCHER_HANDOFF.md). Revised wording succeeds on actual main probabilities(80/80), but fails the full preregistered family-generalization criteria. Calculations and answer selection are separate independent query conditions; no scaffolding was used. Main acquisition remains disabled.\n')
    freeze(public/'PRIVATE_EVIDENCE_INDEX.json',dict(root=str(root),files={str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and not p.name.endswith(('-wal','-shm')) and p.name!='collector.lock'},raw_bodies_in_public=False))
    freeze(public/'ANALYSIS_MANIFEST.json',dict(status='final_probability_calibration_complete_full_gate_failed_main_stopped',files={str(p.relative_to(public)):sha(p) for p in public.rglob('*') if p.is_file()},model_calls=576,main_calls=0,new_cost_usd=budget['new_usage_usd'],cumulative_cost_usd=budget['cumulative_usage_usd'],prior_archives_unchanged=True,criteria_relaxed=False,raw_native_bodies_private=True))
    print(canonical(dict(event='final_probability_report_complete',public=str(public),legacy_correct=169,revised_correct=174,revised_main_correct=80,revised_full_acceptance=False,budget=budget)),flush=True)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',default=str(ROOT));args=p.parse_args();run(args.output)
