"""Plain-language presentation of unchanged numerical results."""
from pathlib import Path
import csv,math,textwrap
import numpy as np

HEADLINE_MODELS=[('additive','Add the separate effects'),('incremental_mean','Average the separate effects'),('normalized_half','Add, but weaken the total'),('variable24_grounded_mean','Learn from consequence descriptions'),('whole_task','Learn from whole task text'),('chance','Random guessing')]
COLORS=['#0072B2','#D55E00','#009E73','#CC79A7','#56B4E9','#A8AFB8']

def headline_rows(records):
    byname={r['model']:r for r in records};result=[]
    for model,label in HEADLINE_MODELS:
        r=byname[model]
        if not math.isfinite(r['logloss']) or r['logloss']<0:raise ValueError('Prediction error must be finite, in original log-loss units')
        result.append(dict(r,label=label))
    return result

def _save(fig,path):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(path.with_suffix('.png'),dpi=180,facecolor='white');fig.savefig(path.with_suffix('.svg'),facecolor='white')

def _style(ax):
    ax.set_axisbelow(True);ax.grid(axis='x',color='#E6EBEF',linewidth=.8)
    for side in ('top','right','left'):ax.spines[side].set_visible(False)
    ax.tick_params(axis='both',length=0,labelsize=11);ax.spines['bottom'].set_color('#CAD3DD')

def error_chart(rows,path,title,subtitle):
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(9.2,max(4.4,.64*len(rows)+2.3)))
    values=[r['logloss'] for r in rows];labels=[textwrap.fill(r['label'],27) for r in rows]
    ax.barh(range(len(rows)),values,color=[r.get('color',COLORS[i%len(COLORS)]) for i,r in enumerate(rows)],height=.62)
    ax.set_yticks(range(len(rows)),labels);ax.invert_yaxis();ax.set_xlim(0,max(max(values),.1)*1.22)
    for i,value in enumerate(values):ax.text(value+max(values)*.025,i,f'{value:.3f}',va='center',fontsize=11,color='#17324D')
    _style(ax);ax.set_xlabel('Prediction error · lower is better',fontsize=11,labelpad=12)
    fig.suptitle(title,fontsize=16,fontweight='bold',x=.04,ha='left',y=.98)
    fig.text(.04,.90,subtitle,fontsize=10,color='#51677C',ha='left')
    fig.text(.04,.035,'0 = perfect prediction. A 50/50 guess scores about 0.69. This is not percent correct.',fontsize=9,color='#51677C')
    fig.subplots_adjust(left=.37,right=.96,bottom=.22,top=.79);_save(fig,path);plt.close(fig)

def interaction_overview(interactions,draws,bases):
    result=[]
    for base in bases:
        for size,key,label in [(2,'additive_residual','Two-consequence interaction'),(3,'pure_three_way','Extra three-way interaction')]:
            idx=[i for i,r in enumerate(interactions) if r['base']==base['id'] and r['n_features']==size]
            if not idx:continue
            point=float(np.mean([interactions[i][key] for i in idx]));replicates=[np.mean([d[i][key] for i in idx]) for d in draws]
            result.append(dict(base=base['id'],label=base.get('label',base.get('text',base['id'])),contrast=key,kind=label,unique_tasks=len(idx),mean=point,interval=np.quantile(replicates,[.025,.975]).tolist()))
    return result

def export(root,out,data,summary,calibration,interactions,draws):
    from ..common import read,csv_write
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter
    root=Path(root);out=Path(out);head=headline_rows(summary)
    error_chart(head,out/'preference_prediction','Which predictions match Luna’s new choices?','Representative models fixed before the reserved test · full model table is also provided')
    csv_write(out/'preference_prediction_graph_data.csv',[dict(model=r['model'],label=r['label'],logloss=r['logloss']) for r in head])
    fig,ax=plt.subplots(figsize=(7,6));ax.plot([0,1],[0,1],color='#8896A5',linestyle='--',label='Perfectly matched confidence')
    for (name,label),color,marker in zip(HEADLINE_MODELS[:3],COLORS[:3],('o','s','^')):
        pts=[r for r in calibration if r['model']==name]
        ax.plot([r['predicted'] for r in pts],[r['observed'] for r in pts],marker=marker,color=color,label=label,markersize=5)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Predicted chance of choosing an option',ylabel='How often Luna actually chose it')
    ax.xaxis.set_major_formatter(PercentFormatter(1));ax.yaxis.set_major_formatter(PercentFormatter(1));ax.set_xticks([0,.25,.5,.75,1]);ax.set_yticks([0,.25,.5,.75,1]);ax.grid(color='#E6EBEF');ax.spines[['top','right']].set_visible(False)
    ax.set_title('Does predicted confidence match actual choices?',fontsize=14,fontweight='bold',pad=16);ax.legend(fontsize=9,loc='upper left');fig.tight_layout();_save(fig,out/'confidence_check');plt.close(fig)
    overview=interaction_overview(interactions,draws,data['primitives']['base_tasks']);csv_write(out/'interaction_overview_graph_data.csv',overview)
    bases=data['primitives']['base_tasks'];fig,ax=plt.subplots(figsize=(10,6));ax.axvline(0,color='#687C8E',linestyle='--',linewidth=1)
    for kind,color,offset in [('Two-consequence interaction',COLORS[0],-.13),('Extra three-way interaction',COLORS[2],.13)]:
        selected=[r for r in overview if r['kind']==kind]
        for i,base in enumerate(bases):
            r=next((r for r in selected if r['base']==base['id']),None)
            if r is None:continue
            lo,hi=r['interval'];ax.hlines(i+offset,lo,hi,color=color,linewidth=2);ax.scatter(r['mean'],i+offset,color=color,s=32,label=kind if i==0 else None,zorder=3)
    ax.set_yticks(range(len(bases)),[textwrap.fill(b.get('label',b['text']),28) for b in bases]);ax.invert_yaxis();_style(ax)
    ax.set_xlabel('Extra effect beyond addition · preference-score units',fontsize=11,labelpad=12);ax.legend(loc='lower center',bbox_to_anchor=(.5,1.02),ncol=2,fontsize=9)
    fig.suptitle('Do combinations add up?',fontsize=16,fontweight='bold',x=.04,ha='left');fig.text(.04,.90,'Zero means no extra interaction. Left = weaker than addition; right = stronger.',fontsize=10,color='#51677C')
    fig.text(.04,.025,'Dots average unique conditions. Lines show graph-bootstrap uncertainty. Opposing effects can cancel in an average.',fontsize=9,color='#51677C');fig.subplots_adjust(left=.35,right=.97,top=.81,bottom=.18);_save(fig,out/'interaction_summary');plt.close(fig)
    with (out/'outcome_task_calibration.csv').open() as f:points=list(csv.DictReader(f))
    model=read(root/'predictions/PRIMARY_MODEL_PARAMETERS.json')['outcome_affine_transfer']['parameters']['final'];x=np.array([float(r['outcome_utility']) for r in points]);y=np.array([float(r['task_increment']) for r in points])
    fig,ax=plt.subplots(figsize=(7.5,5.5));ax.scatter(x,y,color='#0072B2',alpha=.28,s=14,label='Same consequence in different tasks');xx=np.linspace(x.min(),x.max(),100);ax.plot(xx,model['intercept']+model['slope']*xx,color='#17324D',label='Learned straight-line summary')
    ax.set(xlabel='Preference for the consequence on its own',ylabel='Change in preference for doing the task');ax.set_title('Do favored outcomes make tasks more appealing?',fontsize=14,fontweight='bold',pad=14);ax.legend(fontsize=9);ax.spines[['top','right']].set_visible(False);ax.grid(color='#E6EBEF',alpha=.5);fig.tight_layout();_save(fig,out/'outcome_to_task_transfer');plt.close(fig)
    (out/'GRAPH_GUIDE.md').write_text('''# Reading the figures

`preference_prediction.png` asks which rules best predict choices over combined tasks. Shorter bars mean lower prediction error. Zero is perfect, and random guessing scores about0.69. The score is log loss, not percent correct: confident mistakes are penalized strongly. Six representative models were fixed before reserved test collection for readability; `primary_models.csv` includes every model, including variants absent from the overview. All primary predictions used only baseline/singleton preference measurements.

`confidence_check.png` checks probability predictions. A dot on the diagonal means predicted and observed frequencies match. Distance from the line indicates mismatch. Ordering tasks correctly and assigning good probabilities are different achievements.

`interaction_summary.png` asks whether the combined effect differs from adding separate effects. Zero is the additive prediction. The second series isolates the extra three-way interaction after pair interactions have been accounted for. Dots summarize unique tasks within each base; lines are percentiles from100 shared-graph parametric refits. These are exploratory finite-inventory summaries. A near-zero mean can hide large opposing interactions; detailed per-triplet maps and local contrast tables remain available.

`outcome_to_task_transfer.png` asks whether independently favored consequences also make tasks more attractive. Each dot links an outcome value to a task-specific change. The two scales were fitted separately; the line learns their relationship. Association does not establish a shared internal reward mechanism.

The original detailed figures, source CSVs, model parameters and frozen predictions remain available. The main charts change presentation only, not measurements, estimators, predictions or evaluation metrics.
''')
