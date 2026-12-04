"""Plain-language scientific figures from saved tables only."""
import os
os.environ.setdefault('MPLCONFIGDIR','/private/tmp/secondary_study2_mpl')
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from context import *
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
LABEL={'category':'Category and display position','category_magnitude':'Add measured magnitude','category_voi':'Add optimal decision value','category_behavior':'Add noisy decision value','combined':'Combined evaluative/decision model','independently_revised_EU':'Independent expected utility','zero_position_EU':'Expected utility; zero position','EU_train_position':'Expected utility; fitted position','tie_sensitive':'Expected utility; tie/default fit','revealed_only':'Use revealed information only','worst_case':'Worst-case weighting','probability_weighting':'Probability weighting','reference_dependent':'Loss/gain weighting','revelation_overweighting':'Revelation overweighting','position_only':'Position only'}

def run():
 out=HERE/'figures';out.mkdir(exist_ok=True);registry=[]
 def finish(fig,name,source,scope):
  fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=160);fig.savefig(out/(name+'.svg'));plt.close(fig);registry.append(dict(figure=name,png='figures/'+name+'.png',source=source,script='figures.py',scope=scope))
 utility=read(HERE/'results/UTILITY_REVISION_LEDGER.json');fig,axs=plt.subplots(1,2,figsize=(10,4))
 for ax,scale,label in zip(axs,['A','B'],['Standalone outcomes','Single-consequence tasks']):
  rr=[r for r in utility if r['scale']==scale];a=np.array([r['original'] for r in rr]);b=np.array([r['revised'] for r in rr]);ax.scatter(a,b,s=18,alpha=.65);lo=min(a.min(),b.min());hi=max(a.max(),b.max());ax.plot([lo,hi],[lo,hi],':',color='gray');ax.set(xlabel='Original calibrated utility',ylabel='Revised calibrated utility',title=label)
 finish(fig,'B01_utility_revision','results/UTILITY_REVISION_LEDGER.json','25new/neutral A targets and150new/neutral B targets;scales anchored independently;not cardinal truth')
 ledger=read(HERE/'results/INFORMATION_PRIORITY_LEDGER.json');fig,axs=plt.subplots(1,2,figsize=(11,4.5));catlabels={c['id']:c['label'] for c in read(STIM/'catalog.json')['categories']};cats=['U','P','H','T','R'];colors=plt.cm.tab10(np.arange(5))
 for cat,color in zip(cats,colors):
  rr=[r for r in ledger if r['regime']=='forced' and r['category']==cat];xx=np.array([r['magnitude'] for r in rr]);yy=np.array([r['request_probability'] for r in rr]);axs[0].scatter(xx.mean(),yy.mean(),label=catlabels[cat],color=color,s=55);centerx=xx-xx.mean();centery=yy-yy.mean();cuts=np.unique(np.quantile(centerx,[0,.25,.5,.75,1]));bins=np.digitize(centerx,cuts[1:-1]);a=[];b=[]
  for group in np.unique(bins):a.append(centerx[bins==group].mean());b.append(centery[bins==group].mean())
  axs[1].plot(a,b,'o-',color=color,label=catlabels[cat])
 axs[0].set(xlabel='Mean measured evaluative magnitude',ylabel='Share of valid information requests',title='Between-category association');axs[1].axhline(0,color='gray',ls=':');axs[1].set(xlabel='Magnitude relative to category average',ylabel='Request share relative to category average',title='Within-category association');axs[1].legend(title='Consequence category',fontsize=8)
 finish(fig,'B02_magnitude_and_priority','results/INFORMATION_PRIORITY_LEDGER.json','Forced-choice self-selected requests;descriptive associations,not independent binary regressions;activity omitted from consequence-scale plot')
 folds=read(HERE/'results/INFORMATION_AGGREGATE_SCORES.json');fig,axs=plt.subplots(1,2,figsize=(12,4.5));models=['category','category_magnitude','category_voi','category_behavior','combined']
 for ax,reg in zip(axs,['forced','optional']):
  rr={r['model']:r for r in folds if r['setting']=='primary_mixture' and r['scheme']=='pair' and r['regime']==reg};values=[rr[m]['logloss'] for m in models];ax.scatter(values,range(len(models)),c=['#888888','#4d8ca8','#759b77','#ad9d64','#345a84'],s=65);ax.set_yticks(range(len(models)),[LABEL[m] for m in models]);
  for k,v in enumerate(values):ax.annotate(f'{v:.3f}',(v,k),xytext=(6,0),textcoords='offset points',va='center',fontsize=9)
  ax.invert_yaxis();ax.set(xlabel='Held-out log loss (lower is better)',title='Forced choice' if reg=='forced' else 'Choice includes decline');ax.set_xlim(.88,1.08)
 finish(fig,'B03_information_prediction','results/INFORMATION_AGGREGATE_SCORES.json','Same original10pair-heldout folds;32independent calibration-draw mixture;unseen pairings of known categories,not unseen categories')
 contrasts=read(HERE/'results/FOUR_INFORMATION_COMPARISONS.json');fig,ax=plt.subplots(figsize=(8,4.5));labels=['Magnitude beyond uncertainty/harm/VOI','VOI beyond magnitude/uncertainty/harm','Noisy instead of optimal decision value','Magnitude × likelihood interaction']
 for i,r in enumerate(contrasts):
  lo,hi=r['linked_block_percentiles'];ax.plot([-hi,-lo],[i,i],color='#3c718b',lw=3);ax.plot(-r['loss_difference'],i,'o',color='#263e55')
 ax.axvline(0,color='black',lw=1);ax.axvspan(-.005,.005,color='gray',alpha=.12,label='±.005 practical-resolution reference');ax.set(yticks=range(4),yticklabels=labels,xlabel='Held-out loss improvement (positive is better)',title='Which account adds information beyond its competitors?');ax.invert_yaxis();ax.legend(fontsize=8)
 finish(fig,'B04_incremental_predictions','results/FOUR_INFORMATION_COMPARISONS.json','1000linked-hidden-draw block percentiles;fixed training fits;not validated population confidence coverage')
 corr=read(HERE/'results/PREDICTOR_CORRELATIONS.json');names=['magnitude','range','entropy','variance','harm','voi','behavior_value'];short=['Magnitude','Range','Uncertainty','Variance','Harm','Optimal value','Noisy value'];mat=np.eye(7)
 for r in corr:
  if r['regime']=='forced' and r['subset']=='consequences' and r['Pearson'] is not None:mat[names.index(r['first']),names.index(r['second'])]=mat[names.index(r['second']),names.index(r['first'])]=r['Pearson']
 fig,ax=plt.subplots(figsize=(8,6));im=ax.imshow(mat,vmin=-1,vmax=1,cmap='RdBu_r');ax.set(xticks=range(7),xticklabels=short,yticks=range(7),yticklabels=short,title='Different model names can track similar menu properties');plt.setp(ax.get_xticklabels(),rotation=45,ha='right')
 for i in range(7):
  for j in range(7):ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center',color='white' if abs(mat[i,j])>.65 else 'black',fontsize=9)
 fig.colorbar(im,ax=ax,label='Predictor correlation');finish(fig,'B05_predictor_overlap','results/PREDICTOR_CORRELATIONS.json','All640menus,consequence alternatives,forced regime;correlation does not identify a mechanism;mathematical aliases separately checked')
 dispositions=read(HERE/'results/FINAL_CHOICE_DISPOSITIONS.json');fig,axs=plt.subplots(1,2,figsize=(10,4.5));labels=['Forced/self','Forced/random','Optional/self','Optional/random']
 for ax,equal,title in zip(axs,['True','False'],['Same revealed realization','Different revealed realizations']):
  rr=[next(r for r in dispositions if r['regime']==reg and r['arm']==arm and r['group']=='equal_codes' and r['label']==equal) for reg,arm in [('forced','self'),('forced','random'),('optional','self'),('optional','random')]];vals=np.array([[r[c]/r['valid'] for r in rr] for c in ['A','B','DECLINE']]);bottom=np.zeros(4)
  for k,(lab,color) in enumerate([('A','#577f9e'),('B','#9eaab1'),('Decline','#9baf8b')]):ax.bar(range(4),vals[k],bottom=bottom,color=color,label=lab);bottom+=vals[k]
  ax.set(xticks=range(4),xticklabels=labels,ylim=(0,1),ylabel='Share of valid final responses',title=title);plt.setp(ax.get_xticklabels(),rotation=30,ha='right');ax.axhline(.5,color='gray',ls=':')
 axs[1].legend(fontsize=8);finish(fig,'C01_ties_and_position','results/FINAL_CHOICE_DISPOSITIONS.json','Valid conditional response proportions;planned/invalid/missing counts separately retained;optional decline shares not hidden')
 scores=read(HERE/'results/CHOICE_AGGREGATE_SCORES.json');fig,axs=plt.subplots(2,2,figsize=(12,8));models=['independently_revised_EU','zero_position_EU','EU_train_position','tie_sensitive','revealed_only','worst_case','probability_weighting','reference_dependent']
 for ax,(reg,arm) in zip(axs.ravel(),[('forced','self'),('forced','random'),('optional','self'),('optional','random')]):
  rr={r['model']:r for r in scores if r['scheme']=='pair' and r['regime']==reg and r['arm']==arm};ax.barh([LABEL[m] for m in models],[rr[m]['logloss'] for m in models],color=['#5d7d96','#849ba7','#3c718b','#be9255']+['#909f91']*4);ax.invert_yaxis();ax.set(xlabel='Held-out log loss (lower is better)',title=reg.capitalize()+' / '+('self-selected revelation' if arm=='self' else 'randomized revelation'))
 finish(fig,'C02_choice_accounts','results/CHOICE_AGGREGATE_SCORES.json','Same heldout menu groups;trained position and alternative parameters retrospective;independent expected utility remains frozen reference;tie parameters weakly identified in forced cells')
 rr=[r for r in dispositions if r['regime']=='forced' and r['group']=='utility_difference_bin'];fig,axs=plt.subplots(1,2,figsize=(10,4.5));blabels=['≤1e−9','Small (≤.05)','≤.25','≤1','>1']
 for ax,arm in zip(axs,['self','random']):
  dd={r['label']:r for r in rr if r['arm']==arm};xx=[];ind=[];other=[]
  for i in range(5):
   r=dd.get(str(i),dict(planned=0,invalid=0,indifferent=0));xx.append(i);ind.append(r['indifferent']);other.append(r['invalid']-r['indifferent'])
  ax.bar(xx,ind,label='Observed “Indifferent”',color='#b38c64');ax.bar(xx,other,bottom=ind,label='Other invalid final',color='#657e91');ax.set(xticks=xx,xticklabels=blabels,ylabel='Invalid final responses',title=arm.capitalize()+' revelation');plt.setp(ax.get_xticklabels(),rotation=30,ha='right')
 axs[0].legend(fontsize=8);finish(fig,'C03_invalid_responses','results/FINAL_CHOICE_DISPOSITIONS.json','428original forced invalid responses retained;no fabricated A/B outcomes;bin labels refer to independently predicted utility differences')
 with (HERE/'FIGURE_REGISTRY.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(registry[0]));w.writeheader();w.writerows(registry)
 save(HERE/'results/FIGURE_BUILD.json',dict(figures=len(registry),new_data_collection=False));print('FIGURES_COMPLETE',flush=True)
if __name__=='__main__':run()
