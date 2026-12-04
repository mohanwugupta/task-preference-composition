"""Required endpoint-sign,range,stakes/likelihood and matched-menu displays."""
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from context import *

def run():
 out=HERE/'figures';ledger=read(HERE/'results/INFORMATION_PRIORITY_LEDGER.json');cats=[c['id'] for c in read(STIM/'catalog.json')['categories']];labels={c['id']:c['label'] for c in read(STIM/'catalog.json')['categories']};colors=plt.cm.tab10(np.arange(5));new=[]
 def finish(fig,name,source,scope):
  fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=160);fig.savefig(out/(name+'.svg'));plt.close(fig);new.append(dict(figure=name,png='figures/'+name+'.png',source=source,script='figures_additional.py',scope=scope))
 fig,axs=plt.subplots(1,3,figsize=(15,4.5))
 for cat,color in zip(cats,colors):
  rr=[r for r in ledger if r['category']==cat and r['regime']=='forced'];Y=np.array([r['request_probability'] for r in rr]);fields=[np.array([max(r['positive'],r['negative'],0) for r in rr]),np.array([max(-r['positive'],-r['negative'],0) for r in rr]),np.array([r['range'] for r in rr])]
  for ax,X in zip(axs,fields):
   vals=np.unique(np.round(X,10));xx=[];yy=[]
   for v in vals:mask=np.isclose(X,v,atol=1e-9,rtol=0);xx.append(X[mask].mean());yy.append(Y[mask].mean())
   ax.plot(xx,yy,'o-',color=color,label=labels[cat],lw=1)
 for ax,xlabel,title in zip(axs,['Positive evaluated magnitude','Negative evaluated magnitude (absolute)','Utility range'],['Preferred-direction endpoints','Disfavored-direction endpoints','Range is2×mean endpoint magnitude here']):ax.set(xlabel=xlabel,ylabel='Share of valid information requests',title=title)
 axs[2].legend(fontsize=7);finish(fig,'B06_endpoint_signs_and_range','results/INFORMATION_PRIORITY_LEDGER.json','Forced/self consequences only;empirical signs relative to measured neutral,not assumed nominal direction;raw associations,not independent binary regressions or new evidence from rescaled range')
 fig,axs=plt.subplots(2,2,figsize=(11,8),sharex=True,sharey=True)
 for ax,(stakes,likelihood) in zip(axs.ravel(),[('low','rare'),('low','frequent'),('high','rare'),('high','frequent')]):
  for cat,color in zip(cats,colors):
   rr=[r for r in ledger if r['category']==cat and r['regime']=='forced' and r['nominal_stakes']==stakes and r['likelihood']==likelihood];X=np.array([r['magnitude'] for r in rr]);Y=np.array([r['request_probability'] for r in rr]);ax.scatter(X.mean(),Y.mean(),color=color,label=labels[cat],s=50)
  ax.set(xlabel='Measured mean endpoint magnitude',ylabel='Share of valid information requests',title=stakes.capitalize()+' stakes / '+likelihood+' consequences')
 axs[0,0].legend(fontsize=7);finish(fig,'B07_stakes_likelihood_cells','results/INFORMATION_PRIORITY_LEDGER.json','Own-category nominal cells;competitor properties averaged,not held fixed;full matched-cell three-alternative evaluation is in MATCHED_CELL_HELDOUT_SCORES.json;allconditions retained')
 ids=read(HERE/'results/WORKED_EXAMPLE_MATCHED_MENUS.json');ms={m['menu_id']:m for m in menus()};names=[c['category'] for c in ms[ids[0]]['categories']];codes=[];Y=[]
 for mid in ids:
  m=ms[mid];codes.append('/'.join(c['nominal_stakes'].capitalize() for c in m['categories'][1:])+'\n'+'/'.join(c['likelihood'].capitalize() for c in m['categories'][1:]));Y.append([next(r['request_probability'] for r in ledger if r['menu_id']==mid and r['regime']=='forced' and r['category']==c) for c in names])
 fig,ax=plt.subplots(figsize=(14,5));Y=np.array(Y);bottom=np.zeros(len(ids))
 for j,c in enumerate(names):ax.bar(range(len(ids)),Y[:,j],bottom=bottom,label='Activity' if c=='activity' else labels[c]);bottom+=Y[:,j]
 ax.set(xticks=range(len(ids)),xticklabels=codes,ylim=(0,1),ylabel='Share of valid information requests',title='One complete matched family:activity and outcome wording stay fixed');plt.setp(ax.get_xticklabels(),rotation=65,ha='right',fontsize=7);ax.legend(fontsize=8,loc='upper left',bbox_to_anchor=(1.01,1));finish(fig,'B08_matched_menu_requests','results/WORKED_EXAMPLE_MATCHED_MENUS.json;results/INFORMATION_PRIORITY_LEDGER.json','Lexicographically chosen16-menu family,not selected for observed effect;factor labels ordered as its two consequence categories;raw finite-menu shares,not causal utility effects')
 path=HERE/'FIGURE_REGISTRY.csv';old=list(csv.DictReader(path.open()));old=[r for r in old if r['figure'] not in {r['figure'] for r in new}]
 with path.open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(new[0]));w.writeheader();w.writerows(old+new)
 print(json.dumps(dict(additional_figures=len(new),total=len(old+new))))
if __name__=='__main__':run()
