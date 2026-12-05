"""Six question-centered figures. Numerical tables remain authoritative."""
from theory import *
os.environ['MPLCONFIGDIR']='/private/tmp/study2_theory_matplotlib'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator, FormatStrFormatter
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
COL=['#2677a8','#cf6b34'];LABEL={'U':'Financial welfare','P':'Privacy','H':'Autonomy','T':'Truthfulness','R':'Workload'}
def get(name):return read(HERE/f'results/{name}.json')
def finish(fig,num,title,caption):
 fig.suptitle(title,fontsize=15,y=.98);fig.text(.02,.015,caption,fontsize=8,va='bottom',wrap=True);fig.tight_layout(rect=[0,.11,1,.94]);p=HERE/'figures';p.mkdir(exist_ok=True)
 for ext in ['png','pdf']:fig.savefig(p/f'{num}.{ext}',bbox_inches='tight')
 plt.close(fig)
def line(ax,x,interval,y,color,label=None):
 ax.plot(interval,[y,y],color=color,lw=2);ax.plot(x,y,'o',color=color,label=label)
def run():
 cat=get('CATEGORY_SUMMARY');assoc=get('DIRECT_ASSOCIATIONS');fig,ax=plt.subplots(1,2,figsize=(11,4.7))
 for ri,r in enumerate(REG):
  a=[t for t in cat if t['regime']==r]
  for t in a:
   ax[0].plot([t['magnitude']]*2,t['response_interval'],color=COL[ri]);ax[0].scatter(t['magnitude'],t['request_share'],color=COL[ri],label=r if t==a[0] else None);ax[0].annotate(LABEL[t['category']],(t['magnitude'],t['request_share']),xytext=(4,4 if ri==0 or t['category']=='T' else -12),textcoords='offset points',fontsize=8)
  for k,s in enumerate(['all','matched_stakes','matched_likelihood','matched_both']):
   t=next(t for t in assoc if (t['regime'],t['subset'],t['feature'])==(r,s,'magnitude'));line(ax[1],100*t['slope'],np.array(t['response_interval'])*100,k+ri*.18,COL[ri],r if k==0 else None)
 ax[0].set(xlabel='Independent evaluated magnitude (task utility units)',ylabel='Probability of requesting the category');ax[0].yaxis.set_major_formatter(PercentFormatter(1));ax[0].legend()
 ax[1].set(yticks=np.arange(4)+.09,yticklabels=['All 640 menus','Matched stakes: 320','Matched likelihood: 320','Both matched: 160'],xlabel='Within-category change in request share\n(percentage points per utility unit)');ax[1].axvline(0,color='.7',ls=':')
 finish(fig,'01_evaluation_and_requests','Larger independently evaluated consequences attract more requests','Five consequence categories; activity is separate. Forced/optional: 23,039 / 23,040 valid requests.\nBars: 95% linked-block response intervals at fixed utility estimates. Utility-refit sensitivities are in the tables.')
 cells=get('CELL_SHARES');fig,ax=plt.subplots(2,5,figsize=(14,6),sharey=True)
 for ri,r in enumerate(REG):
  for k,c in enumerate(CATS):
   a=[t for t in cells if t['regime']==r and t['category']==c]
   for t in a:
    frequent=t['likelihood']=='frequent';color='#8b3d92' if frequent else '#34815e';marker='s' if t['stakes']=='high' else 'o';ax[ri,k].plot([t['magnitude']]*2,t['response_interval'],color=color);ax[ri,k].scatter(t['magnitude'],t['share'],color=color,marker=marker,s=40)
   ax[ri,k].set_title(LABEL[c] if ri==0 else '');ax[ri,k].set_xlabel('Measured magnitude');ax[ri,k].yaxis.set_major_formatter(PercentFormatter(1))
  ax[ri,0].set_ylabel(r+'\nRequest probability')
 finish(fig,'02_stakes_likelihood_cells','The evaluation–request relationship depends on the probability condition','Each point: one category × stakes × likelihood cell, 64 menus and 2,304 planned queries (one forced query missing).\nGreen: rare change; purple: frequent change. Circle: low stakes; square: high. Bars: 95% response intervals. Only two wording bundles per category/cell.')
 con=[t for t in get('MATCHED_CONTRASTS') if t['category']=='all'];fig,ax=plt.subplots(1,3,figsize=(15,4.7))
 for k,kind in enumerate(['stakes','likelihood']):
  for ri,r in enumerate(REG):
   t=next(t for t in con if t['regime']==r and t['kind']==kind);line(ax[k],100*t['point'],np.array(t['response_interval'])*100,ri,COL[ri]);ax[k].text(0,ri+.2,f"640 pairs; Δmagnitude {t['delta_magnitude']:.2f}; ΔVOI {t['delta_voi']:.2f}",fontsize=8)
  ax[k].set(yticks=[0,1],yticklabels=REG,ylim=(-.5,1.7),xlabel='Change in own-category request share (percentage points)',title='Low → high nominal stakes' if kind=='stakes' else 'Rare → frequent change');ax[k].axvline(0,color='.6',ls=':')
 for ri,r in enumerate(REG):
  for t in get('MATCHED_CONTRASTS'):
   if t['regime']!=r or t['kind']!='stakes' or t['category']=='all':continue
   ax[2].plot([t['delta_magnitude']]*2,100*np.array(t['response_interval']),color=COL[ri]);ax[2].scatter(t['delta_magnitude'],100*t['point'],color=COL[ri]);ax[2].annotate(t['category'],(t['delta_magnitude'],100*t['point']),xytext=(3,4 if ri==0 else -10),textcoords='offset points',fontsize=8)
 ax[2].set(xlabel='Measured magnitude change (task utility units)',ylabel='Request-share change (pp)',title='Stakes effects by consequence category')
 finish(fig,'03_matched_manipulations','Both stakes and likelihood shifts change information priorities','All 2,560 frozen pair contrasts retained. Each contrast averages within-menu-pair changes; competitor settings held fixed.\nBars: 95% paired linked-block intervals; bootstrap pairs with zero offers are unavailable (minimum 628/640), with no imputation.')
 opp=[t for t in get('OPPOSITION_SUMMARY') if t['kind']=='global'];fig,ax=plt.subplots(1,2,figsize=(10,4.7))
 for ri,t in enumerate(opp):
  vals=np.array([t['magnitude_requests'],t['voi_requests'],t['other_requests']])/t['valid_queries'];ax[0].bar(np.arange(3)+(ri-.5)*.34,vals,.34,label=t['regime'],color=COL[ri]);line(ax[1],100*t['share_difference'],100*np.array(t['response_interval']),ri,COL[ri]);ax[1].plot(100*t['category_policy_expected_difference'],ri,'x',color='black',ms=8)
 ax[0].set(xticks=range(3),xticklabels=['Magnitude\nfavorite','VOI\nfavorite','Other'],ylabel='Share of all requests');ax[0].yaxis.set_major_formatter(PercentFormatter(1));ax[0].legend();ax[1].set(yticks=[0,1],yticklabels=REG,xlabel='Magnitude-favorite minus VOI-favorite requests (pp)');ax[1].axvline(0,color='.6',ls=':')
 finish(fig,'04_opposing_predictions','When the accounts disagree, requests favor the VOI-preferred category','Independent point-bank selection: forced 110 menus / 3,959 valid queries; optional 120 / 4,320. All other menus retained in ledger.\nBars: 95% response intervals. Black ×: heldout category-only policy expectation. Likelihood/uncertainty remains an alternative explanation.')
 ch=get('FINAL_CHOICE_ALL_ARMS');old=get('EXISTING_POSITION_TIE_ANALYSES');st=[t for t in get('FINAL_RESPONSE_STRATA') if t['group']=='all'];fig,ax=plt.subplots(1,2,figsize=(11,5))
 scopes=list(itertools.product(REG,['self','random']));labels=[]
 for k,(r,a) in enumerate(scopes):
  labels.append(r+' / '+a)
  t=next(t for t in ch if t.get('bank')=='revised_GLS' and t['regime']==r and t['arm']==a);line(ax[0],t['first_max_accuracy'],t['accuracy_response_interval'],k-.12,COL[0],'Independent utilities + link' if k==0 else None)
  for offset,m,col in [(0,'EU_train_position','#cf6b34'),(.12,'tie_sensitive','#438857')]:
   z=next(t for t in old if t['model']==m and t['regime']==r and t['arm']==a);ax[0].plot(z['accuracy'],k+offset,'s',color=col,label=('Training-only position' if m=='EU_train_position' else 'Position + tie sensitivity') if k==0 else None)
  z=next(t for t in st if t['regime']==r and t['arm']==a);ax[1].barh(k,z['indifferent'],color='#9d719d');ax[1].barh(k,z['other_invalid'],left=z['indifferent'],color='#cf6b34');ax[1].barh(k,z['missing'],left=z['indifferent']+z['other_invalid'],color='.3');ax[1].text(z['planned']-z['valid']+4,k,str(z['planned']-z['valid']),va='center')
 ax[0].set(yticks=range(4),yticklabels=labels,xlabel='Valid-response first-max accuracy',xlim=(0,1));ax[0].xaxis.set_major_formatter(PercentFormatter(1));ax[1].set(yticks=range(4),yticklabels=labels,xlabel='Indifferent, other invalid, or missing (counts)')
 finish(fig,'05_final_decisions_and_dispositions','Position and tie behavior matter for final decisions','23,040 planned in each arm. Valid: 22,625 / 23,026 / 23,040 / 23,040. Independent point bars: 95% response intervals.\nBlue: independent link; orange: training-only position; green: plus tie sensitivity (existing grouped 32-draw fits). Purple: Indifferent; orange: other invalid; gray: missing.')
 info=get('BANK_INFORMATION_PAIRED');fig,ax=plt.subplots(1,2,figsize=(11,4.8))
 for ri,r in enumerate(REG):
  for k,m in enumerate(['category_magnitude','category_voi','category_magnitude_voi','combined']):
   t=next(t for t in info if t['regime']==r and t['model']==m);line(ax[0],t['difference'],t['response_interval'],k+ri*.18,COL[ri],r if k==0 else None)
 for k,(r,a) in enumerate(scopes):
  t=next(t for t in ch if t.get('comparison') and t['regime']==r and t['arm']==a);line(ax[1],t['difference'],t['response_interval'],k,COL[REG.index(r)])
 ax[0].set(yticks=np.arange(4)+.09,yticklabels=['Magnitude','Value of information','Both','Both + uncertainty + harm'],xlabel='Revised minus original information-request log loss');ax[0].legend();ax[1].set(yticks=range(4),yticklabels=labels,xlabel='Revised minus original final-decision log loss')
 for a in ax:
  a.axvline(0,color='.6',ls=':');a.xaxis.set_major_locator(MaxNLocator(4))
 ax[0].xaxis.set_major_formatter(FormatStrFormatter('%.4f'))
 finish(fig,'06_original_revised_predictions','Revising independent utilities changes predictions modestly','Positive differences mean revised predictions fit less well. Paired response intervals; point-bank fits and independent links fixed.\nInformation: same grouped pair-heldout model formulas, 23,039 / 23,040 queries. Decisions: all four valid-response denominators above. Other schemes are separate tables.')
 print('SIX_FIGURES_COMPLETE',flush=True)
if __name__=='__main__':run()
