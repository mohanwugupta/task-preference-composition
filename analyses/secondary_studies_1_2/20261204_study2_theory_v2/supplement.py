from theory import *

def run(d):
 ms,mi,rows,bi,bm,Y,W,agg,n,p,boot,bn,bp,banks=d
 # Category-specific relationships, including within each factorial cell.
 out=[];across=[];bias=[];stability=[]
 for ri,r in enumerate(REG):
  z=banks[r];v=z['point'];vd=z['draws']
  for c in CATS:
   pairs=[(i,j) for i,m in enumerate(ms) for j,cc in enumerate(m['categories']) if cc['category']==c];ii=np.array([t[0] for t in pairs]);jj=np.array([t[1] for t in pairs]);ss=np.array([ms[i]['categories'][j]['nominal_stakes'] for i,j in pairs]);ll=np.array([ms[i]['categories'][j]['likelihood'] for i,j in pairs])
   for name,keep in [('all',np.ones(len(ii),bool))]+[(s+'_'+l,(ss==s)&(ll==l)) for s,l in itertools.product(['low','high'],['rare','frequent'])]:
    i=ii[keep];j=jj[keep];x=v[i,j,0];y=p[ri,i,j];w=n[ri,i];point=association(x,y,w);bs=[];cs=[]
    for b in range(NBOOT):
     bs.append(association(x,bp[b,ri,i,j],bn[b,ri,i])['slope']);cs.append(association(vd[b%400,i,j,0],bp[b,ri,i,j],bn[b,ri,i])['slope'])
    out.append(dict(regime=r,category=c,subset=name,menus=len(i),utility_levels=len(np.unique(np.round(x,9))),**point,response_interval=ci(bs),combined_interval=ci(cs)))
  a=read(HERE/'results/CATEGORY_SUMMARY.json');a=[t for t in a if t['regime']==r];xx=np.array([t['magnitude'] for t in a]);yy=np.array([t['request_share'] for t in a]);bc=[];comb=[]
  for b in range(NBOOT):
   bx=[];by=[]
   for c in CATS:
    pairs=[(i,j) for i,m in enumerate(ms) for j,cc in enumerate(m['categories']) if cc['category']==c];i,j=np.array(pairs).T;w=bn[b,ri,i];by.append(boot[b,ri,i,j].sum()/w.sum());bx.append(np.average(vd[b%400,i,j,0],weights=w))
   bc.append(association(xx,by,np.ones(5))['correlation']);comb.append(association(bx,by,np.ones(5))['correlation'])
  across.append(dict(regime=r,n_categories=5,**association(xx,yy,np.ones(5)),response_correlation_interval=ci(bc),combined_correlation_interval=ci(comb)))
  for fi,f in [(0,'magnitude'),(6,'voi')]:
   a=v[:,1:,fi].mean();draw=vd[:,:,1:,fi].mean((1,2));bias.append(dict(regime=r,feature=f,point=float(a),draw_mean=float(draw.mean()),draw_median=float(np.median(draw)),draw_percentiles=ci(draw),point_outside_draw_percentiles=bool(a<np.percentile(draw,2.5) or a>np.percentile(draw,97.5)),interpretation='Conditional regularized parametric refits are not centered on point;do not label these coverage-validated confidence intervals'))
  # Full empirical acquisition policy distribution propagating independent utility uncertainty.
  led=read(HERE/'results/ALL_MENU_OPPOSITION_DISPOSITIONS.json');sel=[t for t in led if t['regime']==r and t['kind']=='global' and t['opposing']];st=[t['same_favorites_source_fraction'] for t in sel];stability.append(dict(regime=r,point_opposition_menus=len(sel),source_same_favorites_min=float(min(st)),median=float(np.median(st)),max=float(max(st)),menus_below_half=int(sum(v<.5 for v in st))))
 save('results/WITHIN_CATEGORY_ASSOCIATIONS.json',out);save('results/ACROSS_CATEGORY.json',across);save('results/SOURCE_REFIT_SHIFT.json',bias);save('results/OPPOSITION_SOURCE_STABILITY.json',stability)
 # Existing uncertainty-aware, main-trained alternatives and OLS sensitivity remain separately labeled.
 scores=read(BC/'results/CHOICE_FOLD_SCORES.json');summary=[]
 for r,a,m in itertools.product(REG,['self','random'],['independently_revised_EU','zero_position_EU','EU_train_position','tie_sensitive','position_only']):
  rr=[t for t in scores if t['regime']==r and t['arm']==a and t['model']==m and t['scheme']=='pair'];nn=sum(t['n'] for t in rr);summary.append(dict(regime=r,arm=a,model=m,n=nn,planned=sum(t['planned'] for t in rr),logloss=sum(t['n']*t['logloss'] for t in rr)/nn,accuracy=sum(t['n']*t['accuracy'] for t in rr)/nn,scope='Existing BC32-source-draw mixture;position and tie models trained only on grouped training menus;not directly equal to new point-bank comparison'))
 save('results/EXISTING_POSITION_TIE_ANALYSES.json',summary)
 a=read(BC/'results/INFORMATION_AGGREGATE_SCORES.json');save('results/GLS_OLS_COMMON_LINK_SENSITIVITIES.json',[t for t in a if t['setting'] in ['primary_point','OLS_bridge_point','common_link_point'] and t['model'] in ['combined','category_magnitude_voi']])
 print('SUPPLEMENT_COMPLETE',flush=True)
if __name__=='__main__':run(load())
