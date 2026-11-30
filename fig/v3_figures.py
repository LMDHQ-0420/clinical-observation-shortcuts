"""Landmark v3 publication panels; rendering reads only prepared figure_data tables."""
from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch,Rectangle
from style import COLORS,FONT,figure,clean_axis,export,legend_figure
ROOT=Path(__file__).resolve().parent; DATA=ROOT.parent/'outputs'/'figure_data'
TASKS=['icu_mortality','inhosp_mortality','aki','deterioration','escalation']; TASK_LABELS=['ICU Death','Hospital Death','AKI','Deterioration','Escalation']; TASK_COLOR=dict(zip(TASKS,[COLORS[x] for x in ['blue','coral','teal','orange','purple']]))
MODELS=['lr','rf','xgb','lgbm','mlp']; MODEL_LABELS=['LR','RF','XGBoost','LightGBM','MLP']; MODEL_COLOR=dict(zip(MODELS,[COLORS[x] for x in ['blue','coral','teal','orange','purple']]))
WINDOWS=[3,6,12,18,24]; WINDOW_COLOR=dict(zip(WINDOWS,[COLORS[x] for x in ['blue','coral','teal','orange','purple']]))
SETS={'clinical_state':('Clinical State',COLORS['blue']),'observation':('Observation',COLORS['orange']),'clinical_state_treatment':('Clinical State + Treatment',COLORS['slate']),'full_model':('Full Model',COLORS['teal'])}
INK=COLORS['ink'];GRAY=COLORS['gray'];ZERO=COLORS['gray_light']
SIZES={'fig1a':(80,64),'fig1b':(110,64),'fig1c':(190,80),'fig2a':(90,86),'fig2b':(100,86),'fig2c':(100,86),'fig2d':(90,86),'fig3a':(106,58),'fig3b':(84,58),'fig3c':(190,80),'fig4a':(102,82),'fig4b':(88,82),'fig4c':(190,72),'fig5a':(92,84),'fig5b':(98,84),'fig5c':(92,84),'fig5d':(98,84),'ext_context':(190,85),'ext_transfer':(190,105),'ext_age':(190,100),'ext_reversal':(190,80),'ext_calibration_58':(100,75)}

def read(panel):return pd.read_csv(DATA/(panel+'.csv.gz'))
def light(c,a=.22):
 from matplotlib.colors import to_rgb
 rgb=np.array(to_rgb(c));return tuple(rgb+(1-rgb)*a)
def axes(fig,rect,cols=1,rows=1,left=.12,right=.98,bottom=.16,top=.96,wspace=.06,hspace=.08):
 x,y,w,h=rect; usable_w=right-left; usable_h=top-bottom; cw=(usable_w-(cols-1)*wspace)/cols; ch=(usable_h-(rows-1)*hspace)/rows
 out=[]
 for r in range(rows):
  row=[]
  for c in range(cols):
   ax=fig.add_axes([x+w*(left+c*(cw+wspace)),y+h*(bottom+(rows-1-r)*(ch+hspace)),w*cw,h*ch]);clean_axis(ax);ax.tick_params(pad=1.2);row.append(ax)
  out.append(row)
 return out

def bounds(vals,zero=False,pad=.08):
 v=np.asarray(vals,float);v=v[np.isfinite(v)]
 if not len(v):return (-.01,.01)
 lo,hi=v.min(),v.max()
 if zero:lo=min(lo,0);hi=max(hi,0)
 span=hi-lo;span=max(span,.002);return lo-span*pad,hi+span*pad

def violin(ax,pos,values,color,orient='v',side='both',width=.3):
 v=np.asarray(values,float);v=v[np.isfinite(v)]
 if len(v)<6 or np.std(v)<1e-9:
  if orient=='v':ax.plot([pos]*len(v),v,'o',ms=2.4,mfc=color,mec='white',mew=.2,zorder=3)
  else:ax.plot(v,[pos]*len(v),'o',ms=2.4,mfc=color,mec='white',mew=.2,zorder=3)
  return
 lo,hi=bounds(v,pad=.03);hist,edge=np.histogram(v,bins=64,range=(lo,hi),density=True);kernel=np.array([1,2,4,7,10,12,10,7,4,2,1],float);kernel/=kernel.sum();den=np.convolve(hist,kernel,'same');cent=(edge[1:]+edge[:-1])/2;dd=den/max(den.max(),1e-12)*width
 if orient=='v':
  if side in ('both','left'):ax.fill_betweenx(cent,pos-dd,pos,fc=light(color,.22),ec='none',zorder=2)
  if side in ('both','right'):ax.fill_betweenx(cent,pos,pos+dd,fc=light(color,.22),ec='none',zorder=2)
 else:
  if side in ('both','down'):ax.fill_between(cent,pos-dd,pos,fc=light(color,.22),ec='none',zorder=2)
  if side in ('both','up'):ax.fill_between(cent,pos,pos+dd,fc=light(color,.22),ec='none',zorder=2)
 q1,med,q3=np.quantile(v,[.25,.5,.75])
 if orient=='v':
  for q,col,lw in [(q1,GRAY,.6),(q3,GRAY,.6),(med,INK,1.1)]:
   d=np.interp(q,cent,dd);ax.plot([pos-d if side!='right' else pos,pos+d if side!='left' else pos],[q,q],color=col,lw=lw,zorder=4)
 else:
  for q,col,lw in [(q1,GRAY,.6),(q3,GRAY,.6),(med,INK,1.1)]:
   d=np.interp(q,cent,dd);ax.plot([q,q],[pos-d if side!='up' else pos,pos+d if side!='down' else pos],color=col,lw=lw,zorder=4)

def box(ax,pos,values,color,vertical=True,width=.26):
 v=np.asarray(values,float);v=v[np.isfinite(v)]
 if not len(v):return
 p10,q1,med,q3,p90=np.quantile(v,[.1,.25,.5,.75,.9]);
 if vertical:
  ax.plot([pos,pos],[p10,p90],color=INK,lw=.7);ax.add_patch(Rectangle((pos-width/2,q1),width,max(q3-q1,1e-7),fc=light(color,.36),ec=GRAY,lw=.6,zorder=3));ax.plot([pos-width/2,pos+width/2],[med,med],color=INK,lw=1.1,zorder=4)
 else:
  ax.plot([p10,p90],[pos,pos],color=INK,lw=.7);ax.add_patch(Rectangle((q1,pos-width/2),max(q3-q1,1e-7),width,fc=light(color,.36),ec=GRAY,lw=.6,zorder=3));ax.plot([med,med],[pos-width/2,pos+width/2],color=INK,lw=1.1,zorder=4)

def sina(ax,y,values,color,span=.23):
 v=np.asarray(values,float);v=v[np.isfinite(v)]
 if not len(v):return
 jit=(((np.arange(len(v))*.61803398875)%1)-.5)*span*2;ax.scatter(v,y+jit,s=5,color=light(color,.12),edgecolor='none',alpha=.8,zorder=2);q1,med,q3=np.quantile(v,[.25,.5,.75]);ax.plot([q1,q3],[y,y],color=GRAY,lw=.8,zorder=4);ax.plot([med,med],[y-.17,y+.17],color=INK,lw=1.2,zorder=5)

def text_task(ax,task):ax.text(.03,.95,TASK_LABELS[TASKS.index(task)],transform=ax.transAxes,va='top',fontsize=FONT['milestone'],color=INK)
def zero(ax,orientation='h'):
 if orientation=='h':ax.axhline(0,color=ZERO,lw=.7,ls=(0,(3,2)),zorder=1)
 else:ax.axvline(0,color=ZERO,lw=.7,ls=(0,(3,2)),zorder=1)
def finish(ax,xlabel=None,ylabel=None):
 if xlabel:ax.set_xlabel(xlabel,fontweight='bold')
 if ylabel:ax.set_ylabel(ylabel,fontweight='bold')

def draw_fig1a(fig,r):
 x,y,w,h=r; ax=fig.add_axes([x+w*.02,y+h*.08,w*.96,h*.88]);ax.set_axis_off();ax.set_xlim(0,10);ax.set_ylim(0,10)
 def node(px,py,txt,color,width=2.5):ax.add_patch(Rectangle((px-width/2,py-.5),width,1,facecolor=light(color,.6),edgecolor=color,lw=.8));ax.text(px,py,txt,ha='center',va='center',fontsize=FONT['tick'],color=INK)
 for px,txt,col in [(1.7,'Patient State',COLORS['blue']),(5,'Observation Process',COLORS['orange']),(8.3,'Recorded Treatment',COLORS['slate'])]:node(px,8.2,txt,col,2.9)
 ax.annotate('',(5,6.55),(1.7,7.65),arrowprops=dict(arrowstyle='->',lw=.7,color=GRAY));ax.annotate('',(5,6.55),(5,7.65),arrowprops=dict(arrowstyle='->',lw=.7,color=GRAY));ax.annotate('',(5,6.55),(8.3,7.65),arrowprops=dict(arrowstyle='->',lw=.7,color=GRAY));node(5,6,'Clinical Record',COLORS['teal'],3)
 for px,py,txt,col in [(2.5,4.2,'Clinical State',COLORS['blue']),(7.5,4.2,'Observation',COLORS['orange']),(2.5,2.6,'Clinical State\n+ Treatment',COLORS['slate']),(7.5,2.6,'Full Model',COLORS['teal'])]:node(px,py,txt,col,4.2)
 for px,py in [(2.5,4.7),(7.5,4.7),(2.5,3.1),(7.5,3.1)]:ax.annotate('',(px,py),(5,5.45),arrowprops=dict(arrowstyle='->',lw=.55,color=GRAY))
 ax.text(5,.95,'Internal and External Evaluation',ha='center',va='center',fontsize=FONT['category'],color=INK)
 for px in (2.5,7.5):ax.annotate('',(5,1.35),(px,2.1),arrowprops=dict(arrowstyle='->',lw=.6,color=GRAY))

def draw_fig1b(fig,r):
 d=read('fig1b');ax=axes(fig,r,left=.09,bottom=.20)[0][0];vals=[]
 for i,t in enumerate(TASKS):
  for j,(s,(label,c)) in enumerate(SETS.items()):
   v=d[(d.task==t)&(d.predictor_set==s)&(d.evaluable==True)].auroc.dropna().to_numpy();vals.extend(v);violin(ax,i+[-.3,-.1,.1,.3][j],v,c,width=.09)
 ax.set_xlim(-.52,4.52);ax.set_ylim(*bounds(vals,pad=.05));ax.set_xticks(range(5),TASK_LABELS,rotation=25,ha='right');finish(ax,ylabel='AUROC',xlabel='Outcome')

def draw_fig1c(fig,r):
 d=read('fig1c'); aa=axes(fig,r,cols=5,left=.07,bottom=.24,wspace=.025)[0]
 for ax,t in zip(aa,TASKS):
  st=d[(d.task==t)&(d.evaluable==True)];v=st.observation_gain.to_numpy();
  for j,m in enumerate(MODELS):
   sm=st[st.model==m];box(ax,j,sm.observation_gain,TASK_COLOR[t],width=.5)
   for k,win in enumerate(WINDOWS):
    vv=sm[sm.window_h==win].observation_gain.dropna()
    if len(vv):ax.plot(j+(k-2)*.075,vv.median(),'o',ms=2.6,mfc=WINDOW_COLOR[win],mec='white',mew=.25,zorder=5)
  zero(ax);ax.set_xlim(-.45,4.5);ax.set_ylim(*bounds(v,zero=True));ax.set_xticks(range(5),MODEL_LABELS,rotation=35,ha='right');text_task(ax,t)
 finish(aa[0],ylabel='Observation Gain')

def draw_fig2a(fig,r):
 d=read('fig2a');ax=axes(fig,r,left=.47,bottom=.12)[0][0];cov=list(dict.fromkeys(d.covariate));cov=sorted(cov,key=lambda z:float(d[(d.covariate==z)&(d.stage=='before')].median_abs_smd.iloc[0]));
 labels={'age':'Age','gender':'Recorded Gender','admission_source':'Admission Source','hr_value':'Heart Rate','rr_value':'Respiratory Rate','sbp_value':'Systolic Blood Pressure','dbp_value':'Diastolic Blood Pressure','spo2_value':'Oxygen Saturation','temp_value':'Temperature','hr_observed':'Heart Rate Observed','rr_observed':'Respiratory Rate Observed','sbp_observed':'Systolic Blood Pressure Observed','dbp_observed':'Diastolic Blood Pressure Observed','spo2_observed':'Oxygen Saturation Observed','temp_observed':'Temperature Observed'}
 maxima=[]
 for i,c in enumerate(cov):
  for off,stage,color in [(.17,'before',COLORS['blue']),(-.17,'final',COLORS['orange'])]:
   q=d[(d.covariate==c)&(d.stage==stage)].iloc[0];ax.barh(i+off,q.median_abs_smd,height=.28,color=color);ax.plot([q.min_abs_smd,q.max_abs_smd],[i+off,i+off],color=INK,lw=.5);ax.plot(q.max_abs_smd,i+off,'|',color=INK,ms=3);maxima.append(q.max_abs_smd)
 ax.axvline(.1,color=ZERO,lw=.8,ls='--');ax.set_xlim(0,max(maxima)*1.07);ax.set_yticks(range(len(cov)),[labels.get(c,c.replace('_',' ').title()) for c in cov]);finish(ax,xlabel='Absolute SMD',ylabel='Covariate')

def draw_fig2b(fig,r):
 d=read('fig2b'); aa=axes(fig,r,rows=5,left=.16,bottom=.13,hspace=.025); vals=[]
 for idx,t in enumerate(TASKS):
  ax=aa[idx][0];st=d[d.task==t];
  for i,w in enumerate(WINDOWS):
   sw=st[st.window_h==w]
   for off,col,color in [(-.17,'combined_gain',COLORS['coral']),(.17,'observation_gain',COLORS['blue'])]:
    v=sw[col].dropna().to_numpy();vals.extend(v)
    if len(v): med=np.median(v);qlo,qhi=np.quantile(v,[.1,.9]);ax.bar(i+off,med,width=.30,color=color);ax.plot([i+off,i+off],[qlo,qhi],color=INK,lw=.65,zorder=4)
  zero(ax);ax.set_xlim(-.5,4.5);ax.set_ylim(*bounds(st[['combined_gain','observation_gain']].to_numpy(),zero=True));ax.set_xticks(range(5),[f'{w} h' for w in WINDOWS] if idx==4 else []);text_task(ax,t)
 finish(aa[2][0],ylabel='AUROC Gain')

def draw_fig2c(fig,r):
 d=read('fig2c');aa=axes(fig,r,rows=5,left=.15,bottom=.13,hspace=.025)
 for idx,t in enumerate(TASKS):
  ax=aa[idx][0];st=d[d.task==t]
  for i,w in enumerate(WINDOWS):
   sw=st[st.window_h==w];violin(ax,i,sw.original_gain,COLORS['teal'],side='left',width=.28);violin(ax,i,sw.matched_gain,COLORS['orange'],side='right',width=.28)
  zero(ax);ax.set_xlim(-.45,4.45);ax.set_ylim(*bounds(st[['original_gain','matched_gain']].to_numpy(),zero=True));ax.set_xticks(range(5),[f'{w} h' for w in WINDOWS] if idx==4 else []);text_task(ax,t)
 finish(aa[2][0],ylabel='Observation Gain')

def draw_fig2d(fig,r):
 d=read('fig2d');aa=axes(fig,r,rows=2,left=.26,bottom=.13,hspace=.12)
 for ax,m in zip([row[0] for row in aa],['lr','lgbm']):
  st=d[d.model==m].sort_values('seed');before=st.observation_gain_before.to_numpy();after=st.observation_gain_after.to_numpy()
  for i,(u,v) in enumerate(zip(before,after)):ax.plot([u,v],[.83+i*.03,.17+i*.03],color=GRAY,lw=.55,zorder=1)
  ax.scatter(before,.83+np.arange(len(before))*.03,s=12,color=COLORS['blue'],zorder=3);ax.scatter(after,.17+np.arange(len(after))*.03,s=12,color=COLORS['orange'],zorder=3)
  ax.plot(np.median(before),.92,'|',color=INK,ms=8,mew=1.2);ax.plot(np.median(after),.26,'|',color=INK,ms=8,mew=1.2);zero(ax,'v');ax.set_yticks([.24,.90],['Enhanced State','Initial State']);ax.set_xlim(*bounds(np.r_[before,after],zero=True));ax.set_ylim(0,1.15);ax.text(.97,.94,dict(zip(MODELS,MODEL_LABELS))[m],transform=ax.transAxes,ha='right',va='top',fontsize=FONT['milestone'])
 finish(aa[-1][0],xlabel='Observation Gain')

def draw_fig3a(fig,r):
 d=read('fig3a');ax=axes(fig,r,left=.09,bottom=.20)[0][0]
 for i,t in enumerate(TASKS):
  st=d[d.task==t];violin(ax,i,st.combined_gain,COLORS['coral'],side='left',width=.32);violin(ax,i,st.observation_gain,COLORS['blue'],side='right',width=.32)
 zero(ax);ax.set_xlim(-.5,4.5);ax.set_ylim(*bounds(d[['combined_gain','observation_gain']].to_numpy(),zero=True));ax.set_xticks(range(5),TASK_LABELS,rotation=25,ha='right');finish(ax,ylabel='AUROC Gain',xlabel='Outcome')

def draw_fig3b(fig,r):
 d=read('fig3b');ax=axes(fig,r,left=.31,bottom=.18)[0][0]
 for i,t in enumerate(TASKS):sina(ax,i,d[d.task==t].treatment_gain,TASK_COLOR[t],.22)
 zero(ax,'v');ax.set_xlim(*bounds(d.treatment_gain,zero=True));ax.set_ylim(-.6,4.6);ax.set_yticks(range(5),TASK_LABELS);finish(ax,xlabel='Treatment Gain')

def transfer_plot(fig,r,primary=True):
 d=read('fig3c' if primary else 'ext_transfer');md=pd.read_csv(ROOT.parent/'outputs'/'figure_statistics'/'fig3c_model_hospital.csv.gz');tasks=TASKS[:2] if primary else TASKS[2:];aa=axes(fig,r,cols=len(tasks),left=.08,bottom=.22,wspace=.04)[0]
 for ax,t in zip(aa,tasks):
  st=d[d.task==t];sm=md[md.task==t]
  for i,w in enumerate(WINDOWS):
   box(ax,i,st[st.window_h==w].gain_change,TASK_COLOR[t],width=.46)
   for j,m in enumerate(MODELS):
    v=sm[(sm.window_h==w)&(sm.model==m)].gain_change
    if len(v):ax.plot(i+(j-2)*.075,v.mean(),'o',ms=2.5,mfc=MODEL_COLOR[m],mec='white',mew=.2,zorder=5)
  zero(ax);ax.set_xlim(-.45,4.45);ax.set_ylim(*bounds(st.gain_change,zero=True));ax.set_xticks(range(5),[f'{w} h' for w in WINDOWS]);text_task(ax,t)
 finish(aa[0],ylabel='Gain Change');return

def draw_fig3c(fig,r):transfer_plot(fig,r,True)
def draw_ext_transfer(fig,r):transfer_plot(fig,r,False)

def draw_fig4a(fig,r):
 d=read('fig4a');aa=axes(fig,r,rows=2,left=.16,bottom=.16,hspace=.10)
 for row,t in zip(aa,TASKS[:2]):
  ax=row[0];st=d[d.task==t]
  for i,age in enumerate(['<45','45-64','65-80','>80']):
   for env,color,side in [('internal',COLORS['blue'],'left'),('external_pooled',COLORS['coral'],'right')]:violin(ax,i,st[(st.age_group==age)&(st.environment==env)].observation_gain,color,side=side,width=.31)
  zero(ax);ax.set_xlim(-.45,3.45);ax.set_ylim(*bounds(st.observation_gain,zero=True));ax.set_xticks(range(4),['<45','45–64','65–80','>80']);text_task(ax,t)
 finish(aa[0][0],ylabel='Observation Gain');finish(aa[-1][0],xlabel='Age Group')

def draw_fig4b(fig,r):
 d=read('fig4b');aa=axes(fig,r,rows=2,left=.30,bottom=.15,hspace=.13)
 for row,t in zip(aa,TASKS[:2]):
  ax=row[0];st=d[d.task==t]
  for i,env,c in [(1,'internal',COLORS['blue']),(0,'external_pooled',COLORS['coral'])]:sina(ax,i,st[st.environment==env].age_gap_observation_gain,c,.20)
  zero(ax,'v');ax.set_xlim(*bounds(st.age_gap_observation_gain,zero=True));ax.set_ylim(-.5,1.5);ax.set_yticks([0,1],['External','Internal']);text_task(ax,t)
 finish(aa[-1][0],xlabel='Age Gap (>80 − <45)')

def draw_fig4c(fig,r):
 d=read('fig4c');aa=axes(fig,r,cols=2,left=.08,bottom=.22,wspace=.04)[0]
 for ax,t in zip(aa,TASKS[:2]):
  st=d[d.task==t]
  for i,w in enumerate(WINDOWS):
   sw=st[st.window_h==w];box(ax,i,sw.age_gap_transfer_change,TASK_COLOR[t],width=.45)
   for j,m in enumerate(MODELS):
    v=sw[sw.model==m].age_gap_transfer_change.dropna()
    if len(v):ax.plot(i+(j-2)*.075,v.median(),'o',ms=2.5,mfc=MODEL_COLOR[m],mec='white',mew=.2,zorder=5)
  zero(ax);ax.set_xlim(-.45,4.45);ax.set_ylim(*bounds(st.age_gap_transfer_change,zero=True));ax.set_xticks(range(5),[f'{w} h' for w in WINDOWS]);text_task(ax,t)
 finish(aa[0],ylabel='Age Gap Change')

def draw_fig5a(fig,r):
 inn=read('fig5a_internal'); ext=read('fig5a_external');aa=axes(fig,r,rows=2,left=.29,bottom=.14,hspace=.12)
 for row,m in zip(aa,['lr','lgbm']):
  ax=row[0];vi=inn[inn.model==m].brier_error_increase.to_numpy();q=ext[ext.model==m].iloc[0]
  ax.scatter(vi,1+np.arange(len(vi))*.045,s=11,color=COLORS['blue'],zorder=4);ax.plot(vi.mean(),1.10,'|',color=INK,ms=9,mew=1.1);ax.plot([q.ci_low,q.ci_high],[.18,.18],color=COLORS['coral'],lw=1);ax.plot(q.brier_error_increase,.18,'o',color=COLORS['coral'],ms=4)
  zero(ax,'v');ax.set_xlim(*bounds(np.r_[vi,q.ci_low,q.ci_high],zero=True));ax.set_ylim(-.2,1.5);ax.set_yticks([.18,1.1],['External','Internal']);ax.text(.98,.94,dict(zip(MODELS,MODEL_LABELS))[m],transform=ax.transAxes,ha='right',va='top',fontsize=FONT['milestone'])
 finish(aa[-1][0],xlabel='Brier Error Increase')

def draw_fig5b(fig,r):
 d=read('fig5b');ax=axes(fig,r,left=.17,bottom=.18)[0][0]
 for i,m in enumerate(['lr','lgbm']):
  v=d[d.model==m].brier_error_increase.dropna().to_numpy();lo,hi=bounds(v,pad=.03);hist,edge=np.histogram(v,bins=65,range=(lo,hi),density=True);kernel=np.array([1,2,4,7,10,12,10,7,4,2,1],float);kernel/=kernel.sum();den=np.convolve(hist,kernel,'same');xx=(edge[:-1]+edge[1:])/2;dd=den/max(den.max(),1e-12)*.65;c=MODEL_COLOR[m];ax.fill_between(xx,i,i+dd,color=light(c,.25));ax.plot(xx,i+dd,color=c,lw=.75)
  for q,col,lw in [(np.quantile(v,.25),GRAY,.6),(np.quantile(v,.75),GRAY,.6),(np.median(v),INK,1.1)]:ax.plot([q,q],[i,i+np.interp(q,xx,dd)],color=col,lw=lw)
 zero(ax,'v');ax.set_xlim(*bounds(d.brier_error_increase,zero=True));ax.set_ylim(-.12,1.8);ax.set_yticks([.25,1.25],['LR','LightGBM']);finish(ax,xlabel='Brier Error Increase')

def draw_fig5c(fig,r):
 d=read('fig5c');aa=axes(fig,r,cols=2,left=.15,bottom=.20,wspace=.08)[0]
 for ax,m in zip(aa,['lr','lgbm']):
  st=d[d.model==m];ax.plot([0,1],[0,1],color=ZERO,lw=.8,ls='--')
  for s,c in [('clinical_state_treatment',COLORS['slate']),('full_model',COLORS['teal'])]:
   ss=st[st.predictor_set==s]
   for seed,one in ss.groupby('seed'):
    one=one.dropna(subset=['predicted_risk','observed_risk']).sort_values('bin_index');ax.plot(one.predicted_risk,one.observed_risk,'-o',color=c,alpha=.22,lw=.55,ms=1.5)
   center=ss.groupby('bin_index')[['predicted_risk','observed_risk']].mean().dropna();ax.plot(center.predicted_risk,center.observed_risk,'-o',color=c,lw=1.1,ms=2.2)
  ax.set_xlim(0,1);ax.set_ylim(0,1);ax.set_title('LR' if m=='lr' else 'LightGBM',fontsize=FONT['category'],color=INK)
 finish(aa[0],ylabel='Observed Risk');finish(aa[0],xlabel='Predicted Risk');finish(aa[1],xlabel='Predicted Risk')

def draw_fig5d(fig,r):
 d=read('fig5d');aa=axes(fig,r,cols=2,left=.17,bottom=.21,wspace=.07)[0]
 for ax,m in zip(aa,['lr','lgbm']):
  st=d[d.model==m];ax.scatter(st.observation_gain,st.brier_error_increase,s=6,c=MODEL_COLOR[m],alpha=.72,edgecolors='none');zero(ax);zero(ax,'v');ax.set_xlim(*bounds(st.observation_gain,zero=True));ax.set_ylim(*bounds(st.brier_error_increase,zero=True));ax.set_title('LR' if m=='lr' else 'LightGBM',fontsize=FONT['category'],color=INK);finish(ax,xlabel='Observation Gain')
 finish(aa[0],ylabel='Brier Error Increase')

def draw_ext_context(fig,r):
 d=read('ext_context');col='admission_source';cats=list(d[col].dropna().unique());aa=axes(fig,r,cols=5,left=.22,bottom=.22,wspace=.025)[0]
 for ax,t in zip(aa,TASKS):
  st=d[(d.task==t)&(d.evaluable==True)]
  for i,c in enumerate(cats):box(ax,i,st[st[col]==c].observation_gain,TASK_COLOR[t],vertical=False,width=.55)
  zero(ax,'v');ax.set_xlim(*bounds(st.observation_gain,zero=True));ax.set_ylim(-.5,len(cats)-.5);ax.set_yticks(range(len(cats)),[ {0:'Other / Unclassified',1:'Emergency',2:'Transfer / Hospital',3:'Elective / Procedure'}.get(int(c),str(c)) for c in cats] if t==TASKS[0] else []);text_task(ax,t)
 finish(aa[0],xlabel='Observation Gain')

def draw_ext_age(fig,r):
 d=read('ext_age');aa=axes(fig,r,cols=3,left=.10,bottom=.20,wspace=.04)[0]
 for ax,t in zip(aa,TASKS[2:]):
  st=d[d.task==t]
  for i,w in enumerate(WINDOWS):box(ax,i,st[st.window_h==w].age_gap_transfer_change,TASK_COLOR[t],width=.44)
  zero(ax);ax.set_xlim(-.45,4.45);ax.set_ylim(*bounds(st.age_gap_transfer_change,zero=True));ax.set_xticks(range(5),[f'{w} h' for w in WINDOWS]);text_task(ax,t)
 finish(aa[0],ylabel='Age Gap Change')

def draw_ext_reversal(fig,r):
 d=read('ext_reversal');aa=axes(fig,r,cols=5,left=.07,bottom=.22,wspace=.035)[0]
 for ax,t in zip(aa,TASKS):
  st=d[d.task==t];v=st.reversal_fraction.dropna()*100;box(ax,0,v,TASK_COLOR[t],width=.45);ax.set_xlim(-.5,.5);ax.set_ylim(*bounds(v,zero=True));ax.set_xticks([]);text_task(ax,t)
 finish(aa[0],ylabel='Reversed Configurations (%)')

def draw_ext_calibration_58(fig,r):
 d=read('ext_calibration_sensitivity_hospitals');s=pd.read_csv(ROOT.parent/'outputs'/'figure_statistics'/'calibration_contrast_summary.csv.gz');ax=axes(fig,r,left=.28,bottom=.23)[0][0]
 for i,m in enumerate(['lr','lgbm']):
  v=d[d.model==m].brier_error_increase.to_numpy();q=s[(s.scope=='sensitivity_58')&(s.model==m)].iloc[0];ax.scatter(v,i+(((np.arange(len(v))*.618)%1)-.5)*.20,s=5,color=MODEL_COLOR[m],alpha=.55);ax.plot([q.ci_low,q.ci_high],[i,i],color=INK,lw=1);ax.plot(q['mean'],i,'o',color=MODEL_COLOR[m],ms=4)
 zero(ax,'v');ax.set_xlim(*bounds(d.brier_error_increase,zero=True));ax.set_ylim(-.6,1.6);ax.set_yticks([0,1],['LR','LightGBM']);finish(ax,xlabel='Brier Error Increase')

DRAW={k:v for k,v in globals().copy().items() if k.startswith('draw_') and callable(v)}
LEGENDS={'fig1b':[(v[0],v[1]) for v in SETS.values()],'fig1c':[(f'{w} h',WINDOW_COLOR[w]) for w in WINDOWS],'fig2a':[('Before Matching',COLORS['blue']),('After Matching',COLORS['orange'])],'fig2b':[('Combined Gain',COLORS['coral']),('Observation Gain',COLORS['blue'])],'fig2c':[('Original Set',COLORS['teal']),('Matched Set',COLORS['orange'])],'fig2d':[('Initial State',COLORS['blue']),('Enhanced State',COLORS['orange'])],'fig3a':[('Combined Gain',COLORS['coral']),('Observation Gain',COLORS['blue'])],'fig3b':list(zip(TASK_LABELS,[TASK_COLOR[t] for t in TASKS])),'fig3c':list(zip(MODEL_LABELS,[MODEL_COLOR[m] for m in MODELS])),'fig4a':[('Internal',COLORS['blue']),('External',COLORS['coral'])],'fig4b':[('Internal',COLORS['blue']),('External',COLORS['coral'])],'fig4c':list(zip(MODEL_LABELS,[MODEL_COLOR[m] for m in MODELS])),'fig5a':[('Internal',COLORS['blue']),('External',COLORS['coral'])],'fig5b':[('LR',COLORS['blue']),('LightGBM',COLORS['orange'])],'fig5c':[(SETS[x][0],SETS[x][1]) for x in ['clinical_state_treatment','full_model']]}

def render_panel(name):
 w,h=SIZES[name];fig=figure(w,h);DRAW['draw_'+name](fig,(0,0,1,1));out=ROOT/name;export(fig,out,name)
 if name in LEGENDS:
  handles=[Line2D([],[],marker='o',ls='',color=c,markersize=4,label=l) for l,c in LEGENDS[name]];lf=legend_figure(handles,min(110,max(35,len(handles)*25)),7,min(len(handles),5));export(lf,out,name+'-legend')
 return out

COMPOSITION={'fig1':[['fig1a','fig1b'],['fig1c']],'fig2':[['fig2a','fig2b'],['fig2c','fig2d']],'fig3':[['fig3a','fig3b'],['fig3c']],'fig4':[['fig4a','fig4b'],['fig4c']],'fig5':[['fig5a','fig5b'],['fig5c','fig5d']]}
def render_composite(name):
 rows=COMPOSITION[name];gap=5;W=190;heights=[max(SIZES[p][1] for p in row) for row in rows];H=sum(heights)+gap*(len(rows)-1);fig=figure(W,H);y=H
 letters='ABCD';j=0
 for row,rh in zip(rows,heights):
  y-=rh;x=0
  for p in row:
   pw,ph=SIZES[p];rect=(x/W,y/H,pw/W,ph/H);DRAW['draw_'+p](fig,rect);fig.text((x+1.0)/W,(y+ph-2.0)/H,letters[j],fontsize=FONT['axis'],fontweight='bold',ha='left',va='top',color=INK);j+=1;x+=pw
  y-=gap
 out=ROOT/'assembled';export(fig,out,name);return out
