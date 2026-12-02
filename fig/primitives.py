"""Original publication drawing primitives and concept style, without legacy data readers."""
from __future__ import annotations
import numpy as np
from matplotlib.patches import Rectangle
from style import COLORS, FONT, clean_axis

TASKS=['icu_mortality','inhosp_mortality','aki','deterioration','escalation']; TASK_LABELS=['ICU Death','Hospital Death','AKI','Deterioration','Escalation']; TASK_COLOR=dict(zip(TASKS,[COLORS[x] for x in ['blue','coral','teal','orange','purple']]))
MODELS=['lr','rf','xgb','lgbm','mlp']; MODEL_LABELS=['LR','RF','XGBoost','LightGBM','MLP']; MODEL_COLOR=dict(zip(MODELS,[COLORS[x] for x in ['blue','coral','teal','orange','purple']]))
WINDOWS=[3,6,12,18,24]; WINDOW_COLOR=dict(zip(WINDOWS,[COLORS[x] for x in ['blue','coral','teal','orange','purple']]))
SETS={'clinical_state':('Clinical State',COLORS['blue']),'observation':('Observation Process',COLORS['orange']),'clinical_state_treatment':('Clinical State And Treatment',COLORS['slate']),'full_model':('Full Model',COLORS['teal'])}
INK=COLORS['ink'];GRAY=COLORS['gray'];ZERO=COLORS['gray_light']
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
  ax.plot([pos,pos],[p10,p90],color=INK,lw=.7,zorder=3)
  for end in (p10,p90):ax.plot([pos-width*.23,pos+width*.23],[end,end],color=INK,lw=.7,zorder=4)
  ax.add_patch(Rectangle((pos-width/2,q1),width,max(q3-q1,1e-7),fc=light(color,.36),ec=GRAY,lw=.6,zorder=3));ax.plot([pos-width/2,pos+width/2],[med,med],color=INK,lw=1.1,zorder=4)
 else:
  ax.plot([p10,p90],[pos,pos],color=INK,lw=.7,zorder=3)
  for end in (p10,p90):ax.plot([end,end],[pos-width*.23,pos+width*.23],color=INK,lw=.7,zorder=4)
  ax.add_patch(Rectangle((q1,pos-width/2),max(q3-q1,1e-7),width,fc=light(color,.36),ec=GRAY,lw=.6,zorder=3));ax.plot([med,med],[pos-width/2,pos+width/2],color=INK,lw=1.1,zorder=4)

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

def draw_fig1a(fig, r):
    x, y, w, h = r
    ax = fig.add_axes([x + w * .02, y + h * .08, w * .96, h * .91])
    ax.set_axis_off(); ax.set_xlim(0, 10); ax.set_ylim(0, 8.95)
    def node(px, py, label, color, width=2.5):
        ax.add_patch(Rectangle((px-width/2, py-.5), width, 1,
                               facecolor=light(color, .6), edgecolor=color, lw=.8))
        ax.text(px, py, label, ha='center', va='center', fontsize=FONT['tick'], color=INK)
    for px, label, color in [(1.7, 'Clinical State\nRepresentation', COLORS['blue']),
                             (5, 'Observation Process\nInformation', COLORS['orange']),
                             (8.3, 'Recorded Treatment\nInformation', COLORS['slate'])]:
        node(px, 8.2, label, color, 2.9)
        ax.annotate('', (5, 6.55), (px, 7.65),
                    arrowprops=dict(arrowstyle='->', lw=.7, color=GRAY))
    node(5, 6, 'Clinical Record', COLORS['teal'], 3)
    for px, py, label, color in [
        (2.5, 4.2, 'Clinical State', COLORS['blue']),
        (7.5, 4.2, 'Observation Process', COLORS['orange']),
        (2.5, 2.6, 'Clinical State And\nTreatment', COLORS['slate']),
        (7.5, 2.6, 'Full Model', COLORS['teal'])]:
        node(px, py, label, color, 4.2)
        ax.annotate('', (px, py+.5), (5, 5.45),
                    arrowprops=dict(arrowstyle='->', lw=.55, color=GRAY))
    ax.annotate('', (2.5, 3.1), (2.5, 3.7),
                arrowprops=dict(arrowstyle='-', lw=.8, color=INK))
    ax.text(3.2, 3.4, 'TPG', fontsize=FONT['tick'], va='center', color=INK)
    ax.annotate('', (5.35, 2.6), (4.65, 2.6),
                arrowprops=dict(arrowstyle='-', lw=.8, color=INK))
    ax.text(5, 2.95, 'OPG', fontsize=FONT['tick'], ha='center', color=INK)
    ax.plot([4.6, 5.4], [4.2, 2.6], color=INK, lw=.8)
    ax.text(5.48, 3.55, 'CPG', fontsize=FONT['tick'], va='center', color=INK)
    ax.text(5, 1.58, 'Clinical Record Gain Decomposition',
            ha='center', fontsize=FONT['category'], color=INK)
    ax.text(5, 1.1, 'CPG = TPG + OPG', ha='center',
            fontsize=FONT['category'], color=INK)
    ax.text(5, .47, 'LR  ·  RF  ·  XGBoost  ·  LightGBM  ·  MLP',
            ha='center', fontsize=FONT['compact'], color=INK)
