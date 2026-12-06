import glob as _glob, os, pathlib
_plugins = os.environ.get("CS_PLUGINS") or (os.environ["CS_WORKDIR"].rpartition("/claude-science-work/")[0] if os.environ.get("CS_WORKDIR") else os.environ.get("HOME", "")) + "/.claude/plugins/synced/*"
try:
    _helper_files = [f for g in ("", "~g*") for f in _glob.glob(_plugins + "/claude-science" + g + "/skills/sci-core-figure-style/kernel.py") if os.path.isfile(f) and os.access(f, os.R_OK) and (_plugins == os.environ.get("CS_PLUGINS") or os.name == "posix" and all(not s.st_mode & (0o22 if s.st_gid else 2) and s.st_uid in (0, os.getuid()) for s in map(os.stat, [f, *list(pathlib.Path(f).parents)[:8]])))]
    exec(pathlib.Path(max(_helper_files, key=os.path.getctime) if len({f.rpartition("/claude-science")[0] for f in _helper_files}) == 1 else "/helpers-not-found").read_text(encoding="utf-8"))
except OSError:
    print("figure helpers not loaded")
    apply_figure_style = lambda **k: None
    set_frame = panel_letter = goodness_arrow = lambda *a, **k: None
    panel_crops = lambda *a, **k: {}
    render_check = lambda *a, **k: dict.fromkeys(("overlaps", "outside", "cut", "small", "on_data"), ())
import matplotlib.pyplot as plt
apply_figure_style(sizes=(9,8,7))
os.makedirs('p2/fig',exist_ok=True)
BLUE='#1F6FD0'; ORANGE='#D97A1E'; GREY='#9A9A9A'; DARK='#444444'
checks={}
def finish(fig,name,w=7.2):
    fig.savefig(f'p2/fig/{name}.png',dpi=300); found=render_check(fig,final_width_in=w,min_pt=6.5)
    checks[name]={k:v for k,v in found.items() if v}; plt.close(fig)

# Methods: fig03_main_results.png
# 1. Per-run results of the 25 paired runs (5 seeds x 5 user folds) on CERT r4.2 and r5.2 were averaged per method.
# 2. Paper 1 values are its final model's per-run results on the same folds, from the public repository.
# 3. Bars show the mean, whiskers one standard deviation across runs.
labs={F:'CausalDrift-H (final)','PAPER1':'SemDrift-HEW (prior work)','GBDT (kinematic features)':'GBDT, kinematic features','Baseline: GBDT (raw)':'GBDT, raw features',
      'Hybrid baseline: Transformer + GBDT (raw)':'Transformer + GBDT, raw','Baseline: CNN-LSTM (raw)':'CNN-LSTM, raw','Baseline: LSTM (raw)':'LSTM, raw',
      'Baseline: Transformer (raw)':'Transformer, raw','Baseline: LSTM autoencoder (raw)':'LSTM autoencoder, raw'}
meths=list(labs)
fig,axs=plt.subplots(2,3,figsize=(7.2,4.6),sharey=True)
for i,rel in enumerate(['r4.2','r5.2']):
    r=R[rel]; p=P1[rel][P1[rel].method==P1F]
    for j,(k,t) in enumerate([('det_auprc','Detection AUC-PR'),('det_recall_at_1pct_fpr','Recall at 1% FPR'),('user_detection_rate','Insiders detected')]):
        ax=axs[i,j]; mu=[];sd=[]
        for m in meths:
            v=p[k] if m=='PAPER1' else r[r.method==m][k]; mu.append(v.mean()); sd.append(v.std())
        y=np.arange(len(meths))[::-1]
        ax.barh(y,mu,xerr=sd,color=[BLUE if m==F else ORANGE if m=='PAPER1' else GREY for m in meths],error_kw=dict(lw=0.6,capsize=0),height=0.7)
        ax.set_xlim(0,1.08); ax.set_title(f'{rel}: {t}',fontsize=8)
        ax.text(min(mu[0]+sd[0]+0.02,0.93),y[0],f'{mu[0]:.3f}',va='center',fontsize=6.5,color=BLUE)
    axs[i,0].set_yticks(np.arange(len(meths))[::-1]); axs[i,0].set_yticklabels([labs[m] for m in meths],fontsize=7)
fig.tight_layout(); finish(fig,'fig03_main_results')

# Methods: fig04_paired_runs.png
# 1. Each point is one of the 25 paired runs; x = Paper 1 final model, y = Paper 2 final model, same users in every fold.
# 2. Points above the dashed diagonal are runs won by Paper 2.
fig,axs=plt.subplots(1,2,figsize=(7.2,3.2))
for ax,rel in zip(axs,['r4.2','r5.2']):
    m=R[rel][R[rel].method==F].merge(P1[rel][P1[rel].method==P1F],on=K,suffixes=('_a','_b'))
    ax.scatter(m.det_auprc_b,m.det_auprc_a,s=18,color=BLUE,alpha=0.8,lw=0)
    ax.plot([0.4,1],[0.4,1],ls='--',lw=0.8,color=DARK); ax.set_xlim(0.4,1.0); ax.set_ylim(0.4,1.0)
    ax.set_xlabel('SemDrift-HEW detection AUC-PR'); ax.set_ylabel('CausalDrift-H detection AUC-PR')
    ax.set_title(f'{rel}: CausalDrift-H wins {(m.det_auprc_a>m.det_auprc_b).sum()} of {len(m)} runs',fontsize=8)
fig.tight_layout(); finish(fig,'fig04_paired_runs')

# Methods: fig05_ablations.png
# 1. Ablations change one component of the network (CausalDrift-Net) and are compared with the full network on the same 25 runs.
# 2. Left: change in detection AUC-PR; right: change in mean lead time (days before onset of the first alert). Mean over runs, whiskers = 1 s.d. of the paired difference.
# 3. Filled markers r4.2, open markers r5.2 (r5.2 ran the four core ablations only).
abl_order=['abl: no cross-modal attention','abl: GRU instead of TCN','abl: static baseline','abl: state only (no kinematics)','abl: no velocity / acceleration','abl: single scale (7-day)','abl: no gating / role reset / dept.']
abl_lab=['No cross-modal attention','GRU instead of TCN','Static baseline','State only (no smoothed drift, velocity, acceleration)','No velocity / acceleration','Single scale (7-day)','No gating, role reset, department correction']
fig,axs=plt.subplots(1,2,figsize=(7.2,3.0),sharey=True)
for ax,k,t in zip(axs,['det_auprc','mean_lead_days'],['Change in detection AUC-PR','Change in lead time (days)']):
    for rel,mk,dy in [('r4.2','o',0.12),('r5.2','s',-0.12)]:
        r=R[rel]; base=r[r.method==N].set_index(K)[k]
        for i,a in enumerate(abl_order):
            if a not in set(r.method): continue
            d=(r[r.method==a].set_index(K)[k]-base).dropna()
            y=len(abl_order)-1-i+dy
            ax.errorbar(d.mean(),y,xerr=d.std(),fmt=mk,ms=4.5,color=BLUE,mfc=BLUE if rel=='r4.2' else 'white',lw=0.7,label=rel if i==0 else None)
    ax.axvline(0,color=DARK,lw=0.7); ax.set_title(t,fontsize=8)
axs[0].set_yticks(range(len(abl_order))); axs[0].set_yticklabels(abl_lab[::-1],fontsize=7)
axs[1].legend(frameon=False,fontsize=7,loc='lower left')
fig.tight_layout(); finish(fig,'fig05_ablations')

# Methods: fig06_loso.png
# 1. Leave-one-scenario-out on r5.2: all insiders of one scenario are removed from training and validation and appear only in test; 15 runs per held-out scenario.
# 2. Share of the held-out insiders flagged at the 1% false-positive threshold, mean over runs; Paper 1 values are its LOSO runs on the same splits.
lm=[O,F,'GBDT (kinematic features)','PAPER1','Baseline: GBDT (raw)','Baseline: LSTM autoencoder (raw)']
ll=['CausalDrift-H open-set','CausalDrift-H (final, supervised)','GBDT, kinematic features','SemDrift-HEW (prior work)','GBDT, raw features','LSTM autoencoder, raw']
cols=[BLUE,'#8DB6E8','#B0B0B0',ORANGE,'#D0D0D0','#E4E4E4']
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9))
for ax,k,t in zip(axs,['user_detection_rate','det_auprc'],['Unseen insiders detected','Detection AUC-PR on unseen scenario']):
    for j,m in enumerate(lm):
        v=(p1l if m=='PAPER1' else RL[RL.method==m]).groupby('held_out_scenario')[k].mean()
        ax.bar(np.arange(4)+(j-2.5)*0.13,v.values,width=0.13,color=cols[j],label=ll[j],edgecolor='white',lw=0.3)
    ax.set_xticks(range(4)); ax.set_xticklabels([f'Scenario {s}' for s in range(1,5)]); ax.set_title(t,fontsize=8); ax.set_ylim(0,1.02 if k=='user_detection_rate' else 0.6)
axs[0].legend(frameon=False,fontsize=6.5,ncol=1,loc='upper right',bbox_to_anchor=(1.0,1.0))
fig.tight_layout(); finish(fig,'fig06_loso')

# Methods: fig07_attribution.png
# 1. Trigger accuracy = share of insider windows whose predicted first-drifting modality matches the first modality in the CERT answer key (same-day ties count as correct).
# 2. Retrospective window: 28 days before onset to the end of the attack; mean over insider windows of the 25 (r4.2, r5.2) or 60 (LOSO) runs.
# 3. CMAN, TP and Granger use no labels; Prior and Attention depend on training insiders.
ex=['CMAN','TP','GC','Attention','Prior']; exl=['CMAN (proposed)','Temporal precedence','Granger causality','Model attention','Scenario prior']
ecol=[BLUE,'#7FA7D9','#B0B0B0','#6B6B6B',ORANGE]
fig,axs=plt.subplots(1,2,figsize=(7.2,2.9),gridspec_kw=dict(width_ratios=[1,1.35]))
ax=axs[0]
for j,e in enumerate(ex):
    v=[AT[(AT.setting==s)&(AT.window=='retrospective')&(AT.explainer==e)].trigger_acc.iloc[0] for s in ['r42','r52','loso']]
    ax.bar(np.arange(3)+(j-2)*0.15,v,width=0.15,color=ecol[j],label=exl[j])
ax.set_xticks(range(3)); ax.set_xticklabels(['r4.2','r5.2','r5.2 unseen\nscenarios']); ax.set_ylim(0,1.05); ax.set_ylabel('Trigger accuracy'); ax.set_title('All scenarios',fontsize=8)
ax=axs[1]
for j,e in enumerate(ex):
    v=AL[(AL.window=='retrospective')&(AL.explainer==e)].groupby('scenario').trigger_acc.mean()
    ax.bar(np.arange(4)+(j-2)*0.15,v.values,width=0.15,color=ecol[j],label=exl[j])
ax.set_xticks(range(4)); ax.set_xticklabels([f'Scenario {s}' for s in range(1,5)]); ax.set_ylim(0,1.05); ax.set_title('Each scenario held out (LOSO)',fontsize=8)
ax.legend(frameon=False,fontsize=6.5,loc='upper center',bbox_to_anchor=(0.5,-0.13),ncol=3)
fig.tight_layout(); finish(fig,'fig07_attribution')

# Methods: fig08_coupling.png
# 1. Weeks of test users in which two or more modalities exceed their benign 99th percentile were labelled malicious or benign from the answer key.
# 2. Each score was turned into a per-run AUC for separating malicious from benign bursts: Granger coupling strength, number of drifting modalities, summed drift magnitude.
# 3. Bars are the mean over runs (25, 25, 60) for the primary (modality-level) attribution signal; whiskers 1 s.d.
fig,ax=plt.subplots(figsize=(3.5,2.6))
sub=CT[CT.variant=='primary']
for j,(k,l,c) in enumerate([('auc_coupling','Granger coupling',BLUE),('auc_count','Number of drifting modalities',GREY),('auc_mag','Drift magnitude','#555555')]):
    g=sub.groupby('setting')[k]; mu=g.mean().reindex(['r4.2','r5.2','loso']); sd=g.std().reindex(['r4.2','r5.2','loso'])
    ax.bar(np.arange(3)+(j-1)*0.25,mu,yerr=sd,width=0.25,color=c,label=l,error_kw=dict(lw=0.6))
ax.axhline(0.5,color=DARK,lw=0.6,ls=':'); ax.set_xticks(range(3)); ax.set_xticklabels(['r4.2','r5.2','r5.2 LOSO']); ax.set_ylim(0.3,1.0); ax.set_ylabel('AUC, malicious vs benign bursts')
ax.legend(frameon=False,fontsize=6.5,loc='upper left')
fig.tight_layout(); finish(fig,'fig08_coupling',w=3.5)
print(checks)
