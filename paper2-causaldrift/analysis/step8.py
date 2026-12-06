exec(pathlib.Path(max(_helper_files, key=os.path.getctime)).read_text(encoding="utf-8")); apply_figure_style(sizes=(9,8,7)); checks={}
# Methods: fig03_main_results.png
# 1. Per-run results of the 25 paired runs (5 seeds x 5 user folds) on CERT r4.2 and r5.2 were averaged per method.
# 2. Paper 1 values are its final model's per-run results on the same folds, from the public repository.
# 3. Bars show the mean, whiskers one standard deviation across runs; the printed value is the final model's mean.
fig,axs=plt.subplots(2,3,figsize=(7.2,4.6),sharey=True)
for i,rel in enumerate(['r4.2','r5.2']):
    r=R[rel]; p=P1[rel][P1[rel].method==P1F]
    for j,(k,t) in enumerate([('det_auprc','Detection AUC-PR'),('det_recall_at_1pct_fpr','Recall at 1% FPR'),('user_detection_rate','Insiders detected')]):
        ax=axs[i,j]; mu=[];sd=[]
        for m in meths:
            v=p[k] if m=='PAPER1' else r[r.method==m][k]; mu.append(v.mean()); sd.append(v.std())
        y=np.arange(len(meths))[::-1]
        ax.barh(y,mu,xerr=sd,color=[BLUE if m==F else ORANGE if m=='PAPER1' else GREY for m in meths],error_kw=dict(lw=0.6,capsize=0),height=0.7)
        ax.set_xlim(0,1.25); ax.set_xticks([0,0.5,1]); ax.set_title(f'{rel}: {t}',fontsize=8)
        ax.text(mu[0]+sd[0]+0.03,y[0],f'{mu[0]:.3f}',va='center',fontsize=6.5,color=BLUE)
    axs[i,0].set_yticks(np.arange(len(meths))[::-1]); axs[i,0].set_yticklabels([labs[m] for m in meths],fontsize=7)
fig.tight_layout(); finish(fig,'fig03_main_results')

# Methods: fig06_loso.png
# 1. Leave-one-scenario-out on r5.2: all insiders of one scenario are removed from training and validation and appear only in test; 15 runs per held-out scenario.
# 2. Share of the held-out insiders flagged at the 1% false-positive threshold (left) and detection AUC-PR (right), mean over runs; Paper 1 values are its LOSO runs on the same splits.
fig,axs=plt.subplots(1,2,figsize=(7.2,3.3))
for ax,k,t in zip(axs,['user_detection_rate','det_auprc'],['Unseen insiders detected','Detection AUC-PR on unseen scenario']):
    for j,m in enumerate(lm):
        v=(p1l if m=='PAPER1' else RL[RL.method==m]).groupby('held_out_scenario')[k].mean()
        ax.bar(np.arange(4)+(j-2.5)*0.13,v.values,width=0.13,color=cols[j],label=ll[j],edgecolor='white',lw=0.3)
    ax.set_xticks(range(4)); ax.set_xticklabels([f'Scenario {s}' for s in range(1,5)]); ax.set_title(t,fontsize=8); ax.set_ylim(0,1.02 if k=='user_detection_rate' else 0.6)
h,l=axs[0].get_legend_handles_labels(); fig.legend(h,l,frameon=False,fontsize=6.5,ncol=3,loc='lower center',bbox_to_anchor=(0.5,-0.02))
fig.tight_layout(rect=(0,0.1,1,1)); finish(fig,'fig06_loso')

# Methods: fig08_coupling.png
# 1. Weeks of test users in which two or more modalities exceed their benign 99th percentile were labelled malicious or benign from the answer key.
# 2. Each score was turned into a per-run AUC for separating malicious from benign bursts: Granger coupling strength, number of drifting modalities, summed drift magnitude.
# 3. Bars are the mean over runs (25, 25, 60) for the primary (modality-level) attribution signal; whiskers 1 s.d.
fig,ax=plt.subplots(figsize=(3.5,2.6))
for j,(k,l,c) in enumerate([('auc_coupling','Granger coupling',BLUE),('auc_count','Number of drifting modalities',GREY),('auc_mag','Drift magnitude','#555555')]):
    g=sub.groupby('setting')[k]; mu=g.mean().reindex(['r4.2','r5.2','loso']); sd=g.std().reindex(['r4.2','r5.2','loso'])
    ax.bar(np.arange(3)+(j-1)*0.25,mu,yerr=sd,width=0.25,color=c,label=l,error_kw=dict(lw=0.6))
ax.axhline(0.5,color=DARK,lw=0.6,ls=':'); ax.set_xticks(range(3)); ax.set_xticklabels(['r4.2','r5.2','r5.2 LOSO']); ax.set_ylim(0.3,1.1); ax.set_yticks(np.arange(0.3,1.01,0.1)); ax.set_ylabel('AUC, malicious vs benign bursts')
ax.legend(frameon=False,fontsize=6.5,loc='upper left',ncol=1)
fig.tight_layout(); finish(fig,'fig08_coupling',w=3.5)
print(checks)
