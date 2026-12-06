from sklearn.metrics import roc_auc_score
def ld(d,name): return pd.read_csv(f1(d,name))
CP={'r4.2':ld(SRC['r4.2'],'coupling.csv').assign(variant='primary'),'r5.2':ld(SRC['r5.2'],'coupling.csv'),'loso':cat('coupling.csv')}
out=[]
for s,c in CP.items():
    kk=(KL if s=='loso' else K)+['variant']
    for k,g in c.groupby(kk):
        if g.mal.nunique()==2:
            out.append(dict(setting=s,**dict(zip(kk,k)),auc_coupling=roc_auc_score(g.mal,g.coupling),auc_count=roc_auc_score(g.mal,g.n_drifting),auc_mag=roc_auc_score(g.mal,g.drift_sum)))
CT=pd.DataFrame(out); CT.to_csv('p2/T_coupling_runs.csv',index=False)
for (s,v),g in CT.groupby(['setting','variant']):
    print(s,v,len(g),g[['auc_coupling','auc_count','auc_mag']].mean().round(3).to_dict(),'coup>count',(g.auc_coupling>g.auc_count).sum(),'p=%.2g'%stats.wilcoxon(g.auc_coupling,g.auc_count).pvalue)
for s,d in [('r4.2',SRC['r4.2']),('r5.2',SRC['r5.2'])]:
    fa=ld(d,'faithfulness.csv'); txt=f'{s} faith n={len(fa)} alert: trig={fa.drop_trigger.mean():.3f} others={fa.drop_others_mean.mean():.3f} largest={fa.trigger_largest.mean():.3f} p={stats.wilcoxon(fa.drop_trigger,fa.drop_others_mean).pvalue:.3g}'
    if 'drop_trigger_pred' in fa: txt+=f' | pred: trig={fa.drop_trigger_pred.mean():.3f} others={fa.drop_others_pred.mean():.3f} p={stats.wilcoxon(fa.drop_trigger_pred,fa.drop_others_pred).pvalue:.3g}'
    print(txt)
    sg=ld(d,'signatures.csv'); sg['m']=sg.nearest_scenario==sg.true_scenario
    print(s,'signature acc',round(sg.m.mean(),3),sg.groupby('true_scenario').m.mean().round(3).to_dict(),'n',len(sg))
    rc=ld(d,'role_change.csv'); print(s,'role-change weeks', rc.n_weeks_after.sum())
fa=ld(SRC['r4.2feat'],'faithfulness.csv'); print('r4.2(v1.1) pred faith', round(fa.drop_trigger_pred.mean(),3), round(fa.drop_others_pred.mean(),3), '%.3g'%stats.wilcoxon(fa.drop_trigger_pred,fa.drop_others_pred).pvalue)
nar=ld(SRC['r5.2'],'narratives.csv'); x=nar[(nar.window=='at-alert')&(nar.scenario==1)&nar.text.str.contains('Causal links')]
print(len(x)); print(x.text.iloc[0]); print(x.true_order.iloc[0])
