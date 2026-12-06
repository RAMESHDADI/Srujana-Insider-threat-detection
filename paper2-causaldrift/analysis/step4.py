am=['trigger_acc','kendall_tau','edge_f1','involved_jaccard']
A42=ATT['r4.2'].copy(); A42f=ATT['r4.2feat'].copy(); A42f=A42f[A42f.explainer.isin(['TP','GC','CMAN'])]; A42f['explainer']+='-feat'
A=dict(r42=pd.concat([A42,A42f]), r52=ATT['r5.2'], loso=AL)
keys=dict(r42=K,r52=K,loso=KL)
AT=[]; AWX=[]
for s,a in A.items():
    for w in ['retrospective','at-alert']:
        g=a[a.window==w].groupby('explainer')[am].mean()
        for e,row in g.iterrows(): AT.append(dict(setting=s,window=w,explainer=e,**row.round(3).to_dict()))
        pr=a[a.window==w].groupby(keys[s]+['explainer'])[am].mean().reset_index()
        c=pr[pr.explainer=='CMAN']
        for e in sorted(set(pr.explainer)-{'CMAN'}):
            AWX+=[dict(setting=s,window=w,**x) for x in pair(c,pr[pr.explainer==e],keys[s],['trigger_acc','involved_jaccard'],'CMAN vs '+e)]
AT=pd.DataFrame(AT); AT.to_csv('p2/T_attribution.csv',index=False); AWX=pd.DataFrame(AWX); AWX.to_csv('p2/T_attribution_wilcoxon.csv',index=False)
piv=AT.pivot_table(index='explainer',columns=['setting','window'],values='trigger_acc'); print(piv.round(3).to_string())
print(AWX[AWX.metric=='trigger_acc'][['setting','window','comparison','mean_a','mean_b','wins_a','n','p']].round(4).to_string(index=False))
# per-scenario trigger accuracy, retrospective
for s,a in A.items():
    print(s, a[a.window=='retrospective'].groupby(['explainer','scenario']).trigger_acc.mean().unstack().round(3).loc[['CMAN','Attention','GC','Prior']].to_string())
