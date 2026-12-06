for s,d in [('r4.2',SRC['r4.2']),('r5.2',SRC['r5.2'])]:
    fa=ld(d,'faithfulness.csv'); txt=f'{s} faith n={len(fa)} alert: trig={fa.drop_trigger.mean():.3f} others={fa.drop_others_mean.mean():.3f} largest={fa.trigger_largest.mean():.3f} p={stats.wilcoxon(fa.drop_trigger,fa.drop_others_mean).pvalue:.3g}'
    if 'drop_trigger_pred' in fa: txt+=f' | pred: trig={fa.drop_trigger_pred.mean():.3f} others={fa.drop_others_pred.mean():.3f} p={stats.wilcoxon(fa.drop_trigger_pred,fa.drop_others_pred).pvalue:.3g}'
    print(txt)
    sg=ld(d,'signatures.csv'); sg['m']=sg.nearest_scenario==sg.true_scenario
    print(s,'signature acc',round(sg.m.mean(),3),sg.groupby('true_scenario').m.mean().round(3).to_dict(),'n',len(sg))
    g=glob.glob(f'{d}/**/role_change.csv',recursive=True); print(s,'role-change weeks', pd.read_csv(g[0]).n_weeks_after.sum() if g else 'file absent')
fa=ld(SRC['r4.2feat'],'faithfulness.csv'); print('r4.2(v1.1) pred faith', round(fa.drop_trigger_pred.mean(),3), round(fa.drop_others_pred.mean(),3), '%.3g'%stats.wilcoxon(fa.drop_trigger_pred,fa.drop_others_pred).pvalue)
nar=ld(SRC['r5.2'],'narratives.csv'); x=nar[(nar.window=='at-alert')&nar.text.str.contains('Causal links')]
print(len(x), len(nar)); print(x.text.iloc[0]); print(x.true_order.iloc[0], x.scenario.iloc[0])
