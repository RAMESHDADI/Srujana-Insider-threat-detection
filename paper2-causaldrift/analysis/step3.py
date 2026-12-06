N='CausalDrift-Net'; rows=[]
for rel in ['r4.2','r5.2']:
    r=R[rel]
    for b in ['abl: state only (no kinematics)','abl: no velocity / acceleration','abl: single scale (7-day)','abl: static baseline','abl: no gating / role reset / dept.','abl: no cross-modal attention','abl: GRU instead of TCN']:
        if b in set(r.method): rows+=[dict(release=rel,**x) for x in pair(r[r.method==N],r[r.method==b],K,M,b)]
AB=pd.DataFrame(rows); AB.to_csv('p2/T_ablation_network.csv',index=False)
print(AB[AB.metric.isin(['det_auprc','mean_lead_days'])].round(4).to_string(index=False))
# LOSO
KL=['held_out_scenario','seed','fold']; p1l=P1['loso'][P1['loso'].method==P1F]
LR=[]
for name in [F,O]:
    LR+=pair(RL[RL.method==name],p1l,KL,M,name+' vs Paper 1')
LW=pd.DataFrame(LR); LW.to_csv('p2/T_loso_vs_paper1.csv',index=False)
print(LW[LW.metric.isin(['det_auprc','det_recall_at_1pct_fpr','user_detection_rate','user_false_alarm_rate'])].round(4).to_string(index=False))
lmeth=[O,F,'GBDT (kinematic features)','Baseline: GBDT (raw)','Hybrid baseline: Transformer + GBDT (raw)','Baseline: LSTM autoencoder (raw)','Baseline: CNN-LSTM (raw)']
LT=RL[RL.method.isin(lmeth)].groupby(['method','held_out_scenario'])[['det_auprc','user_detection_rate']].mean().unstack()
p1t=p1l.groupby('held_out_scenario')[['det_auprc','user_detection_rate']].mean().unstack()
LT.loc['Paper 1: SemDrift-HEW']=p1t; LT.round(3).to_csv('p2/T_loso.csv'); print(LT.round(3).to_string())
print('pooled mean', RL[RL.method.isin(lmeth)].groupby('method')[['det_auprc','user_detection_rate','det_recall_at_1pct_fpr','user_false_alarm_rate']].mean().round(3).to_string())
print('P1 pooled', p1l[['det_auprc','user_detection_rate','det_recall_at_1pct_fpr','user_false_alarm_rate']].mean().round(3).to_dict())
