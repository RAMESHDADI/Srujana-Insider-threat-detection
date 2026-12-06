K=['seed','fold']
def pair(A,B,keys,metrics,label):
    m=A.merge(B,on=keys,suffixes=('_a','_b')); out=[]
    for k in metrics:
        a,b=m[k+'_a'],m[k+'_b']; ok=~(a.isna()|b.isna()); a,b=a[ok].values,b[ok].values
        p=stats.wilcoxon(a,b).pvalue if np.any(a!=b) else 1.0
        out.append(dict(comparison=label,metric=k,n=len(a),mean_a=a.mean(),mean_b=b.mean(),wins_a=int((a>b).sum()),p=p))
    return out
rows=[]
for rel in ['r4.2','r5.2']:
    r=R[rel]; fin=r[r.method==F]
    rows+= [dict(release=rel,**x) for x in pair(fin,P1[rel][P1[rel].method==P1F],K,M,'vs Paper 1 SemDrift-HEW')]
    for b in ['Hybrid baseline: Transformer + GBDT (raw)','Baseline: GBDT (raw)','GBDT (kinematic features)','CausalDrift-Net',
              'Hybrid: state only (no kinematics)','abl: state only (no kinematics)','abl: no velocity / acceleration',
              'abl: single scale (7-day)','abl: static baseline','abl: no gating / role reset / dept.','abl: no cross-modal attention','abl: GRU instead of TCN']:
        if b in set(r.method): rows+=[dict(release=rel,**x) for x in pair(fin,r[r.method==b],K,M,'vs '+b)]
W=pd.DataFrame(rows); W.to_csv('p2/T_wilcoxon.csv',index=False)
show=W[W.metric.isin(['det_auprc','det_recall_at_1pct_fpr','user_detection_rate','user_false_alarm_rate','mean_lead_days'])]
print(show.round(4).to_string(index=False))
# ablations of the network alone
abl=['CausalDrift-Net','abl: state only (no kinematics)','abl: no velocity / acceleration','abl: single scale (7-day)','abl: static baseline','abl: no gating / role reset / dept.','abl: no cross-modal attention','abl: GRU instead of TCN','Hybrid: state only (no kinematics)']
for rel in ['r4.2','r5.2']:
    print(rel, R[rel][R[rel].method.isin(abl)].groupby('method')[['det_auprc','det_recall_at_1pct_fpr','mean_lead_days']].mean().round(3).to_string())
