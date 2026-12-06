import pandas as pd, numpy as np, glob, os
from scipy import stats
import pathlib
H = pathlib.Path(__file__).resolve().parents[1] if "__file__" in dir() else pathlib.Path("..").resolve()
REPO = H.parent                                   # repository root (Paper 1 results live in REPO/results)
def f1(d,name): return glob.glob(f'{d}/**/{name}',recursive=True)[0]
SRC={'r4.2':f'{H}/results/r4.2','r4.2feat':f'{H}/results/r4.2_feature_normalised_attribution','r5.2':f'{H}/results/r5.2'}
LOSO={s:f'{H}/results/loso_r5.2/held_out_scenario_{s}' for s in (1,2,3,4)}
R={k:pd.read_csv(f1(v,'results_per_fold.csv')) for k,v in SRC.items()}
ATT={k:pd.read_csv(f1(v,'attribution.csv')) for k,v in SRC.items()}
def cat(name): return pd.concat([pd.read_csv(f1(d,name)) for d in LOSO.values()],ignore_index=True).drop_duplicates()
RL, AL = cat('results_per_fold.csv'), cat('attribution.csv')
P1={'r4.2':pd.read_csv(f'{REPO}/results/r4.2/results_per_fold.csv'),
    'r5.2':pd.read_csv(f'{REPO}/results/r5.2/results_per_fold.csv'),
    'loso':pd.read_csv(f'{REPO}/results/loso_r5.2/LOSO_results_per_fold.csv')}
F='CausalDrift-H (FINAL MODEL)'; O='CausalDrift-H + label-free drift (open-set)'; P1F='SemDrift-HEW hybrid (FINAL MODEL)'
print({k:(len(v[['seed','fold']].drop_duplicates()),v.method.nunique()) for k,v in R.items()})
print('LOSO runs', RL.groupby('held_out_scenario').apply(lambda g: len(g[['seed','fold']].drop_duplicates())).to_dict())
os.makedirs('p2',exist_ok=True)
M=['det_auroc','det_auprc','pred_auprc','det_recall_at_1pct_fpr','user_detection_rate','user_false_alarm_rate','mean_lead_days']
def ms(df,meths):
    g=df[df.method.isin(meths)].groupby('method')[M].agg(['mean','std'])
    t=pd.DataFrame({m:g[(m,'mean')].map('{:.3f}'.format)+' ± '+g[(m,'std')].map('{:.3f}'.format) for m in M})
    return t.loc[[m for m in meths if m in t.index]]
order=[F,O,'CausalDrift-Net','GBDT (kinematic features)','Isolation Forest (kinematic features)',
 'Hybrid baseline: Transformer + GBDT (raw)','Baseline: GBDT (raw)','Baseline: Transformer (raw)','Baseline: LSTM (raw)',
 'Baseline: CNN-LSTM (raw)','Baseline: LSTM autoencoder (raw)','Baseline: Isolation Forest (raw)']
for rel in ['r4.2','r5.2']:
    t=ms(R[rel],order)
    p=P1[rel][P1[rel].method==P1F][M].agg(['mean','std']); t.loc['Paper 1: SemDrift-HEW']=[f"{p.loc['mean',m]:.3f} ± {p.loc['std',m]:.3f}" for m in M]
    t.to_csv(f'p2/T_main_{rel}.csv'); print(rel); print(t[['det_auprc','det_recall_at_1pct_fpr','user_detection_rate','mean_lead_days']].to_string())
