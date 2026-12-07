"""Compare saved models on identical overlap-filtered test records; no training."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, classification_report)
from features import feature_vector

P = Path('reports')
M = Path('models')

def norm(s):
    return s.fillna('').astype(str).str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()

train, val, test = [pd.read_csv(f'data/splits/{name}.csv') for name in ('train','validation','test')]
bert = pd.read_csv(P/'bert_test_predictions.csv')
if len(bert) != len(test) or not np.array_equal(bert.actual_label.to_numpy(), test.label.to_numpy()):
    raise ValueError('BERT test predictions do not align with original test labels.')
seen = set(norm(train.text)) | set(norm(val.text))
keep = ~norm(test.text).isin(seen)
df = test.loc[keep].copy()
y = df.label.to_numpy()
if not set(y) == {'fake','real'}: raise ValueError('Expected both classes')
# Match original baseline preprocessing; use the same row order as saved BERT predictions.
texts = df.title.fillna('') + ' ' + df.text.fillna('')
vec = joblib.load(M/'tfidf_vectorizer.joblib')
tfidf = joblib.load(M/'tfidf_logistic_model.joblib')
ling = joblib.load(M/'linguistic_logistic_model.joblib')
fusion = joblib.load(M/'decision_fusion_model.joblib')
def fake_prob(model, X, label='fake'):
    return model.predict_proba(X)[:, list(model.classes_).index(label)]
pt = fake_prob(tfidf, vec.transform(texts))
pl = fake_prob(ling, np.vstack([feature_vector(r.title,r.text) for r in df.itertuples()]))
pb = bert.loc[keep.to_numpy(),'probability_fake'].to_numpy()
X = np.column_stack([pb,pl])
pf = fake_prob(fusion,X,1)
probs = {'TFIDF':pt,'Linguistic':pl,'BERT':pb,'DecisionFusion':pf}
# Preserve each model's original tie-handling policy.
preds = {'TFIDF':tfidf.predict(vec.transform(texts)),
         'Linguistic':np.where(pl>=.5,'fake','real'),
         'BERT':bert.loc[keep.to_numpy(),'predicted_label'].to_numpy(),
         'DecisionFusion':np.where(pf>=.5,'fake','real')}
results = []
out = pd.DataFrame({'original_test_row':df.index,'actual_label':y})
for name,p in probs.items():
    if not np.isfinite(p).all() or ((p<0)|(p>1)).any(): raise ValueError(f'Invalid {name} probabilities')
    pred = preds[name]
    results.append({'model':name,'records':len(y),'accuracy':accuracy_score(y,pred),
        'precision_fake':precision_score(y,pred,pos_label='fake',zero_division=0),
        'recall_fake':recall_score(y,pred,pos_label='fake',zero_division=0),
        'f1_fake':f1_score(y,pred,pos_label='fake',zero_division=0),
        'macro_f1':f1_score(y,pred,average='macro'),
        'roc_auc_fake':roc_auc_score(y=='fake',p),
        'confusion_matrix_fake_real':confusion_matrix(y,pred,labels=['fake','real']).tolist(),
        'classification_report':classification_report(y,pred,labels=['fake','real'],output_dict=True,zero_division=0)})
    out[name+'_probability_fake']=p
    out[name+'_prediction']=pred
report={'evaluation':'Common overlap-filtered existing test split; previously inspected, not a fresh blind or external test',
        'original_test_records':len(test),'excluded_body_overlap':int((~keep).sum()),'retained_records':len(df),
        'limitations':'Exact normalized body filtering only. Saved BERT predictions assumed to retain original row order; label checks do not prove row identity. Publisher bias remains.', 'results':results}
(P/'all_models_test_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
out.to_csv(P/'all_models_test_predictions.csv',index=False)
print(pd.DataFrame(results)[['model','records','accuracy','precision_fake','recall_fake','macro_f1','roc_auc_fake']].to_string(index=False))
print(f'Excluded {int((~keep).sum())} overlapping test rows. Saved reports/all_models_test_metrics.json and reports/all_models_test_predictions.csv')
