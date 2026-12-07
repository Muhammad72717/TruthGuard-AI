import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix

p=Path('reports'); m=Path('models')
b=pd.read_csv(p/'bert_validation_predictions.csv')
l=pd.read_csv(p/'linguistic_validation_predictions.csv')
v=pd.read_csv('data/splits/validation.csv')
t=pd.read_csv('data/splits/train.csv')
for frame in (b,l):
    if len(frame)!=len(v) or not np.array_equal(frame.actual_label.to_numpy(),v.label.to_numpy()):
        raise ValueError('Validation prediction alignment check failed')
# Original scripts used identical validation ordering, without shuffle.
def norm(s):
    return s.fillna('').astype(str).str.lower().str.replace(r'\s+',' ',regex=True).str.strip()
keep=~norm(v.text).isin(set(norm(t.text)))
X=np.column_stack([1-b.probability_real.to_numpy(),l.probability_fake.to_numpy()])[keep.to_numpy()]
y=(v.label.to_numpy()[keep.to_numpy()]=='fake').astype(int)
if not np.isfinite(X).all() or ((X<0)|(X>1)).any(): raise ValueError('Invalid probabilities')
model=LogisticRegression(max_iter=1000,random_state=42)
cv=StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
prob=cross_val_predict(model,X,y,cv=cv,method='predict_proba')[:,1]
pred=(prob>=.5).astype(int)
model.fit(X,y)
metrics={'evaluation':'Five-fold out-of-fold stacking on existing validation predictions; not independent test','records':len(y),'excluded_training_body_overlap':int((~keep).sum()),'accuracy':accuracy_score(y,pred),'macro_f1':f1_score(y,pred,average='macro'),'precision_fake':precision_score(y,pred,zero_division=0),'recall_fake':recall_score(y,pred,zero_division=0),'f1_fake':f1_score(y,pred,zero_division=0),'roc_auc_fake':roc_auc_score(y,prob),'confusion_matrix_fake_real':confusion_matrix(y,pred,labels=[1,0]).tolist(),'input_order':['bert_probability_fake','linguistic_probability_fake'],'coefficients':model.coef_[0].tolist(),'intercept':float(model.intercept_[0])}
joblib.dump(model,m/'decision_fusion_model.joblib')
(p/'decision_fusion_validation_metrics.json').write_text(json.dumps(metrics,indent=2),encoding='utf-8')
pd.DataFrame({'actual_label':np.where(y==1,'fake','real'),'predicted_label':np.where(pred==1,'fake','real'),'probability_fake':prob}).to_csv(p/'decision_fusion_validation_predictions.csv',index=False)
print(json.dumps(metrics,indent=2))
print('Saved models/decision_fusion_model.joblib')
