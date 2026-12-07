"""TruthGuard decision fusion inference; uses existing trained checkpoints only."""
from pathlib import Path
import os
import numpy as np
import torch
import joblib
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoConfig, AutoModel
from torch import nn
from features import feature_vector, FEATURE_NAMES

ROOT = Path(__file__).resolve().parent
app = Flask(__name__)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.set_num_threads(min(4, os.cpu_count() or 1))
MODEL = TOKENIZER = LING = FUSION = None
MAX_LENGTH = 128

class OfflineBert(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.bert = AutoModel.from_config(config)
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(config.hidden_size, 2)
    def forward(self, input_ids, attention_mask):
        return self.classifier(self.dropout(self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[:, 0, :]))

def load_model():
    global MODEL, TOKENIZER, LING, FUSION, MAX_LENGTH
    m = ROOT / 'models'
    ckpt = torch.load(m/'bert_only_model.pt', map_location='cpu', weights_only=True)
    if ckpt['label_map'] != {'fake': 0, 'real': 1}: raise ValueError('Unexpected BERT label mapping')
    try:
        config = AutoConfig.from_pretrained(ckpt['model_name'], local_files_only=True)
    except OSError:
        from transformers import BertConfig
        if ckpt['model_name'] != 'bert-base-uncased': raise
        config = BertConfig()
    MODEL = OfflineBert(config)
    MODEL.load_state_dict(ckpt['state_dict'], strict=True)
    MODEL.to(DEVICE).eval()
    TOKENIZER = AutoTokenizer.from_pretrained(m/'bert_tokenizer', local_files_only=True, use_fast=True)
    MAX_LENGTH = int(ckpt['max_length'])
    LING = joblib.load(m/'linguistic_logistic_model.joblib')
    FUSION = joblib.load(m/'decision_fusion_model.joblib')
    assert list(FUSION.classes_) == [0, 1]
    assert 'fake' in LING.classes_

def bert_scores(ids, masks):
    with torch.inference_mode():
        return MODEL(ids.to(DEVICE), masks.to(DEVICE)).softmax(1)[:,0].cpu().numpy()

def ling_scores(features):
    return LING.predict_proba(features)[:,list(LING.classes_).index('fake')]

def fusion_scores(b, l):
    return FUSION.predict_proba(np.column_stack([b,l]))[:,1]

def analyze_text(title, text):
    combined = title+' '+text
    enc = TOKENIZER(combined, truncation=True, padding='max_length', max_length=MAX_LENGTH, return_tensors='pt', return_offsets_mapping=True, return_special_tokens_mask=True)
    ids, masks = enc['input_ids'], enc['attention_mask']
    b = float(bert_scores(ids,masks)[0])
    feat = feature_vector(title,text).reshape(1,-1)
    l = float(ling_scores(feat)[0]); p = float(fusion_scores([b],[l])[0])
    # Group WordPieces by original word; keep linguistic branch fixed during masking.
    groups = {}
    for i,w in enumerate(enc.word_ids()):
        if w is not None and not enc['special_tokens_mask'][0,i] and masks[0,i]: groups.setdefault(w,[]).append(i)
    candidates = list(groups.values())[:24]
    impacts = []
    if candidates:
        altered = ids.repeat(len(candidates),1)
        for j, positions in enumerate(candidates): altered[j,positions] = TOKENIZER.mask_token_id
        scores = np.concatenate([bert_scores(altered[k:k+8],masks.repeat(len(altered[k:k+8]),1)) for k in range(0,len(altered),8)])
        changed = fusion_scores(scores,np.full(len(scores),l))
        for positions,q in zip(candidates,changed):
            start=int(enc['offset_mapping'][0,positions[0],0]); end=int(enc['offset_mapping'][0,positions[-1],1])
            impacts.append({'word':combined[start:end], 'impact':round(float(q-p),5)}) # real score drop = masked fake - original fake
    impacts.sort(key=lambda x:abs(x['impact']),reverse=True)
    # Replace each raw feature by its training mean, holding BERT and other features fixed.
    baseline = LING.named_steps['scaler'].mean_
    variants = np.repeat(feat,len(FEATURE_NAMES),axis=0)
    variants[np.arange(len(FEATURE_NAMES)),np.arange(len(FEATURE_NAMES))]=baseline
    lp=ling_scores(variants); changed=fusion_scores(np.full(len(lp),b),lp)
    features=[{'name':n,'value':round(float(v),4),'impact':round(float(p-q)*100,4)} for n,v,q in zip(FEATURE_NAMES,feat[0],changed)]
    coef=FUSION.coef_[0]
    return {'label':'FAKE' if p>=.5 else 'REAL','probability_fake':round(p*100,2),'probability_real':round((1-p)*100,2),'model_score':round(max(p,1-p)*100,2),'features':features,'token_impacts':impacts[:12], 'fusion':{'bert_fake_percent':round(b*100,2),'linguistic_fake_percent':round(l*100,2),'bert_logit_term':round(float(coef[0]*b),4),'linguistic_logit_term':round(float(coef[1]*l),4),'intercept':round(float(FUSION.intercept_[0]),4)}, 'warning':'Dataset-trained classifier, not a fact checker. Publisher bias remains. Token masking covers the first 24 word groups within the BERT input; linguistic impacts replace one feature with its training mean. Positive linguistic impact supports FAKE; token impact is original minus masked REAL probability.'}

@app.route('/')
def home(): return render_template('index.html',ready=MODEL is not None)

@app.route('/api/analyze',methods=['POST'])
def analyze():
    if MODEL is None: return jsonify(error='Models not loaded.'),503
    data=request.get_json(silent=True) or {}
    title=str(data.get('title','')).strip(); text=str(data.get('text','')).strip()
    if len((title+' '+text).strip())<40: return jsonify(error='Provide at least 40 characters.'),400
    if len(title)+len(text)>100000: return jsonify(error='Input too long.'),400
    return jsonify(analyze_text(title,text))



@app.route("/favicon.ico")
def truthguard_favicon():
    from flask import send_from_directory
    return send_from_directory(
        app.static_folder,
        "favicon.svg",
        mimetype="image/svg+xml"
    )



@app.route("/analytics")
def research_analytics():
    import json
    from pathlib import Path
    from flask import render_template

    folder = Path(app.static_folder) / "research"

    figures = [
        {"file": p.name,
         "title": p.stem[3:].replace("_", " ").title()}
        for p in sorted(folder.glob("*.png"))
    ]

    path = Path(app.root_path) / "reports/robustness_metrics.json"
    robustness = json.loads(
        path.read_text(encoding="utf-8")
    )["results"] if path.exists() else []

    return render_template(
        "analytics.html",
        figures=figures,
        robustness=robustness
    )

if __name__=='__main__':
    load_model()
    print('BERT, linguistic and decision fusion models loaded. No training required.')
    from waitress import serve
    print("TruthGuard AI server running at http://127.0.0.1:5000")
    serve(app, host="127.0.0.1", port=5000, threads=4)
