import os, re
import numpy as np
import torch
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer
from model import BertLinguisticClassifier
from features import feature_vector, FEATURE_NAMES

app=Flask(__name__)
DEVICE=torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL=None; TOKENIZER=None; MAX_LENGTH=256

def load_model():
    global MODEL,TOKENIZER,MAX_LENGTH
    path="models/fusion_model.pt"
    if not os.path.exists(path): return False
    ckpt=torch.load(path,map_location=DEVICE,weights_only=False)
    MODEL=BertLinguisticClassifier(ckpt["model_name"],ckpt["n_features"]).to(DEVICE)
    MODEL.load_state_dict(ckpt["state_dict"]); MODEL.eval()
    TOKENIZER=AutoTokenizer.from_pretrained("models/tokenizer")
    MAX_LENGTH=ckpt.get("max_length",256)
    return True

def predict(title,text):
    combined=(title+" "+text).strip()
    enc=TOKENIZER(combined,truncation=True,padding="max_length",max_length=MAX_LENGTH,return_tensors="pt")
    feats=torch.tensor(feature_vector(title,text),dtype=torch.float32).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        logits=MODEL(enc["input_ids"].to(DEVICE),enc["attention_mask"].to(DEVICE),feats)
        probs=torch.softmax(logits,dim=1)[0].cpu().numpy()
    return probs, feats.cpu().numpy()[0]

def explain_tokens(title,text,limit=12):
    # Lightweight occlusion: mask one token at a time and measure change in P(real).
    words=re.findall(r"\S+",(title+" "+text).strip())
    if not words: return []
    base,_=predict(title,text); base_real=float(base[1])
    scores=[]
    for i,w in enumerate(words[:80]):
        altered=words.copy(); altered[i]="[MASK]"
        p,_=predict(title," ".join(altered))
        scores.append({"word":w,"impact":round(base_real-float(p[1]),5)})
    scores.sort(key=lambda x:abs(x["impact"]),reverse=True)
    return scores[:limit]

@app.route("/")
def home():
    ready=MODEL is not None
    return render_template("index.html",ready=ready)

@app.route("/api/analyze",methods=["POST"])
def analyze():
    if MODEL is None: return jsonify({"error":"Trained model not found. Run python train.py first."}),503
    data=request.get_json(silent=True) or {}
    title=str(data.get("title","")).strip()
    text=str(data.get("text","")).strip()
    if len((title+" "+text).strip())<40:
        return jsonify({"error":"Please provide a headline or article containing at least 40 characters."}),400
    probs,feats=predict(title,text)
    label="REAL" if probs[1]>=.5 else "FAKE"
    explanation=explain_tokens(title,text)
    return jsonify({
        "label":label,
        "probability_real":round(float(probs[1])*100,2),
        "probability_fake":round(float(probs[0])*100,2),
        "model_score":round(float(max(probs))*100,2),
        "warning":"This is a dataset-trained text classifier, not independent verification of factual claims.",
        "features":[{"name":n,"value":round(float(v),4)} for n,v in zip(FEATURE_NAMES,feats)],
        "token_impacts":explanation
    })

if __name__=="__main__":
    if load_model(): print("Trained model loaded.")
    else: print("No trained model yet. Train first with: python train.py")
    app.run(host="127.0.0.1",port=5000,debug=False)
