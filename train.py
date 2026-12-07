import argparse, json, os, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, roc_auc_score, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import make_pipeline
import joblib
from features import feature_vector, FEATURE_NAMES
from model import BertLinguisticClassifier

MODEL_NAME = "bert-base-uncased"
SEED = 42

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def normalize_label(x):
    s = str(x).strip().lower()
    if s in {"fake","false","0","1.0"}: return 0
    if s in {"real","true","1","0.0"}: return 1
    raise ValueError(f"Unsupported label {x!r}; expected fake/real (or 0=fake, 1=real).")

def load_data(path):
    df = pd.read_csv(path)
    required = {"text", "label"}
    if not required.issubset(df.columns):
        raise ValueError("CSV must contain at least 'text' and 'label' columns.")
    if "title" not in df.columns: df["title"] = ""
    df["title"] = df["title"].fillna("").astype(str)
    df["text"] = df["text"].fillna("").astype(str)
    df["label"] = df["label"].apply(normalize_label)
    df["combined"] = (df["title"] + " " + df["text"]).str.strip()
    df = df[df["combined"].str.len() > 30].drop_duplicates("combined").reset_index(drop=True)
    if df["label"].nunique() != 2: raise ValueError("Dataset must contain both fake and real classes.")
    return df

class NewsDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length):
        self.frame = frame.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.max_length = max_length
    def __len__(self): return len(self.frame)
    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        enc = self.tokenizer(row["combined"], truncation=True, padding="max_length",
                             max_length=self.max_length, return_tensors="pt")
        feat = feature_vector(row["title"], row["text"])
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "linguistic": torch.tensor(feat, dtype=torch.float32),
            "labels": torch.tensor(int(row["label"]), dtype=torch.long)
        }

def metrics(y_true, y_pred, probs):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    result = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(p), "recall": float(r), "f1": float(f),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, target_names=["fake","real"], output_dict=True, zero_division=0)
    }
    try: result["roc_auc"] = float(roc_auc_score(y_true, probs))
    except Exception: result["roc_auc"] = None
    return result

def evaluate_torch(model, loader, device):
    model.eval(); ys=[]; preds=[]; probs=[]
    with torch.no_grad():
        for b in loader:
            logits = model(b["input_ids"].to(device), b["attention_mask"].to(device), b["linguistic"].to(device))
            pr = torch.softmax(logits, dim=1)[:,1]
            ys.extend(b["labels"].numpy().tolist())
            probs.extend(pr.cpu().numpy().tolist())
            preds.extend((pr >= 0.5).long().cpu().numpy().tolist())
    return metrics(ys, preds, probs), ys, preds, probs

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--data", default="data/news.csv")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    args=ap.parse_args()
    seed_everything(SEED)
    os.makedirs("models", exist_ok=True); os.makedirs("reports", exist_ok=True)
    df=load_data(args.data)
    train_df, temp_df=train_test_split(df, test_size=0.30, random_state=SEED, stratify=df.label)
    val_df, test_df=train_test_split(temp_df, test_size=0.50, random_state=SEED, stratify=temp_df.label)
    print(f"Records after cleaning: {len(df)} | train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print("Class counts:", df.label.value_counts().to_dict())

    # Classical TF-IDF baseline
    tfidf=Pipeline([("tfidf",TfidfVectorizer(max_features=50000, ngram_range=(1,2), min_df=2, stop_words="english")),
                    ("clf",LogisticRegression(max_iter=1000, class_weight="balanced"))])
    tfidf.fit(train_df.combined, train_df.label)
    tf_probs=tfidf.predict_proba(test_df.combined)[:,1]
    tf_metrics=metrics(test_df.label.tolist(), (tf_probs>=.5).astype(int).tolist(), tf_probs.tolist())
    joblib.dump(tfidf,"models/tfidf_logreg.joblib")

    # Linguistic-only baseline
    X_train=np.vstack([feature_vector(r.title,r.text) for r in train_df.itertuples()])
    X_test=np.vstack([feature_vector(r.title,r.text) for r in test_df.itertuples()])
    ling=make_pipeline(SimpleImputer(),StandardScaler(),LogisticRegression(max_iter=1000,class_weight="balanced"))
    ling.fit(X_train,train_df.label)
    ling_probs=ling.predict_proba(X_test)[:,1]
    ling_metrics=metrics(test_df.label.tolist(),(ling_probs>=.5).astype(int).tolist(),ling_probs.tolist())
    joblib.dump(ling,"models/linguistic_logreg.joblib")

    tokenizer=AutoTokenizer.from_pretrained(MODEL_NAME)
    train_loader=DataLoader(NewsDataset(train_df,tokenizer,args.max_length),batch_size=args.batch_size,shuffle=True)
    val_loader=DataLoader(NewsDataset(val_df,tokenizer,args.max_length),batch_size=args.batch_size)
    test_loader=DataLoader(NewsDataset(test_df,tokenizer,args.max_length),batch_size=args.batch_size)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=BertLinguisticClassifier(MODEL_NAME,len(FEATURE_NAMES)).to(device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=args.lr)
    criterion=torch.nn.CrossEntropyLoss()
    best_f1=-1
    for epoch in range(args.epochs):
        model.train(); running=0
        for b in train_loader:
            optimizer.zero_grad()
            logits=model(b["input_ids"].to(device),b["attention_mask"].to(device),b["linguistic"].to(device))
            loss=criterion(logits,b["labels"].to(device)); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
            optimizer.step(); running += loss.item()
        val_m,_,_,_=evaluate_torch(model,val_loader,device)
        print(f"Epoch {epoch+1}/{args.epochs} loss={running/max(len(train_loader),1):.4f} val_f1={val_m['f1']:.4f}")
        if val_m["f1"] > best_f1:
            best_f1=val_m["f1"]
            torch.save({"state_dict":model.state_dict(),"model_name":MODEL_NAME,
                        "n_features":len(FEATURE_NAMES),"max_length":args.max_length,
                        "feature_names":FEATURE_NAMES}, "models/fusion_model.pt")
            tokenizer.save_pretrained("models/tokenizer")

    # Reload best checkpoint for test evaluation
    ckpt=torch.load("models/fusion_model.pt",map_location=device,weights_only=False)
    model.load_state_dict(ckpt["state_dict"])
    fusion_metrics,ys,preds,probs=evaluate_torch(model,test_loader,device)
    pd.DataFrame({"true_label":ys,"predicted_label":preds,"probability_real":probs}).to_csv("reports/test_predictions.csv",index=False)
    all_metrics={"dataset":{"records":len(df),"train":len(train_df),"validation":len(val_df),"test":len(test_df),
                            "class_counts":df.label.value_counts().to_dict()},
                 "TFIDF_LogisticRegression":tf_metrics,
                 "Linguistic_LogisticRegression":ling_metrics,
                 "BERT_Linguistic_Fusion":fusion_metrics}
    with open("reports/metrics.json","w") as f: json.dump(all_metrics,f,indent=2)
    print(json.dumps({k:v for k,v in all_metrics.items() if k!="dataset"},indent=2))
    print("Training complete. Metrics saved to reports/metrics.json")

if __name__=="__main__": main()
