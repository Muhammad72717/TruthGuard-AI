"""Train a frozen fine-tuned BERT + linguistic fusion head on existing splits."""
import argparse, hashlib, json, os, random, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset
from transformers import AutoTokenizer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, classification_report
from model import BertLinguisticClassifier
from features import FEATURE_NAMES, feature_vector

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)

def read_split(name):
    df = pd.read_csv(f'data/splits/{name}.csv', keep_default_na=False)
    if not df.label.isin(['fake', 'real']).all():
        raise ValueError('Unexpected labels')
    return df

def encode(df, model, tokenizer, device, length, batch):
    embeddings = []
    model.bert.eval()
    texts = (df.title.astype(str) + ' ' + df.text.astype(str)).tolist()
    with torch.no_grad():
        for i in range(0, len(texts), batch):
            tokens = tokenizer(texts[i:i+batch], truncation=True, padding='max_length', max_length=length, return_tensors='pt')
            h = model.bert(input_ids=tokens['input_ids'].to(device), attention_mask=tokens['attention_mask'].to(device)).last_hidden_state[:,0,:]
            embeddings.append(h.cpu())
            if i == 0 or (i//batch+1)%100 == 0 or i+batch >= len(texts):
                print(f'Encoded {min(i+batch,len(texts))}/{len(texts)}', flush=True)
    return torch.cat(embeddings)

def metrics(y, p):
    pred = p.argmax(axis=1)
    return dict(accuracy=float(accuracy_score(y,pred)), precision_fake=float(precision_score(y,pred,pos_label=0,zero_division=0)), recall_fake=float(recall_score(y,pred,pos_label=0,zero_division=0)), f1_fake=float(f1_score(y,pred,pos_label=0,zero_division=0)), macro_f1=float(f1_score(y,pred,average='macro')), roc_auc_fake=float(roc_auc_score(y==0,p[:,0])), confusion_matrix=confusion_matrix(y,pred,labels=[0,1]).tolist(), classification_report=classification_report(y,pred,labels=[0,1],target_names=['fake','real'],output_dict=True,zero_division=0))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--epochs', type=int, default=5)
    ap.add_argument('--encode-batch-size', type=int, default=8)
    ap.add_argument('--batch-size', type=int, default=128)
    args = ap.parse_args()
    if min(args.epochs,args.encode_batch_size,args.batch_size)<1: ap.error('Positive arguments required')
    random.seed(42); np.random.seed(42); torch.manual_seed(42)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(42)
    torch.set_num_threads(min(4,os.cpu_count() or 1))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device, flush=True)
    audit = json.loads(Path('reports/split_integrity_audit.json').read_text(encoding='utf-8-sig'))
    for name, info in audit['splits'].items():
        if hashlib.sha256(Path(f'data/splits/{name}.csv').read_bytes()).hexdigest()!=info['file_sha256']:
            raise RuntimeError('Dataset changed since audit; rerun audit.')
    out = Path('models/fusion_model.pt')
    if out.exists(): raise FileExistsError('fusion_model.pt already exists; preserve it before rerunning.')
    train, val, test = (read_split(n) for n in ('train','validation','test'))
    # Preserve original training membership: the saved BERT has seen it.
    def keys(df):
        return df.text.map(lambda x: re.sub(r'\s+', ' ', str(x).lower()).strip())
    train_keys = set(keys(train))
    val_clean = val.loc[~keys(val).isin(train_keys)].copy()
    test_clean = test.loc[~keys(test).isin(train_keys | set(keys(val)))].copy()
    assert not (train_keys & set(keys(val_clean)))
    assert not (train_keys & set(keys(test_clean)))
    assert not (set(keys(val_clean)) & set(keys(test_clean)))
    target = Path('data/splits_overlap_filtered'); target.mkdir(parents=True, exist_ok=True)
    for name, frame in [('train',train),('validation',val_clean),('test',test_clean)]:
        frame.to_csv(target / (name+'.csv'), index=False)
    filtering = {'training_records':len(train),'validation_original':len(val),'validation_retained':len(val_clean),'test_original':len(test),'test_retained':len(test_clean),'policy':'Preserve training; exclude evaluation bodies seen in earlier splits. Test excludes bodies in original validation as well.'}
    Path('reports/fusion_overlap_filter.json').write_text(json.dumps(filtering,indent=2),encoding='utf-8')
    print(json.dumps(filtering,indent=2),flush=True)
    val = val_clean.reset_index(drop=True)
    checkpoint = torch.load('models/bert_only_model.pt',map_location='cpu',weights_only=True)
    if checkpoint['label_map'] != {'fake':0,'real':1}: raise ValueError('Unexpected checkpoint label mapping')
    length = checkpoint['max_length']
    tokenizer = AutoTokenizer.from_pretrained('models/bert_tokenizer',local_files_only=True)
    model = BertLinguisticClassifier(checkpoint['model_name'],len(FEATURE_NAMES))
    model.bert.load_state_dict({k[5:]:v for k,v in checkpoint['state_dict'].items() if k.startswith('bert.')},strict=True)
    del checkpoint
    model.bert.requires_grad_(False)
    model.to(device)
    raw = [np.vstack([feature_vector(r.title,r.text) for r in d.itertuples()]) for d in (train,val)]
    scaler = StandardScaler().fit(raw[0])
    features = [torch.from_numpy(scaler.transform(x).astype(np.float32)) for x in raw]
    labels = [torch.tensor(d.label.map({'fake':0,'real':1}).to_numpy(),dtype=torch.long) for d in (train,val)]
    embeddings = []
    for name, df in [('train',train),('validation',val)]:
        print('Extracting frozen BERT embeddings:',name,flush=True)
        embeddings.append(encode(df,model,tokenizer,device,length,args.encode_batch_size))
    loaders = [DataLoader(TensorDataset(h,x,y),batch_size=args.batch_size,shuffle=(i==0)) for i,(h,x,y) in enumerate(zip(embeddings,features,labels))]
    optimizer = torch.optim.AdamW(list(model.feature_net.parameters())+list(model.classifier.parameters()),lr=1e-3)
    criterion = torch.nn.CrossEntropyLoss()
    best = -1.; history=[]
    def forward(h,x): return model.classifier(torch.cat([h,model.feature_net(x)],dim=1))
    for epoch in range(args.epochs):
        model.train(); model.bert.eval(); total=0.
        for h,x,y in loaders[0]:
            optimizer.zero_grad(); loss=criterion(forward(h.to(device),x.to(device)),y.to(device)); loss.backward(); optimizer.step(); total+=loss.item()*len(y)
        model.eval(); probs=[]
        with torch.no_grad():
            for h,x,y in loaders[1]: probs.append(forward(h.to(device),x.to(device)).softmax(dim=1).cpu().numpy())
        p=np.concatenate(probs); m=metrics(labels[1].numpy(),p); history.append({'epoch':epoch+1,'training_loss':total/len(train),**m})
        print(f"Epoch {epoch+1}/{args.epochs} | Loss {total/len(train):.6f} | Validation macro F1 {m['macro_f1']:.6f}",flush=True)
        if m['macro_f1']>best:
            best=m['macro_f1']; best_metrics=m; best_epoch=epoch+1
            torch.save({'state_dict':model.state_dict(),'model_name':'bert-base-uncased','n_features':len(FEATURE_NAMES),'feature_names':list(FEATURE_NAMES),'max_length':length,'label_map':{'fake':0,'real':1},'scaler_mean':scaler.mean_.tolist(),'scaler_scale':scaler.scale_.tolist(),'encoder_frozen':True,'evaluation_split_dir':'data/splits_overlap_filtered'},out)
            pd.DataFrame({'actual_label':val.label,'predicted_label':np.where(p.argmax(axis=1)==0,'fake','real'),'probability_fake':p[:,0],'probability_real':p[:,1]}).to_csv('reports/fusion_validation_predictions.csv',index=False)
    tokenizer.save_pretrained('models/tokenizer')
    report={'model':'Frozen fine-tuned BERT + linguistic fusion','dataset':'Overlap-filtered validation','overlap_filter':filtering,'training_records':len(train),'validation_records':len(val),'best_epoch':best_epoch,'max_length':length,'seed':42,**best_metrics,'history':history}
    Path('reports/fusion_validation_metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(best_metrics,indent=2)); print('Saved:',out)

if __name__=='__main__': main()
