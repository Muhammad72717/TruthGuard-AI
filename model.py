import torch
from torch import nn
from transformers import AutoModel

class BertLinguisticClassifier(nn.Module):
    def __init__(self, model_name: str, n_features: int, dropout: float = 0.25):
        super().__init__()
        self.bert = AutoModel.from_pretrained(model_name)
        hidden = self.bert.config.hidden_size
        self.feature_net = nn.Sequential(
            nn.Linear(n_features, 64),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.classifier = nn.Sequential(
            nn.Linear(hidden + 64, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 2)
        )

    def forward(self, input_ids, attention_mask, linguistic):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls = outputs.last_hidden_state[:, 0, :]
        engineered = self.feature_net(linguistic)
        fused = torch.cat([cls, engineered], dim=1)
        return self.classifier(fused)
