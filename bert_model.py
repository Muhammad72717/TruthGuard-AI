
import torch
from torch import nn
from transformers import AutoModel


class BertFakeNewsClassifier(nn.Module):

    def __init__(self, model_name="bert-base-uncased",
                 dropout=0.3, num_classes=2):

        super().__init__()

        # Load pretrained BERT encoder
        self.bert = AutoModel.from_pretrained(model_name)

        hidden_size = self.bert.config.hidden_size

        # Classification head
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size, num_classes)

    def forward(self, input_ids, attention_mask):

        outputs = self.bert(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        # Extract [CLS] contextual representation
        cls_output = outputs.last_hidden_state[:, 0, :]

        cls_output = self.dropout(cls_output)

        logits = self.classifier(cls_output)

        return logits
