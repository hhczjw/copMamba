"""MOSI and MOSEI caches contain BERT IDs. Preserve the decode/retokenize step."""

from torch import nn
from transformers import AutoModel, AutoTokenizer, BertTokenizer


class TextPretrainedEncoder(nn.Module):
    def __init__(self, roberta_revision, bert_tokenizer_revision):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained("roberta-large", revision=roberta_revision)
        self.transformer = AutoModel.from_pretrained("roberta-large", revision=roberta_revision)
        self.bert = BertTokenizer.from_pretrained(
            "bert-base-uncased", revision=bert_tokenizer_revision
        )
        self.out_dim = self.transformer.config.hidden_size

    def forward(self, text):
        sentences = self.bert.batch_decode(text[:, 0].long(), skip_special_tokens=True)
        tokens = self.tokenizer(
            sentences,
            padding="max_length",
            truncation=True,
            max_length=text.size(2),
            return_tensors="pt",
        )
        return self.transformer(
            input_ids=tokens["input_ids"].to(text.device),
            attention_mask=tokens["attention_mask"].to(text.device),
        ).last_hidden_state
