import torch
import torch.nn as nn
from torchcrf import CRF

class IntentSlotModel(nn.Module):
    def __init__(self, vocab_size, num_intents, num_tags, embedding_dim=128, hidden_dim=128, num_layers=2, dropout=0.3):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # BiGRU Encoder
        self.gru = nn.GRU(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            bidirectional=True,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0
        )
        self.dropout = nn.Dropout(dropout)
        
        # Intent branch: Projects concatenated forward & backward hidden states
        self.intent_classifier = nn.Linear(2 * hidden_dim, num_intents)
        
        # Slot branch: Projects each BiGRU output to BIO tag emission space
        self.slot_classifier = nn.Linear(2 * hidden_dim, num_tags)
        
        # CRF sequence tagger layer
        self.crf = CRF(num_tags, batch_first=True)

    def forward(self, input_ids, attention_mask):
        # Embed and apply dropout
        # input_ids: [batch_size, seq_len]
        # embedded: [batch_size, seq_len, embedding_dim]
        embedded = self.dropout(self.embedding(input_ids))
        
        # BiGRU encoding
        # gru_out: [batch_size, seq_len, 2 * hidden_dim]
        # h_n: [num_layers * 2, batch_size, hidden_dim]
        gru_out, h_n = self.gru(embedded)
        gru_out = self.dropout(gru_out)
        
        # Extract the final forward and backward states of the final GRU layer
        # h_n has shape [num_layers * 2, batch_size, hidden_dim]
        # For a 2-layer BiGRU:
        # h_n[-2] represents the final layer forward state
        # h_n[-1] represents the final layer backward state
        final_fwd = h_n[-2]
        final_bwd = h_n[-1]
        intent_repr = torch.cat([final_fwd, final_bwd], dim=-1) # [batch_size, 2 * hidden_dim]
        
        intent_logits = self.intent_classifier(intent_repr)
        
        # Project GRU hidden sequence to tag space emissions
        slot_emissions = self.slot_classifier(gru_out)
        
        return intent_logits, slot_emissions

    def loss(self, input_ids, attention_mask, intent_labels, tag_ids, lambda_slot=1.0):
        # Forward pass to get logits and emissions
        intent_logits, slot_emissions = self.forward(input_ids, attention_mask)
        
        # Intent classification loss (Cross Entropy)
        intent_loss_fn = nn.CrossEntropyLoss()
        intent_loss = intent_loss_fn(intent_logits, intent_labels)
        
        # Slot filling loss (CRF Negative Log Likelihood)
        # Note: self.crf returns log-likelihood, which is negative. We negate it to get NLL loss.
        slot_nll = -self.crf(slot_emissions, tag_ids, mask=attention_mask, reduction='mean')
        
        joint_loss = intent_loss + lambda_slot * slot_nll
        return joint_loss, intent_loss, slot_nll

    def decode(self, slot_emissions, attention_mask):
        # Decode the optimal tag sequence using the Viterbi algorithm in the CRF layer
        return self.crf.decode(slot_emissions, mask=attention_mask)
