"""
Encodeur BiLSTM.
Lit la séquence source et produit enc_outputs (K, V pour la cross-attention du décodeur).
Le BiLSTM lit la séquence dans les deux sens — chaque position encode son contexte gauche ET droit.
La projection ramène hidden*2 → hidden pour être compatible avec le décodeur.
"""

import torch
import torch.nn as nn


class Encoder(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, hidden_dim: int,
                 n_layers: int, dropout: float):
        super().__init__()
        self.embedding  = nn.Embedding(vocab_size, embedding_dim=embed_dim)
        self.rnn        = nn.LSTM(input_size=embed_dim, hidden_size=hidden_dim,
                                  num_layers=n_layers, bidirectional=True)
        self.projection = nn.Linear(hidden_dim * 2, hidden_dim)
        self.dropout    = nn.Dropout(dropout)

    def forward(self, src: torch.Tensor) -> torch.Tensor:
        """
        Args:
            src        : (src_len, batch)
            src_lengths: (batch,)  longueurs réelles — les PAD sont ignorés par le LSTM

        Returns:
            enc_outputs : (src_len, batch, hidden_dim)
        """
        x = self.dropout(self.embedding(src))
       
        out, _ = self.rnn(x)

        return self.projection(out)
