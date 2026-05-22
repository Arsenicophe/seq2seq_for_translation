"""
Assemblage Encoder + Decoder.
Le lien entre les deux passe uniquement par enc_outputs (cross-attention).
"""

import torch
import torch.nn as nn
from encoder import Encoder
from decoder import Decoder

PAD_IDX = 0


class Seq2Seq(nn.Module):
    def __init__(self, encoder: Encoder, decoder: Decoder, device: torch.device):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.device  = device

    def forward(
        self,
        src         : torch.Tensor,   # (src_len, batch)
        trg         : torch.Tensor,   # (trg_len, batch)  — trg[:-1] à l'entraînement
        h_n = None, c_n =  None ,
    ) -> torch.Tensor:
        """
        Returns:
            logits : (trg_len, batch, vocab_size)
        """
        enc_outputs = self.encoder(src)

        # Masque (batch, src_len) — True aux positions PAD, ignorées par le MHA
        src_key_padding_mask = (src == PAD_IDX).T.to(self.device)
        # h_n, c_n initialisent LSTM 1 du décodeur (transfert encodeur → décodeur)
        return self.decoder(trg, enc_outputs, h_n, c_n,
                            src_key_padding_mask=src_key_padding_mask)
