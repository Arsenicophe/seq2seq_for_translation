"""
Beam Search — version batché (beam_size beams traités en un seul forward pass).

Algorithme :
    1. Encoder la source une seule fois → enc_outputs répliqués pour tous les beams
    2. À chaque step, un seul appel decoder avec batch=beam_size
    3. torch.topk remplace la boucle Python sur le vocab
    4. Length normalization : score / len^alpha  (alpha ∈ [0.6, 1.0])

Gain vs version naïve :
    - beam_size × moins d'appels au décodeur
    - torch.topk sur GPU au lieu d'une boucle Python sur vocab (~25k iters)
    - Typiquement 10-30× plus rapide sur GPU
"""

from dataclasses import dataclass
from typing import List

import torch
import torch.nn.functional as F

from seq2seq import Seq2Seq

PAD_IDX, SOS_IDX, EOS_IDX = 0, 1, 2


@dataclass
class BeamState:
    tokens   : torch.Tensor   # (beam, cur_len)
    scores   : torch.Tensor   # (beam,)
    h1       : torch.Tensor   # (n_layers, beam, hidden) — état LSTM 1
    c1       : torch.Tensor
    finished : torch.Tensor   # (beam,) bool


@torch.no_grad()
def beam_search_decode(
    model      : Seq2Seq,
    src        : torch.Tensor,        # (src_len, 1)      
    beam_size  : int   = 5,
    max_len    : int   = 50,
    alpha      : float = 0.7,
    device     : torch.device = torch.device("cpu"),
) -> List[int]:
    """
    Décodage beam search batché pour UNE phrase source.

    Returns:
        Liste d'indices de tokens (sans SOS, avec EOS si présent).
    """
    model.eval()
    model.decoder.return_state = True

    # 1. Encoder — une seule fois
    enc_outputs = model.encoder(src)   # (src_len, 1, H)
    src_key_padding_mask = (src == PAD_IDX).T.to(device)   # (1, src_len)

    # Répliquer pour traiter tous les beams en un seul forward pass
    enc_outputs          = enc_outputs.repeat(1, beam_size, 1)        # (src_len, beam, H)
    src_key_padding_mask = src_key_padding_mask.repeat(beam_size, 1)  # (beam, src_len)


    # 2. Init beam — seul le premier a un score non-nul pour éviter les doublons
    state = BeamState(
        tokens   = torch.full((beam_size, 1), SOS_IDX, dtype=torch.long, device=device),
        scores   = torch.tensor([0.0] + [-1e9] * (beam_size - 1), device=device),
        h1       = None,
        c1       = None,
        finished = torch.zeros(beam_size, dtype=torch.bool, device=device),
    )

    # 3. Boucle de décodage
    for _ in range(max_len):
        last_tokens = state.tokens[:, -1].unsqueeze(0)             # (1, beam)
         

        logits, _, (h1_new, c1_new) = model.decoder(
            last_tokens, enc_outputs,
            state.h1, state.c1,
            src_key_padding_mask=src_key_padding_mask,
        )   # logits : (1, beam, vocab)

        log_probs = F.log_softmax(logits[0], dim=-1)   # (beam, vocab)

        # Les beams terminés ne peuvent émettre que EOS
        log_probs[state.finished]          = -1e9
        log_probs[state.finished, EOS_IDX] =  0.0

        # Top beam_size tokens par beam → beam² candidats → garder les beam_size meilleurs
        topk_lp, topk_ids  = torch.topk(log_probs, beam_size, dim=-1)   # (beam, beam)
        candidate_scores   = state.scores.unsqueeze(1) + topk_lp        # (beam, beam)

        flat_scores, global_idx = torch.topk(candidate_scores.view(-1), beam_size)
        beam_indices  = global_idx // beam_size
        token_indices = global_idx  % beam_size
        next_tokens   = topk_ids[beam_indices, token_indices]           # (beam,)

        # Mise à jour de l'état
        state.tokens   = torch.cat([state.tokens[beam_indices], next_tokens.unsqueeze(1)], dim=1)
        state.scores   = flat_scores
        state.h1       = h1_new[:, beam_indices, :]
        state.c1       = c1_new[:, beam_indices, :]
        state.finished = state.finished[beam_indices] | (next_tokens == EOS_IDX)

        if state.finished.all():
            break

    # 4. Length normalization → choisir le meilleur beam
    lengths     = state.tokens.size(1)
    norm_scores = state.scores / (lengths ** alpha)
    best_idx    = norm_scores.argmax().item()

    return state.tokens[best_idx, 1:].tolist()   # retirer SOS
