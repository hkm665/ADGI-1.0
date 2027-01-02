"""ADGI tied factorized input/output prototype.

Expression IDs are native ADGI symbols; this module does not tokenize text.
For expression s in group g:
    embedding[s] = P[g] @ z[s]
The exact tied output logit is h @ embedding[s].
"""
from __future__ import annotations
import torch
from torch import nn


class TiedFactorizedADGI(nn.Module):
    def __init__(self, vocab_size, d_model, rank, n_groups, group_ids):
        super().__init__()
        if group_ids.shape != (vocab_size,):
            raise ValueError("group_ids must have shape [vocab_size]")
        if int(group_ids.min()) < 0 or int(group_ids.max()) >= n_groups:
            raise ValueError("group id out of range")
        self.vocab_size, self.d_model, self.rank = vocab_size, d_model, rank
        self.n_groups = n_groups
        self.register_buffer("group_ids", group_ids.long())
        self.z = nn.Parameter(torch.empty(vocab_size, rank))
        self.proj = nn.Parameter(torch.empty(n_groups, d_model, rank))
        nn.init.normal_(self.z, std=rank ** -0.5)
        nn.init.normal_(self.proj, std=d_model ** -0.5)

    def all_embeddings(self):
        return torch.einsum("vdr,vr->vd", self.proj[self.group_ids], self.z)

    def embed(self, ids):
        g = self.group_ids[ids]
        p = self.proj[g]
        z = self.z[ids]
        return torch.matmul(p, z.unsqueeze(-1)).squeeze(-1)

    def forward(self, hidden):
        flat = hidden.reshape(-1, self.d_model)
        out = flat.new_empty((flat.shape[0], self.vocab_size))
        for g in range(self.n_groups):
            idx = torch.nonzero(self.group_ids == g, as_tuple=False).flatten()
            if idx.numel() == 0:
                continue
            projected = flat @ self.proj[g]
            out[:, idx] = projected @ self.z[idx].T
        return out.reshape(*hidden.shape[:-1], self.vocab_size)


class FullTiedReference(nn.Module):
    def __init__(self, factorized):
        super().__init__()
        self.factorized = factorized

    def forward(self, hidden):
        return hidden @ self.factorized.all_embeddings().T
