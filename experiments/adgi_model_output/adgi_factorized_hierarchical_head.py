"""ADGI factorized hierarchical output head with tied expression identities.

Input and output share the same per-expression low-rank identity vectors z[s]
and group-specific projection P[g]. For expression s in group g:

    embedding(s) = P[g] @ z[s]
    local_logit(s | g, h) = (h @ P[g]) @ z[s] + local_bias[s]

The exact next-code probability is P(g|h) * P(s|g,h). Training computes
all group logits and only the local logits for groups represented by targets.
No conventional tokenizer IDs are accepted or produced by this module; IDs
are indices in the caller's versioned ADGI codebook.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ADGIFactorizedHierarchicalHead(nn.Module):
    """Tied low-rank ADGI embeddings and exact hierarchical output distribution."""

    def __init__(self, vocab_size, d_model, rank, n_groups, group_ids):
        super().__init__()
        if vocab_size <= 0 or d_model <= 0 or rank <= 0 or n_groups <= 0:
            raise ValueError("vocab_size, d_model, rank and n_groups must be positive")
        if group_ids.shape != (vocab_size,):
            raise ValueError("group_ids must have shape [vocab_size]")
        groups = group_ids.detach().to(dtype=torch.long)
        if int(groups.min()) < 0 or int(groups.max()) >= n_groups:
            raise ValueError("group id out of range")
        counts = torch.bincount(groups, minlength=n_groups)
        if bool((counts == 0).any()):
            raise ValueError("every group must contain at least one expression")

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.rank = rank
        self.n_groups = n_groups
        self.register_buffer("group_ids", groups)
        self.register_buffer("group_counts", counts)
        self.identity = nn.Parameter(torch.empty(vocab_size, rank))
        self.projection = nn.Parameter(torch.empty(n_groups, d_model, rank))
        self.group_weight = nn.Parameter(torch.empty(n_groups, d_model))
        self.group_bias = nn.Parameter(torch.zeros(n_groups))
        self.local_bias = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.identity, std=rank ** -0.5)
        nn.init.normal_(self.projection, std=d_model ** -0.5)
        nn.init.normal_(self.group_weight, std=d_model ** -0.5)
        self._members = [
            torch.nonzero(groups == g, as_tuple=False).flatten()
            for g in range(n_groups)
        ]

    def embed(self, code_indices):
        """Map native ADGI codebook indices to Transformer-width vectors."""
        g = self.group_ids[code_indices]
        p = self.projection[g]
        z = self.identity[code_indices]
        return torch.matmul(p, z.unsqueeze(-1)).squeeze(-1)

    def all_embeddings(self):
        """Materialize tied embeddings; intended for validation/reference use."""
        return torch.einsum("vdr,vr->vd", self.projection[self.group_ids], self.identity)

    def _group_log_probs(self, hidden):
        return F.log_softmax(hidden @ self.group_weight.T + self.group_bias, dim=-1)

    def target_log_prob(self, hidden, targets):
        """Exact log P(target|hidden), without materializing all vocabulary logits."""
        if hidden.shape[-1] != self.d_model:
            raise ValueError("hidden-state width does not match d_model")
        h = hidden.reshape(-1, self.d_model)
        t = targets.reshape(-1).long()
        if h.shape[0] != t.numel():
            raise ValueError("hidden and target batch dimensions differ")
        if bool(((t < 0) | (t >= self.vocab_size)).any()):
            raise ValueError("target index out of range")

        log_pg = self._group_log_probs(h)
        target_groups = self.group_ids[t]
        log_local = h.new_empty(t.shape)
        for g, members in enumerate(self._members):
            rows = torch.nonzero(target_groups == g, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            projected_h = h[rows] @ self.projection[g]
            local_logits = projected_h @ self.identity[members].T + self.local_bias[members]
            local_logp = F.log_softmax(local_logits, dim=-1)
            target_pos = torch.searchsorted(members, t[rows])
            log_local[rows] = local_logp.gather(1, target_pos[:, None]).squeeze(1)
        result = log_pg.gather(1, target_groups[:, None]).squeeze(1) + log_local
        return result.reshape(targets.shape)

    def full_log_probs(self, hidden):
        """Materialize the complete normalized distribution for tests/evaluation."""
        if hidden.shape[-1] != self.d_model:
            raise ValueError("hidden-state width does not match d_model")
        h = hidden.reshape(-1, self.d_model)
        log_pg = self._group_log_probs(h)
        out = h.new_empty((h.shape[0], self.vocab_size))
        for g, members in enumerate(self._members):
            projected_h = h @ self.projection[g]
            local_logits = projected_h @ self.identity[members].T + self.local_bias[members]
            out[:, members] = log_pg[:, g:g + 1] + F.log_softmax(local_logits, dim=-1)
        return out.reshape(*hidden.shape[:-1], self.vocab_size)

    def sample(self, hidden, generator=None):
        """Exact ancestral sampling from the hierarchical distribution."""
        h = hidden.reshape(-1, self.d_model)
        group_p = torch.softmax(h @ self.group_weight.T + self.group_bias, dim=-1)
        chosen_groups = torch.multinomial(group_p, 1, generator=generator).squeeze(1)
        out = torch.empty_like(chosen_groups)
        for g, members in enumerate(self._members):
            rows = torch.nonzero(chosen_groups == g, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            projected_h = h[rows] @ self.projection[g]
            logits = projected_h @ self.identity[members].T + self.local_bias[members]
            local_choice = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator).squeeze(1)
            out[rows] = members[local_choice]
        return out.reshape(*hidden.shape[:-1])

    def parameter_count(self):
        return sum(p.numel() for p in self.parameters())
