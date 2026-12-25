"""ADGI hierarchical output prototype.

Consumes native ADGI symbol IDs. A fixed symbol-to-group map partitions
expressions. Training computes all group logits but only the target expression's
within-group logits. The target probability is exact for the hierarchical model.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def cluster_expression_vectors(vectors, n_groups, iterations=30):
    """Offline k-means grouping; group IDs are not POS/syntax labels."""
    if vectors.ndim != 2 or not (1 <= n_groups <= vectors.shape[0]):
        raise ValueError("vectors must be [vocab, dim] and groups in [1, vocab]")
    x = F.normalize(vectors.detach().float(), dim=-1)
    centers = [x[0]]
    nearest = 1 - x @ centers[0]
    for _ in range(1, n_groups):
        idx = int(torch.argmax(nearest))
        centers.append(x[idx])
        nearest = torch.minimum(nearest, 1 - x @ centers[-1])
    c = torch.stack(centers)
    for _ in range(iterations):
        labels = torch.cdist(x, c).argmin(dim=1)
        new_centers = []
        for g in range(n_groups):
            members = x[labels == g]
            if members.numel() == 0:
                distances = torch.cdist(x, c).min(dim=1).values
                new_centers.append(x[int(torch.argmax(distances))])
            else:
                new_centers.append(F.normalize(members.mean(dim=0), dim=0))
        new_c = torch.stack(new_centers)
        if torch.allclose(new_c, c, atol=1e-5, rtol=1e-5):
            c = new_c
            break
        c = new_c
    labels = torch.cdist(x, c).argmin(dim=1)
    _, labels = torch.unique(labels, sorted=True, return_inverse=True)
    return labels.long()


class ADGIHierarchicalHead(nn.Module):
    def __init__(self, vocab_size, d_model, n_groups, group_ids):
        super().__init__()
        if group_ids.shape != (vocab_size,):
            raise ValueError("group_ids must have shape [vocab_size]")
        if int(group_ids.min()) < 0 or int(group_ids.max()) >= n_groups:
            raise ValueError("group id out of range")
        counts = torch.bincount(group_ids.long(), minlength=n_groups)
        if bool((counts == 0).any()):
            raise ValueError("every group must contain at least one symbol")
        self.vocab_size, self.d_model, self.n_groups = vocab_size, d_model, n_groups
        self.register_buffer("group_ids", group_ids.long())
        self.register_buffer("group_counts", counts)
        self.group_weight = nn.Parameter(torch.empty(n_groups, d_model))
        self.group_bias = nn.Parameter(torch.zeros(n_groups))
        self.local_weight = nn.Parameter(torch.empty(vocab_size, d_model))
        self.local_bias = nn.Parameter(torch.zeros(vocab_size))
        nn.init.normal_(self.group_weight, std=d_model ** -0.5)
        nn.init.normal_(self.local_weight, std=d_model ** -0.5)
        self._members = [
            torch.nonzero(self.group_ids == g, as_tuple=False).flatten()
            for g in range(n_groups)
        ]

    def target_log_prob(self, hidden, targets):
        h = hidden.reshape(-1, self.d_model)
        t = targets.reshape(-1).long()
        if h.shape[0] != t.numel():
            raise ValueError("hidden and target batch dimensions differ")
        if bool(((t < 0) | (t >= self.vocab_size)).any()):
            raise ValueError("target index out of range")
        log_pg = F.log_softmax(h @ self.group_weight.T + self.group_bias, dim=-1)
        target_groups = self.group_ids[t]
        log_local = h.new_empty(t.shape)
        for g, members in enumerate(self._members):
            rows = torch.nonzero(target_groups == g, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            logits = h[rows] @ self.local_weight[members].T + self.local_bias[members]
            local_logp = F.log_softmax(logits, dim=-1)
            target_pos = torch.searchsorted(members, t[rows])
            log_local[rows] = local_logp.gather(1, target_pos[:, None]).squeeze(1)
        return (log_pg.gather(1, target_groups[:, None]).squeeze(1) + log_local).reshape(targets.shape)

    def full_log_probs(self, hidden):
        h = hidden.reshape(-1, self.d_model)
        log_pg = F.log_softmax(h @ self.group_weight.T + self.group_bias, dim=-1)
        out = h.new_empty((h.shape[0], self.vocab_size))
        for g, members in enumerate(self._members):
            logits = h @ self.local_weight[members].T + self.local_bias[members]
            out[:, members] = log_pg[:, g:g + 1] + F.log_softmax(logits, dim=-1)
        return out.reshape(*hidden.shape[:-1], self.vocab_size)

    def sample(self, hidden, generator=None):
        h = hidden.reshape(-1, self.d_model)
        gp = torch.softmax(h @ self.group_weight.T + self.group_bias, dim=-1)
        gs = torch.multinomial(gp, 1, generator=generator).squeeze(1)
        out = torch.empty_like(gs)
        for g, members in enumerate(self._members):
            rows = torch.nonzero(gs == g, as_tuple=False).flatten()
            if rows.numel() == 0:
                continue
            logits = h[rows] @ self.local_weight[members].T + self.local_bias[members]
            choice = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator).squeeze(1)
            out[rows] = members[choice]
        return out.reshape(*hidden.shape[:-1])

    def target_nll(self, hidden, targets):
        return -self.target_log_prob(hidden, targets).mean()
