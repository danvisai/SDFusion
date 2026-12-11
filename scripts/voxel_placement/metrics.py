"""Pre-registered pilot metrics (docs/wayfinding/voxel-placement/validator-pilot-preregistration.md).

M1 pooled ROC-AUC of the real next piece vs the first swap per prefix; M2 paired accuracy on the same pairs;
M3 top-1 of the real piece among itself plus 7 legal swaps (prefixes that found all 7). Ties count against
the model in M3 and as half in M2.
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

N_SWAPS_FOR_M3 = 7


def _by_prefix(pid, label, score):
    order = np.argsort(pid, kind="stable")
    pid, label, score = pid[order], label[order], score[order]
    cuts = np.nonzero(np.diff(pid))[0] + 1
    for p, l, s in zip(np.split(pid, cuts), np.split(label, cuts), np.split(score, cuts)):
        pos = s[l == 1]
        neg = s[l == 0]
        if len(pos) == 1 and len(neg) >= 1:
            yield int(p[0]), float(pos[0]), neg


def pilot_metrics(pid, label, score, group_of_pid=None) -> dict:
    pos, first_neg, top1 = [], [], []
    groups = []
    for p, ps, neg in _by_prefix(np.asarray(pid), np.asarray(label), np.asarray(score)):
        pos.append(ps)
        first_neg.append(neg[0])
        groups.append(-1 if group_of_pid is None else group_of_pid(p))
        if len(neg) >= N_SWAPS_FOR_M3:
            top1.append(float((neg[:N_SWAPS_FOR_M3] < ps).all()))
    pos, first_neg, groups = np.array(pos), np.array(first_neg), np.array(groups)
    y = np.r_[np.ones(len(pos)), np.zeros(len(pos))]
    out = dict(
        n_prefixes=len(pos),
        M1_auc=float(roc_auc_score(y, np.r_[pos, first_neg])),
        M2_paired_acc=float(((pos > first_neg) + 0.5 * (pos == first_neg)).mean()),
        M3_top1_of_8=float(np.mean(top1)) if top1 else None, M3_prefixes=len(top1))
    if group_of_pid is not None:
        out["M1_auc_by_group"] = {
            int(g): float(roc_auc_score(np.r_[np.ones((groups == g).sum()), np.zeros((groups == g).sum())],
                                         np.r_[pos[groups == g], first_neg[groups == g]]))
            for g in np.unique(groups) if (groups == g).sum() >= 20}
    return out
