import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(torch.nn.Module):
    def __init__(self, gamma=2, alpha=None):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, pred, target):
        ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma * ce_loss)

        if self.alpha is not None:
            alpha_weights = self.alpha.unsqueeze(0).expand_as(focal_loss)
            focal_loss = focal_loss * alpha_weights

        return focal_loss.mean()


class AsymmetricLoss(nn.Module):
    def __init__(self, gamma_neg=4, gamma_pos=1, clip=0.05, eps=1e-8, alpha=None):
        super(AsymmetricLoss, self).__init__()
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.alpha = alpha

    def forward(self, pred, target):
        x_sigmoid = torch.sigmoid(pred)
        xs_pos = x_sigmoid
        xs_neg = 1 - x_sigmoid

        if self.clip is not None and self.clip > 0:
            xs_neg = (xs_neg + self.clip).clamp(max=1)

        los_pos = target * torch.log(xs_pos.clamp(min=self.eps))
        los_neg = (1 - target) * torch.log(xs_neg.clamp(min=self.eps))
        loss = los_pos + los_neg

        if self.gamma_neg > 0 or self.gamma_pos > 0:
            pt0 = xs_pos * target
            pt1 = xs_neg * (1 - target)
            pt = pt0 + pt1
            one_sided_gamma = self.gamma_pos * target + self.gamma_neg * (1 - target)
            one_sided_w = torch.pow(1 - pt, one_sided_gamma)
            loss *= one_sided_w

        if self.alpha is not None:
            if isinstance(self.alpha, (list, tuple)):
                self.alpha = torch.tensor(self.alpha, device=pred.device, dtype=pred.dtype)
            alpha_weights = self.alpha.unsqueeze(0).expand_as(loss)
            loss = loss * alpha_weights

        return -loss.mean()


class MulSupConLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super(MulSupConLoss, self).__init__()
        self.temperature = temperature

    def forward(self, embeddings, labels):
        B = len(labels)
        indices = torch.where(labels == 1)

        if len(indices[0]) == 0:
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        scores = torch.matmul(embeddings, embeddings.T)

        scores = scores[indices[0]]

        expanded_labels = torch.zeros(len(scores), labels.shape[1], device=embeddings.device)
        expanded_labels[range(len(expanded_labels)), indices[1]] = 1

        masks = (expanded_labels @ labels.T).to(torch.bool)

        num_pos = masks.sum(1)
        valid_mask = num_pos > 0

        if not valid_mask.any():
            return torch.tensor(0.0, device=embeddings.device, requires_grad=True)

        scores = scores[valid_mask]
        masks = masks[valid_mask]
        num_pos = num_pos[valid_mask]

        loss = -(torch.log(F.softmax(scores / self.temperature, dim=1)) * masks).sum(1) / num_pos

        return loss.mean()


class ContrastiveLoss(nn.Module):
    def __init__(self, temperature=50, num_negatives=0):
        super(ContrastiveLoss, self).__init__()
        self.log_temperature = nn.Parameter(torch.tensor(np.log(temperature), dtype=torch.float32))
        self.num_negatives = int(num_negatives) if num_negatives is not None else 0

    def _compute_contrastive_loss(self, sim_matrix, target_matrix, dim):
        pos_mask = (target_matrix > 0).to(sim_matrix.dtype)
        num_positives = pos_mask.sum()
        if num_positives.item() == 0:
            return torch.tensor(0.0, device=sim_matrix.device, dtype=sim_matrix.dtype)

        if self.num_negatives <= 0:
            log_denom = torch.logsumexp(sim_matrix, dim=dim, keepdim=True)
            pos_sum = (sim_matrix * pos_mask).sum(dim=dim, keepdim=True)
            pos_cnt = pos_mask.sum(dim=dim, keepdim=True)
            per_row = (log_denom * pos_cnt) - pos_sum
            loss = per_row.sum() / num_positives
            return loss

        B, L = pos_mask.shape
        sample_mask = pos_mask.bool().clone()
        neg_mask = ~sample_mask

        k = min(self.num_negatives, L)
        if k > 0:
            neg_scores = sim_matrix.masked_fill(~neg_mask, float('-inf'))
            topk_idx = torch.topk(neg_scores, k=k, dim=dim, largest=True, sorted=False).indices
            valid = neg_mask.gather(dim, topk_idx)
            sample_mask.scatter_(dim, topk_idx, valid)

        very_small = -1e9
        masked_logits = sim_matrix.masked_fill(~sample_mask.bool(), very_small)
        log_denom = torch.logsumexp(masked_logits, dim=dim, keepdim=True)

        pos_sum = (sim_matrix * pos_mask).sum(dim=dim, keepdim=True)
        pos_cnt = pos_mask.sum(dim=dim, keepdim=True)
        per_row = (log_denom * pos_cnt) - pos_sum
        loss = per_row.sum() / num_positives
        return loss

    def forward(self, protein_norm, text_norm, target_matrix):
        sim_matrix = torch.matmul(protein_norm, text_norm.t()) * self.log_temperature.exp()

        p2t_loss = self._compute_contrastive_loss(sim_matrix, target_matrix, dim=1)

        t2p_loss = self._compute_contrastive_loss(sim_matrix.t(), target_matrix.t(), dim=1)

        return p2t_loss + t2p_loss


class DescriptionStructureContrastiveLoss(nn.Module):
    def __init__(self, temperature=0.1):
        super(DescriptionStructureContrastiveLoss, self).__init__()
        self.temperature = temperature

    def forward(self, description_norm, structure_norm, target_matrix):
        sim_matrix = torch.matmul(description_norm, structure_norm.t()) / self.temperature

        B = description_norm.shape[0]
        pos_mask = torch.eye(B, device=description_norm.device, dtype=torch.float32)

        exp_sim = torch.exp(sim_matrix)
        log_prob = sim_matrix - torch.log(exp_sim.sum(dim=1, keepdim=True))

        pos_loss = -(log_prob * pos_mask).sum() / B

        return pos_loss


class GraphDistillationLoss(nn.Module):
    def __init__(self, alpha=0.2, rw_alpha=0.2, T=5, gamma=1):
        super(GraphDistillationLoss, self).__init__()
        self.alpha = alpha
        self.rw_alpha = rw_alpha
        self.T = T
        self.gamma = gamma
        self.softmax = nn.Softmax(dim=0)

    def _matchingmatrix(self, P, alpha, t=2):
        matrix = ((1 - alpha) ** t) * torch.matrix_power(P, t)
        return matrix

    def forward(self, logits_old, logits):
        softmax = nn.Softmax(dim=0)
        P = softmax(F.cosine_similarity(logits.unsqueeze(1), logits, dim=-1) * self.gamma)
        P_old = softmax(F.cosine_similarity(logits_old.unsqueeze(1), logits_old, dim=-1) * self.gamma)

        pi, pi_old = torch.zeros_like(P), torch.zeros_like(P)

        for i in range(self.T):
            pi += self._matchingmatrix(P, self.rw_alpha, t=(i + 1))
            pi_old += self._matchingmatrix(P_old, self.rw_alpha, t=(i + 1))

        matching_matrix = pi
        matching_matrix_old = pi_old

        matching_loss_seed = ((matching_matrix - matching_matrix_old) ** 2).sum()

        return matching_loss_seed
