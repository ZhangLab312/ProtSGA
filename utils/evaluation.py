import math
import warnings
from collections import Counter, deque

import numpy as np
import scipy.sparse as ssp
from sklearn.metrics import auc as sklearn_auc
from sklearn.metrics import precision_recall_curve, roc_curve

BIOLOGICAL_PROCESS = 'GO:0008150'
MOLECULAR_FUNCTION = 'GO:0003674'
CELLULAR_COMPONENT = 'GO:0005575'
FUNC_DICT = {
    'cc': CELLULAR_COMPONENT,
    'mf': MOLECULAR_FUNCTION,
    'bp': BIOLOGICAL_PROCESS}

NAMESPACES = {
    'cc': 'cellular_component',
    'mf': 'molecular_function',
    'bp': 'biological_process'
}

ROOT_GO_TERMS = {'GO:0003674', 'GO:0008150', 'GO:0005575'}


class Ontology(object):
    def __init__(self, filename=None, with_rels=False):
        if filename is None:
            raise ValueError("GO ontology file path (filename) must be provided")
        self.ont = self.load(filename, with_rels)
        self.ic = None

    def has_term(self, term_id):
        return term_id in self.ont

    def calculate_ic(self, annots):
        cnt = Counter()
        for x in annots:
            cnt.update(x)
        self.ic = {}
        for go_id, n in cnt.items():
            parents = self.get_parents(go_id)
            if len(parents) == 0:
                min_n = n
            else:
                parent_counts = [cnt[x] for x in parents if cnt[x] > 0]
                if len(parent_counts) == 0:
                    min_n = n
                else:
                    min_n = min(parent_counts)

            if min_n < n:
                min_n = n

            self.ic[go_id] = math.log(min_n / n, 2)

    def get_ic(self, go_id):
        if self.ic is None:
            raise Exception('Not yet calculated')
        if go_id not in self.ic:
            return 0.0
        return self.ic[go_id]

    def load(self, filename, with_rels):
        ont = dict()
        obj = None
        with open(filename, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                if line == '[Term]':
                    if obj is not None:
                        ont[obj['id']] = obj
                    obj = dict()
                    obj['is_a'] = list()
                    obj['part_of'] = list()
                    obj['regulates'] = list()
                    obj['alt_ids'] = list()
                    obj['is_obsolete'] = False
                    continue
                elif line == '[Typedef]':
                    obj = None
                else:
                    if obj is None:
                        continue
                    l = line.split(": ")
                    if l[0] == 'id':
                        obj['id'] = l[1]
                    elif l[0] == 'alt_id':
                        obj['alt_ids'].append(l[1])
                    elif l[0] == 'namespace':
                        obj['namespace'] = l[1]
                    elif l[0] == 'is_a':
                        obj['is_a'].append(l[1].split(' ! ')[0])
                    elif with_rels and l[0] == 'relationship':
                        it = l[1].split()
                        if it[0] == 'part_of':
                            obj['is_a'].append(it[1])
                    elif l[0] == 'name':
                        obj['name'] = l[1]
                    elif l[0] == 'is_obsolete' and l[1] == 'true':
                        obj['is_obsolete'] = True
        if obj is not None:
            ont[obj['id']] = obj
        for term_id in list(ont.keys()):
            for t_id in ont[term_id]['alt_ids']:
                ont[t_id] = ont[term_id]
            if ont[term_id]['is_obsolete']:
                del ont[term_id]
        for term_id, val in ont.items():
            if 'children' not in val:
                val['children'] = set()
            for p_id in val['is_a']:
                if p_id in ont:
                    if 'children' not in ont[p_id]:
                        ont[p_id]['children'] = set()
                    ont[p_id]['children'].add(term_id)
        return ont

    def get_anchestors(self, term_id):
        if term_id not in self.ont:
            return set()
        term_set = set()
        q = deque()
        q.append(term_id)
        while (len(q) > 0):
            t_id = q.popleft()
            if t_id not in term_set:
                term_set.add(t_id)
                for parent_id in self.ont[t_id]['is_a']:
                    if parent_id in self.ont:
                        q.append(parent_id)
        return term_set

    def get_parents(self, term_id):
        if term_id not in self.ont:
            return set()
        term_set = set()
        for parent_id in self.ont[term_id]['is_a']:
            if parent_id in self.ont:
                term_set.add(parent_id)
        return term_set

    def get_namespace_terms(self, namespace):
        terms = set()
        for go_id, obj in self.ont.items():
            if obj['namespace'] == namespace:
                terms.add(go_id)
        return terms

    def get_namespace(self, term_id):
        return self.ont[term_id]['namespace']

    def get_term_set(self, term_id):
        if term_id not in self.ont:
            return set()
        term_set = set()
        q = deque()
        q.append(term_id)
        while len(q) > 0:
            t_id = q.popleft()
            if t_id not in term_set:
                term_set.add(t_id)
                for ch_id in self.ont[t_id]['children']:
                    q.append(ch_id)
        return term_set


def apply_go_propagation(predictions, labels, go_to_idx, idx_to_go, go_ontology, task_type):
    namespace = NAMESPACES.get(task_type)
    if namespace is None:
        print(f"Warning: unknown task type {task_type}, cannot apply GO propagation")
        return predictions, labels

    num_samples = predictions.shape[0]
    num_classes = predictions.shape[1]

    go_set = go_ontology.get_namespace_terms(namespace)
    go_set.discard(FUNC_DICT[task_type])

    ancestor_indices_map = {}
    for idx in range(num_classes):
        if idx not in idx_to_go:
            continue
        go_id = idx_to_go[idx]
        if not go_ontology.has_term(go_id):
            continue

        annots = go_ontology.get_anchestors(go_id)
        ancestor_indices = []
        for go_anc in annots:
            if go_anc in go_to_idx:
                ancestor_indices.append(go_to_idx[go_anc])
        ancestor_indices_map[idx] = ancestor_indices

    propagated_predictions = np.full_like(predictions, -1)

    for idx in range(num_classes):
        if idx not in ancestor_indices_map:
            continue

        scores = predictions[:, idx]
        propagated_predictions[:, idx] = np.maximum(
            propagated_predictions[:, idx],
            scores
        )

        ancestor_indices = ancestor_indices_map[idx]
        if not ancestor_indices:
            continue

        for anc_idx in ancestor_indices:
            propagated_predictions[:, anc_idx] = np.maximum(
                propagated_predictions[:, anc_idx],
                scores
            )

    propagated_predictions[propagated_predictions < 0] = 0

    propagated_labels = np.zeros_like(labels)

    ancestor_go_ids_map = {}
    for idx in range(num_classes):
        if idx not in idx_to_go:
            continue
        go_id = idx_to_go[idx]
        if not go_ontology.has_term(go_id):
            continue

        annots = go_ontology.get_anchestors(go_id)
        valid_ancestors = set()
        for go_anc in annots:
            if go_anc in go_set and go_anc in go_to_idx:
                valid_ancestors.add(go_anc)
        ancestor_go_ids_map[go_id] = valid_ancestors

    for i in range(num_samples):
        true_labels = labels[i]

        positive_indices = np.where(true_labels > 0.5)[0]
        if len(positive_indices) == 0:
            continue

        true_go_ids = []
        for idx in positive_indices:
            if idx in idx_to_go:
                true_go_ids.append(idx_to_go[idx])

        ancestors_to_set = set()
        for go_id in true_go_ids:
            if go_id in ancestor_go_ids_map:
                ancestors_to_set.update(ancestor_go_ids_map[go_id])

        for go_id in ancestors_to_set:
            if go_id in go_to_idx:
                propagated_labels[i, go_to_idx[go_id]] = 1.0

        propagated_labels[i, positive_indices] = 1.0

    return propagated_predictions, propagated_labels


def fmax(targets, scores, go_ontology=None, idx_to_go=None):
    targets = ssp.csr_matrix(targets)

    fmax_ = 0.0, 0.0, 0.0
    precisions = []
    recalls = []

    goic_list = []
    for i in range(targets.shape[1]):
        if i < len(idx_to_go):
            goic_list.append(go_ontology.get_ic(idx_to_go[i]))
        else:
            goic_list.append(0.0)
    goic_vector = np.array(goic_list).reshape(-1, 1)

    for cut in (c / 100 for c in range(101)):
        cut_sc = ssp.csr_matrix((scores >= cut).astype(np.int32))
        correct = cut_sc.multiply(targets).sum(axis=1)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            p, r = correct / cut_sc.sum(axis=1), correct / targets.sum(axis=1)
            p_clean = p[np.invert(np.isnan(p))]
            r_clean = r[np.invert(np.isnan(r))]

            if len(p_clean) > 0:
                p = np.average(p_clean)
            else:
                p = 0.0

            if len(r_clean) > 0:
                r = np.average(r_clean)
            else:
                r = 0.0

            fp_sc = cut_sc - cut_sc.multiply(targets)
            fn_sc = targets - cut_sc.multiply(targets)
            mi = fp_sc.dot(goic_vector).sum(axis=0)
            ru = fn_sc.dot(goic_vector).sum(axis=0)
            mi /= len(targets.sum(axis=1))
            ru /= len(targets.sum(axis=1))

        if np.isnan(p) or np.isnan(r):
            precisions.append(0.0)
            recalls.append(0.0)
            continue
        else:
            precisions.append(p)
            recalls.append(r)

        try:
            fmax_ = max(fmax_, (2 * p * r / (p + r) if p + r > 0.0 else 0.0, math.sqrt(ru * ru + mi * mi), cut))
        except ZeroDivisionError:
            pass

    return fmax_[0], fmax_[1], fmax_[2], precisions, recalls


def aupr(targets, scores, go_ontology=None, idx_to_go=None):
    _, _, _, precisions, recalls = fmax(targets, scores, go_ontology, idx_to_go)

    precisions = np.array(precisions)
    recalls = np.array(recalls)
    sorted_index = np.argsort(recalls)
    recalls = recalls[sorted_index]
    precisions = precisions[sorted_index]
    return float(np.clip(np.trapezoid(precisions, recalls), 0.0, 1.0))


def compute_roc(labels, preds):
    fpr, tpr, _ = roc_curve(labels.flatten(), preds.flatten())
    roc_auc = sklearn_auc(fpr, tpr)
    return roc_auc


def compute_pr(labels, preds):
    pos_count = np.sum(labels > 0.5)
    neg_count = np.sum(labels <= 0.5)

    if pos_count == 0 or neg_count == 0 or pos_count == len(labels):
        return 0.0

    precision, recall, _ = precision_recall_curve(labels.flatten(), preds.flatten())

    sorted_index = np.argsort(recall)
    recall_sorted = recall[sorted_index]
    precision_sorted = precision[sorted_index]

    pr_auc = np.trapezoid(precision_sorted, recall_sorted)
    return float(np.clip(pr_auc, 0.0, 1.0))


def auc(targets, scores):
    total_n = 0
    total_sum = 0

    for i in range(targets.shape[1]):
        pos_n = np.sum(targets[:, i])
        if pos_n > 0 and pos_n < len(targets):
            total_n += 1
            roc_auc = compute_roc(targets[:, i], scores[:, i])
            total_sum += roc_auc

    avg_auc = total_sum / total_n if total_n > 0 else 0.0
    return avg_auc
