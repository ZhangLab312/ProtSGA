import os
import random

import numpy as np
import torch
import torch.optim as optim
from torch_geometric.loader import DataLoader
from tqdm import tqdm

from models.model import ProteinModel
from utils.data_loader import load_go_annotations, load_pkl, load_protein_ids
from utils.evaluation import Ontology, apply_go_propagation, auc, aupr, fmax
from utils.loss import AsymmetricLoss, ContrastiveLoss, GraphDistillationLoss


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True


def calculate_class_weights(go_counts, go_to_idx, weight_strategy='inverse_freq', smooth_factor=1.0, cb_beta=0.9):
    num_classes = len(go_to_idx)
    weights = torch.ones(num_classes, dtype=torch.float32)

    total_samples = sum(go_counts.values())

    all_weights_sum = 0
    all_count = 0

    for go_id, count in go_counts.items():
        if go_id in go_to_idx:
            idx = go_to_idx[go_id]

            if weight_strategy == 'inverse_freq':
                weight = 1.0 / (count + smooth_factor)
            elif weight_strategy == 'inverse_sqrt':
                weight = 1.0 / np.sqrt(count + smooth_factor)
            elif weight_strategy == 'log_smooth':
                prob = (count + smooth_factor) / total_samples
                weight = np.power(-np.log(prob + 1e-8) + 1, 1 / 3)
            elif weight_strategy == 'log_smooth_mild':
                prob = (count + smooth_factor) / total_samples
                weight = np.power(-np.log(prob + 1e-8) + 1, 1 / 6)
            elif weight_strategy == 'log_smooth_strong':
                prob = (count + smooth_factor) / total_samples
                weight = -np.log(prob + 1e-8) + 1
            elif weight_strategy == 'cb_loss':
                effective_num = count + smooth_factor
                weight = (1.0 - cb_beta) / (1.0 - np.power(cb_beta, effective_num))
            else:
                weight = 1.0

            weights[idx] = weight
            all_weights_sum += weight
            all_count += 1

    if all_count > 0:
        avg_weight = all_weights_sum / all_count
        for go_id in go_counts:
            if go_id in go_to_idx:
                idx = go_to_idx[go_id]
                weights[idx] = weights[idx] / avg_weight


    return weights


class ProteinDataset(torch.utils.data.Dataset):
    def __init__(self, protein_ids, labels, go_to_idx, task_type, split_dir):
        self.data_list = []
        self.task_type = task_type
        self.split_dir = split_dir

        self.structure_features = self._load_features('structure')

        description_features_dict = self._load_features('description')
        self.description_features = {
            pid: torch.from_numpy(feat)
            for pid, feat in description_features_dict.items()
        }

        filtered_count = 0
        for protein_id in protein_ids:
            if protein_id in labels:
                valid_go_ids = [go_id for go_id in labels[protein_id] if go_id in go_to_idx]

                if not valid_go_ids:
                    filtered_count += 1
                    continue

                label_vec = torch.zeros(len(go_to_idx), dtype=torch.float32)
                for go_id in valid_go_ids:
                    label_vec[go_to_idx[go_id]] = 1.0

                has_structure = protein_id in self.structure_features

                has_description = protein_id in self.description_features

                if has_structure and has_description:
                    self.data_list.append((
                        protein_id,
                        label_vec
                    ))
                else:
                    filtered_count += 1


    def _load_features(self, feature_type):
        features_dict = {}
        part_idx = 0
        while True:
            feature_file = os.path.join(
                self.split_dir,
                f"cafa_{self.split_dir.split('/')[-1]}_{self.task_type}_{feature_type}_features_part{part_idx}.pkl"
            )
            if os.path.exists(feature_file):
                part_features = load_pkl(feature_file)
                features_dict.update(part_features)
                part_idx += 1
            else:
                break

        return features_dict

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        protein_id, label_vec = self.data_list[idx]

        graph = self.structure_features[protein_id]
        description_feat = self.description_features[protein_id]

        return graph, description_feat, label_vec


def train_combined_epoch(model, train_loader, optimizer, global_criterion, tail_criterion, contrastive_criterion, distill_criterion, device, epoch, text_features, total_epochs):
    model.train()

    alpha = 1 - ((epoch) / total_epochs) ** 2
    beta = 1.0 - alpha

    train_loss = 0.0
    global_cls_loss_total = 0.0
    global_prot_text_loss_total = 0.0
    tail_cls_loss_total = 0.0
    tail_prot_text_loss_total = 0.0
    distill_loss_total = 0.0

    progress_bar = tqdm(train_loader, desc=f'Epoch {epoch + 1} joint training of both branches')

    for batch in progress_bar:
        graph, description_feat, labels = batch

        graph = graph.to(device)
        description_feat = description_feat.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        combined_features, protein_norm, text_norm = model.forward_shared(
            graph, description_feat, text_features
        )

        global_logits = model.global_classifier(combined_features)
        tail_logits = model.tail_classifier(combined_features)

        global_cls_loss = global_criterion(global_logits, labels.float())
        global_prot_text_loss = contrastive_criterion(protein_norm, text_norm, labels)

        tail_cls_loss = tail_criterion(tail_logits, labels.float())
        tail_prot_text_loss = contrastive_criterion(protein_norm, text_norm, labels)

        distill_loss = distill_criterion(global_logits, tail_logits)

        global_total_loss = alpha * (global_cls_loss + 0.2 * global_prot_text_loss)

        tail_total_loss = beta * (tail_cls_loss + 0.2 * tail_prot_text_loss) + distill_loss

        total_loss = global_total_loss + tail_total_loss

        total_loss.backward()
        optimizer.step()

        train_loss += total_loss.item()
        global_cls_loss_total += global_cls_loss.item()
        global_prot_text_loss_total += global_prot_text_loss.item()
        tail_cls_loss_total += tail_cls_loss.item()
        tail_prot_text_loss_total += tail_prot_text_loss.item()
        distill_loss_total += distill_loss.item()

        progress_bar.set_postfix({
            'loss': f'{total_loss.item():.6f}',
            'α': f'{alpha:.3f}',
            'β': f'{beta:.3f}'
        })

    avg_train_loss = train_loss / len(train_loader)
    avg_global_cls_loss = global_cls_loss_total / len(train_loader)
    avg_global_prot_text_loss = global_prot_text_loss_total / len(train_loader)
    avg_tail_cls_loss = tail_cls_loss_total / len(train_loader)
    avg_tail_prot_text_loss = tail_prot_text_loss_total / len(train_loader)
    avg_distill_loss = distill_loss_total / len(train_loader)

    return (avg_train_loss, avg_global_cls_loss, avg_global_prot_text_loss,
            avg_tail_cls_loss, avg_tail_prot_text_loss, avg_distill_loss, alpha, beta)


def test_epoch(model, test_loader, criterion, device, epoch, text_features, go_to_idx=None, idx_to_go=None, go_ontology=None, task_type=None):
    model.eval()
    test_loss = 0.0
    all_preds = []
    all_labels = []
    progress_bar = tqdm(test_loader, desc=f'Epoch {epoch + 1} test')

    with torch.no_grad():
        for batch in progress_bar:
            graph, description_feat, labels = batch

            graph = graph.to(device)
            description_feat = description_feat.to(device)
            labels = labels.to(device)

            combined_features, _, _, _ = model.forward_shared(graph, description_feat, text_features)
            logits = model.tail_classifier(combined_features)
            loss = criterion(logits, labels.float())
            test_loss += loss.item()

            progress_bar.set_postfix({'loss': f'{loss.item():.6f}'})

            pred_scores = torch.sigmoid(logits).cpu().numpy()
            labels_np = labels.cpu().numpy()

            all_preds.append(pred_scores)
            all_labels.append(labels_np)

    all_preds = np.vstack(all_preds)
    all_labels = np.vstack(all_labels)

    propagated_preds, propagated_labels = apply_go_propagation(
        all_preds, all_labels, go_to_idx, idx_to_go, go_ontology, task_type
    )

    fmax_score, smin_score, threshold, _, _ = fmax(propagated_labels, propagated_preds, go_ontology, idx_to_go)
    aupr_score = aupr(propagated_labels, propagated_preds, go_ontology, idx_to_go)
    auc_score = auc(propagated_labels, propagated_preds)

    print(f'📊 Overall metrics - F-max: {fmax_score:.4f}, AUPR: {aupr_score:.4f}, AUC: {auc_score:.4f}, S-min: {smin_score:.4f}, threshold: {threshold:.2f}')

    avg_test_loss = test_loss / len(test_loader)

    return avg_test_loss, fmax_score, aupr_score, auc_score, smin_score, threshold


def main(task_type, base_data_dir, model_save_dir, in_dim, hidden_dim, num_classes, text_dim, epochs, lr, batch_size, go_file_path=None,
         seed=None, resume_checkpoint=None):
    set_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    train_split_dir = os.path.join(base_data_dir, task_type, "train")
    test_split_dir = os.path.join(base_data_dir, task_type, "test")
    task_dir = os.path.join(base_data_dir, task_type)

    train_id_file = os.path.join(train_split_dir, f"cafa_train_{task_type}_ids.txt")
    test_id_file = os.path.join(test_split_dir, f"cafa_test_{task_type}_ids.txt")

    train_protein_ids = load_protein_ids(train_id_file)
    test_protein_ids = load_protein_ids(test_id_file)

    text_features = {}

    part_idx = 0
    while True:
        text_file = os.path.join(task_dir, f"{task_type}_go_description_features_part{part_idx}.pkl")
        if os.path.exists(text_file):
            part_features = load_pkl(text_file)
            text_features.update(part_features)
            part_idx += 1
        else:
            break

    train_annotation_file = os.path.join(train_split_dir, f"cafa_train_{task_type}_annotations.tsv")
    test_annotation_file = os.path.join(test_split_dir, f"cafa_test_{task_type}_annotations.tsv")

    train_labels = load_go_annotations(train_annotation_file)
    test_labels = load_go_annotations(test_annotation_file)

    train_go_terms = set()
    for go_ids in train_labels.values():
        for go_id in go_ids:
            if go_id in text_features:
                train_go_terms.add(go_id)

    train_go_to_idx = {go_term: idx for idx, go_term in enumerate(sorted(train_go_terms))}
    train_num_classes = len(train_go_to_idx)

    go_to_idx = train_go_to_idx
    idx_to_go = {idx: go_term for go_term, idx in train_go_to_idx.items()}
    num_classes = train_num_classes

    train_go_counts = {}
    for go_ids in train_labels.values():
        for go_id in go_ids:
            train_go_counts[go_id] = train_go_counts.get(go_id, 0) + 1

    filtered_train_go_counts = {go_id: count for go_id, count in train_go_counts.items() if go_id in go_to_idx}

    class_weights = calculate_class_weights(
        filtered_train_go_counts,
        go_to_idx,
        weight_strategy='inverse_sqrt',
        smooth_factor=1,
        cb_beta=0.9
    )

    go_ontology = None
    if go_file_path and os.path.exists(go_file_path):
        try:
            go_ontology = Ontology(go_file_path, with_rels=True)

            train_annotations = list(train_labels.values())
            go_ontology.calculate_ic(train_annotations)
        except Exception:
            go_ontology = None

    all_go_text_features = []
    for go_term in sorted(train_go_terms):
        all_go_text_features.append(torch.tensor(text_features[go_term], dtype=torch.float32))
    all_go_text_features = torch.stack(all_go_text_features)

    train_dataset = ProteinDataset(
        train_protein_ids,
        train_labels,
        go_to_idx,
        task_type,
        train_split_dir
    )

    test_dataset = ProteinDataset(
        test_protein_ids,
        test_labels,
        go_to_idx,
        task_type,
        test_split_dir
    )

    num_workers = 4
    pin_memory = torch.cuda.is_available()
    prefetch_factor = 2

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=False
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=True if num_workers > 0 else False,
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        drop_last=False
    )


    os.makedirs(model_save_dir, exist_ok=True)

    all_go_text_features = all_go_text_features.to(device)
    class_weights = class_weights.to(device)

    model = ProteinModel(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        num_classes=num_classes,
        text_dim=text_dim
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    tail_criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=2, clip=0.05, alpha=class_weights)
    global_criterion = AsymmetricLoss(gamma_neg=4, gamma_pos=2, clip=0.05, alpha=None)
    contrastive_criterion = ContrastiveLoss(temperature=100)
    distill_criterion = GraphDistillationLoss(alpha=0.2, rw_alpha=0, T=2, gamma=1)

    start_epoch = 0
    best_performance = -1
    best_epoch = start_epoch
    patience = 6
    no_improve = 0

    if resume_checkpoint is not None:
        if os.path.exists(resume_checkpoint):
            checkpoint = torch.load(resume_checkpoint, map_location=device)
            model_state = checkpoint.get('model_state_dict', checkpoint)
            model.load_state_dict(model_state)
            if 'optimizer_state_dict' in checkpoint:
                try:
                    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
                    for state in optimizer.state.values():
                        for k, v in state.items():
                            if isinstance(v, torch.Tensor):
                                state[k] = v.to(device)
                except Exception:
                    pass
            start_epoch = checkpoint.get('epoch', start_epoch)

    for epoch in range(start_epoch, epochs):
        combined_results = train_combined_epoch(
            model, train_loader, optimizer, global_criterion, tail_criterion, contrastive_criterion,
            distill_criterion, device, epoch, all_go_text_features, epochs
        )

        (train_loss, global_cls_loss, global_pt_loss,
         tail_cls_loss, tail_pt_loss, distill_loss, alpha, beta) = combined_results


        if epoch >= 11:
            avg_test_loss, fmax_score, aupr_score, auc_score, smin_score, threshold = test_epoch(
                model, test_loader, tail_criterion, device, epoch, all_go_text_features,
                go_to_idx=go_to_idx, idx_to_go=idx_to_go,
                go_ontology=go_ontology, task_type=task_type
            )

            current_performance = 0.4 * fmax_score + 0.6 * aupr_score


            if current_performance > best_performance:
                best_performance = current_performance
                best_epoch = epoch
                no_improve = 0

                model_path = os.path.join(model_save_dir, f"ProtSGA_{task_type}_complete_best_model.pt")
                checkpoint = {
                    'epoch': epoch + 1,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict()
                }
                torch.save(checkpoint, model_path)
            else:
                no_improve += 1

            if no_improve >= patience:
                break

        epoch_model_path = os.path.join(model_save_dir, f"ProtSGA_{task_type}_latest.pt")
        epoch_checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict()
        }
        torch.save(epoch_checkpoint, epoch_model_path)

    del model, optimizer, all_go_text_features, class_weights

    return best_performance


if __name__ == '__main__':
    task_type = 'cc'
    base_data_dir = r"./data/CAFA"
    go_file_path = r"./data/go.obo"
    model_save_dir = r"./checkpoints"
    in_dim = 2590
    hidden_dim = 256
    text_dim = 1024
    epochs = 23
    lr = 1e-5
    batch_size = 8
    seed = 42
    resume_checkpoint = os.path.join(model_save_dir, f"ProtSGA_{task_type}_latest.pt")

    main(task_type, base_data_dir, model_save_dir, in_dim, hidden_dim, None, text_dim, epochs, lr, batch_size, go_file_path, seed, resume_checkpoint=resume_checkpoint)
