import gc
import os
import pickle as pkl

import pandas as pd
from Bio import SeqIO


def save_pkl(file_path, val):
    with open(file_path, 'wb') as fw:
        pkl.dump(val, fw, protocol=4)
        fw.flush()
        try:
            os.fsync(fw.fileno())
        except (AttributeError, OSError):
            pass
    gc.collect()


def load_pkl(file_path):
    if not os.path.exists(file_path):
        return None
    with open(file_path, 'rb') as fr:
        data = pkl.load(fr)
    return data


def load_protein_ids(id_file):
    with open(id_file, 'r') as f:
        lines = f.readlines()
        protein_ids = [line.strip() for line in lines[1:] if line.strip()]

    return protein_ids


def load_reference_sequences(fasta_file, target_ids=None):
    id_to_sequence = {}
    processed_count = 0

    if not os.path.exists(fasta_file):
        return id_to_sequence

    for record in SeqIO.parse(fasta_file, 'fasta'):
        seq_id = record.id
        if target_ids is None or seq_id in target_ids:
            id_to_sequence[seq_id] = str(record.seq).upper()
            processed_count += 1

    return id_to_sequence


def load_protein_descriptions(tsv_file, target_ids=None, clean_func=None):
    try:
        df = pd.read_csv(tsv_file, sep='\t', encoding='utf-8')
    except Exception as e:
        return {}

    id_to_description = {}
    processed_count = 0
    skipped_count = 0

    if 'PRO_ID' in df.columns:
        id_col = 'PRO_ID'
    elif 'PDB_CHAIN' in df.columns:
        id_col = 'PDB_CHAIN'
    else:
        return {}

    for _, row in df.iterrows():
        protein_id = row[id_col]

        if target_ids is None or protein_id in target_ids:
            de_desc = str(row.get('DE', '')).strip() if not pd.isna(row.get('DE', '')) else ''
            cc_desc = str(row.get('CC', '')).strip() if not pd.isna(row.get('CC', '')) else ''

            if clean_func:
                de_desc = clean_func(de_desc) if de_desc else ''
                cc_desc = clean_func(cc_desc) if cc_desc else ''

            combined_desc = ""
            if de_desc:
                combined_desc += f"Protein Name: {de_desc}"
            if cc_desc:
                if combined_desc:
                    combined_desc += " | "
                combined_desc += f"Function: {cc_desc}"

            if not combined_desc.strip():
                skipped_count += 1
                continue

            id_to_description[protein_id] = combined_desc
            processed_count += 1

    return id_to_description


def load_go_ids(id_file):
    go_ids = []
    try:
        with open(id_file, 'r') as f:
            lines = f.readlines()

        for line in lines[1:]:
            go_id = line.strip()
            if go_id:
                go_ids.append(go_id)

        return go_ids

    except Exception as e:
        return []


def load_go_descriptions(tsv_file, clean_func=None):
    descriptions_dict = {}

    try:
        df = pd.read_csv(tsv_file, sep='\t')

        required_columns = ['GO_ID', 'name', 'def']
        if not all(col in df.columns for col in required_columns):
            return descriptions_dict

        for _, row in df.iterrows():
            go_id = row['GO_ID']
            name = str(row['name']) if not pd.isna(row['name']) else ""
            definition = str(row['def']) if not pd.isna(row['def']) else ""

            description = f"{name}. {definition}" if name and definition else name or definition

            if clean_func and callable(clean_func):
                description = clean_func(description)

            if description.strip():
                descriptions_dict[go_id] = description.strip()

        total_gos = len(descriptions_dict)

        return descriptions_dict

    except Exception as e:
        return {}


def load_go_annotations(annotation_file):
    annotations_dict = {}

    with open(annotation_file, 'r') as f:
        next(f)
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) >= 2:
                protein_id = parts[0]
                go_id = parts[1]

                if protein_id not in annotations_dict:
                    annotations_dict[protein_id] = []

                annotations_dict[protein_id].append(go_id)

    return annotations_dict


def load_go_annotations_with_scores(annotation_file):
    annotations_dict = {}

    with open(annotation_file, 'r') as f:
        header = f.readline().strip().split('\t')
        try:
            idx_pro = header.index('PRO_ID')
        except ValueError:
            idx_pro = 0
        try:
            idx_go = header.index('GO_ID')
        except ValueError:
            idx_go = 1
        idx_score = header.index('Score') if 'Score' in header else None

        for line in f:
            parts = line.strip().split('\t')
            if len(parts) <= idx_go:
                continue
            protein_id = parts[idx_pro]
            go_id = parts[idx_go]
            score = 1.0
            if idx_score is not None and len(parts) > idx_score:
                try:
                    score = float(parts[idx_score])
                except Exception:
                    score = 1.0

            if protein_id not in annotations_dict:
                annotations_dict[protein_id] = {}
            annotations_dict[protein_id][go_id] = score

    return annotations_dict
