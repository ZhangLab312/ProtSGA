import gc
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from Bio import PDB
from Bio.SeqUtils import seq1
from torch_geometric.data import Data
from tqdm.auto import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import (
    load_pkl,
    load_protein_ids,
    load_reference_sequences,
    save_pkl
)

STANDARD_AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")

AA_TO_IDX = {
    'A': 0, 'C': 1, 'D': 2, 'E': 3, 'F': 4,
    'G': 5, 'H': 6, 'I': 7, 'K': 8, 'L': 9,
    'M': 10, 'N': 11, 'P': 12, 'Q': 13, 'R': 14,
    'S': 15, 'T': 16, 'V': 17, 'W': 18, 'Y': 19
}


def get_amino_acid_features(aa_seq):
    aa_features = torch.zeros(len(aa_seq), 20)
    for i, aa in enumerate(aa_seq):
        aa_features[i, AA_TO_IDX[aa]] = 1.0
    return aa_features


def positional_embeddings(edge_index, num_embeddings=16):
    d = edge_index[0] - edge_index[1]

    frequency = torch.exp(
        torch.arange(0, num_embeddings, 2, dtype=torch.float32, device=edge_index.device)
        * -(np.log(10000.0) / num_embeddings)
    )
    angles = d.unsqueeze(-1) * frequency
    PE = torch.cat((torch.cos(angles), torch.sin(angles)), -1)
    return PE


def get_direction_features(ca_coords, edge_index):
    src, dst = edge_index
    direction_vectors = ca_coords[dst] - ca_coords[src]
    direction_vectors = F.normalize(direction_vectors, dim=1)
    return direction_vectors


def load_ic_values(task_type, data_split, output_dir):
    all_ic = {}
    part_num = 0

    while True:
        ic_file = os.path.join(output_dir, f"cafa_{data_split}_{task_type}_ic_features_part{part_num}.pkl")
        if not os.path.exists(ic_file):
            break

        part_ic = load_pkl(ic_file)
        all_ic.update(part_ic)
        part_num += 1

    return all_ic


def load_esm_features(task_type, data_split, output_dir):
    all_esm = {}
    part_num = 0

    while True:
        esm_file = os.path.join(output_dir, f"cafa_{data_split}_{task_type}_esm_features_part{part_num}.pkl")
        if not os.path.exists(esm_file):
            break

        part_esm = load_pkl(esm_file)
        all_esm.update(part_esm)
        part_num += 1

    return all_esm


def load_dssp_features(task_type, data_split, output_dir):
    all_dssp = {}
    part_num = 0

    while True:
        dssp_file = os.path.join(output_dir, f"cafa_{data_split}_{task_type}_dssp_features_part{part_num}.pkl")
        if not os.path.exists(dssp_file):
            break

        part_dssp = load_pkl(dssp_file)
        all_dssp.update(part_dssp)
        part_num += 1

    return all_dssp


def extract_pdb_structure(pdb_file):
    try:
        parser = PDB.PDBParser(QUIET=True)
        structure = parser.get_structure("protein", pdb_file)

        aa_seq = ""
        ca_coords = []

        model = structure[0]

        max_residues = 0
        best_chain = None

        for chain in model:
            residue_count = sum(1 for r in chain if r.id[0] == ' ' and 'CA' in r)
            if residue_count > max_residues:
                max_residues = residue_count
                best_chain = chain

        if best_chain is None:
            return None, None

        for residue in best_chain:
            if residue.id[0] == ' ' and 'CA' in residue:
                aa = seq1(residue.resname)
                if aa in STANDARD_AMINO_ACIDS:
                    aa_seq += aa
                    ca_coords.append(residue['CA'].get_coord())

        return aa_seq, ca_coords

    except Exception as e:
        return None, None


def build_protein_graph(protein_id, pdb_file, ic_dict=None, dssp_dict=None, esm_dict=None, max_distance=10.0):
    aa_seq, ca_coords = extract_pdb_structure(pdb_file)

    if aa_seq is None or len(aa_seq) == 0:
        return None

    ca_coords_array = np.array(ca_coords)

    diff = ca_coords_array[:, np.newaxis, :] - ca_coords_array[np.newaxis, :, :]

    distances = np.sqrt(np.sum(diff ** 2, axis=2))

    src, dst = np.where((distances <= max_distance) & (np.eye(len(ca_coords_array)) == 0))

    if len(src) == 0:
        return None

    dist_values = distances[src, dst]

    edge_index = torch.tensor(np.vstack([src, dst]), dtype=torch.long)
    edge_attr = torch.tensor(dist_values[:, np.newaxis], dtype=torch.float)

    aa_onehot = get_amino_acid_features(aa_seq)

    ca_coords_tensor = torch.tensor(ca_coords_array, dtype=torch.float)

    pos_embeddings = positional_embeddings(edge_index)

    direction_features = get_direction_features(ca_coords_tensor, edge_index)

    ic_values = ic_dict[protein_id]
    ic_tensor = torch.tensor(ic_values, dtype=torch.float)

    src_ic = ic_tensor[edge_index[0] % len(ic_values)]
    dst_ic = ic_tensor[edge_index[1] % len(ic_values)]
    edge_ic_avg = (src_ic + dst_ic) / 2

    hbond_features = None
    dssp_tensor = None
    if dssp_dict and protein_id in dssp_dict:
        dssp_features = dssp_dict[protein_id]

        if len(dssp_features) == len(aa_seq):
            dssp_tensor = torch.tensor(dssp_features, dtype=torch.float)

            src_nodes = edge_index[0]
            dst_nodes = edge_index[1]

            src_nh_o = dssp_tensor[src_nodes, 10].unsqueeze(1)
            src_o_nh = dssp_tensor[src_nodes, 11].unsqueeze(1)
            dst_nh_o = dssp_tensor[dst_nodes, 10].unsqueeze(1)
            dst_o_nh = dssp_tensor[dst_nodes, 11].unsqueeze(1)

            hbond_features = torch.cat([src_nh_o, src_o_nh, dst_nh_o, dst_o_nh], dim=1)

    if hbond_features is None:
        hbond_features = torch.zeros(edge_index.size(1), 4, dtype=torch.float)

    edge_features = torch.cat([
        edge_attr,
        pos_embeddings,
        direction_features,
        edge_ic_avg.unsqueeze(1),
        hbond_features
    ], dim=1)

    esm_tensor = None
    if esm_dict and protein_id in esm_dict:
        esm_features = esm_dict[protein_id]
        if len(esm_features) == len(aa_seq):
            esm_tensor = torch.tensor(esm_features, dtype=torch.float)

    node_features = aa_onehot

    if esm_tensor is not None:
        node_features = torch.cat([node_features, esm_tensor], dim=1)

    if dssp_tensor is not None:
        dssp_struct_features = dssp_tensor[:, :10]
        node_features = torch.cat([node_features, dssp_struct_features], dim=1)

    graph = Data(
        x=node_features,
        edge_index=edge_index,
        edge_attr=edge_features
    )

    return graph


def main(task_type, data_split, id_file, pdb_dir, output_dir, fasta_file=None, max_distance=10.0):

    os.makedirs(output_dir, exist_ok=True)

    protein_ids = load_protein_ids(id_file)

    ref_sequences = {}
    if fasta_file and os.path.exists(fasta_file):
        ref_sequences = load_reference_sequences(fasta_file, set(protein_ids))

    ic_dict = load_ic_values(task_type, data_split, output_dir)
    if not ic_dict:
        return

    dssp_dict = load_dssp_features(task_type, data_split, output_dir)

    esm_dict = load_esm_features(task_type, data_split, output_dir)

    original_count = len(protein_ids)
    protein_ids = [pid for pid in protein_ids if pid in ic_dict]

    if len(protein_ids) == 0:
        return

    graphs_dict = {}
    success_count = 0
    failed_count = 0
    seq_mismatch_count = 0
    batch_count = 0
    file_idx = 0

    for i, protein_id in enumerate(tqdm(protein_ids, desc="Building protein graphs")):
        pdb_file = os.path.join(pdb_dir, f"{protein_id}.pdb")

        if not os.path.exists(pdb_file):
            failed_count += 1
            continue

        aa_seq, ca_coords = extract_pdb_structure(pdb_file)

        if aa_seq is None or len(aa_seq) == 0:
            failed_count += 1
            continue

        if protein_id in ref_sequences:
            ref_seq = ref_sequences[protein_id]
            if aa_seq != ref_seq:
                seq_mismatch_count += 1
                failed_count += 1
                continue

        graph = build_protein_graph(
            protein_id=protein_id,
            pdb_file=pdb_file,
            ic_dict=ic_dict,
            dssp_dict=dssp_dict,
            esm_dict=esm_dict,
            max_distance=max_distance
        )

        if graph is not None:
            graphs_dict[protein_id] = graph
            success_count += 1
            batch_count += 1

            if batch_count % 5000 == 0 or i == len(protein_ids) - 1:
                if graphs_dict:
                    output_file = os.path.join(
                        output_dir,
                        f"cafa_{data_split}_{task_type}_structure_features_part{file_idx}.pkl"
                    )
                    save_pkl(output_file, graphs_dict)


                    graphs_dict = {}
                    file_idx += 1

                    gc.collect()
                    torch.cuda.empty_cache() if torch.cuda.is_available() else None
        else:
            failed_count += 1



if __name__ == '__main__':
    task_type = 'cc'
    data_split = 'train'
    max_distance = 10.0

    base_data_dir = "./data/CAFA"

    split_dir = os.path.join(base_data_dir, task_type, data_split)

    id_file = os.path.join(split_dir, f"cafa_{data_split}_{task_type}_ids.txt")
    fasta_file = os.path.join(split_dir, f"cafa_{data_split}_{task_type}_sequence.fasta")

    pdb_dir = os.path.join(base_data_dir, "pdb_files")

    output_dir = split_dir

    main(
        task_type=task_type,
        data_split=data_split,
        id_file=id_file,
        pdb_dir=pdb_dir,
        output_dir=output_dir,
        fasta_file=fasta_file,
        max_distance=max_distance
    )
