# ProtSGA

Protein function prediction (GO annotation) on CAFA-style data. A structure-aware
GNN encodes protein graphs, which are fused with ESM embeddings, GO text embeddings
and protein descriptions. Two classifier branches are trained jointly:

Predictions are propagated over the GO ontology before computing F-max, AUPR, AUC.

## Layout

```
ProtSGA/
├── train.py                 # training / evaluation
├── models/model.py          # GNN encoder + ProteinModel
├── utils/                   # data loading, evaluation, losses
└── Dataset/structure_feature.py  # builds protein graphs from PDB files
```

## Requirements

Python 3.8+, `torch`, `torch-geometric`, `torch-scatter`, `numpy`, `pandas`,
`scipy`, `scikit-learn`, `biopython`, `tqdm`.

## Usage

1. Train (config at the bottom of `train.py`, default task `cc`, checkpoints in `./checkpoints`):

   ```bash
   python train.py
   ```
