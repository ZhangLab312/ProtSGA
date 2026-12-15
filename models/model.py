import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import global_mean_pool, TransformerConv
from torch_scatter import scatter_mean


class EdgeMLP(nn.Module):
    def __init__(self, num_hidden, dropout=0.3):
        super(EdgeMLP, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(num_hidden)
        self.W11 = nn.Linear(3 * num_hidden, num_hidden, bias=True)
        self.W12 = nn.Linear(num_hidden, num_hidden, bias=True)
        self.act = (torch.nn.GELU())

    def forward(self, h_V, edge_index, h_E):
        src_idx = edge_index[0]
        dst_idx = edge_index[1]

        h_EV = torch.cat([h_V[src_idx], h_E, h_V[dst_idx]], dim=-1)
        h_message = self.W12(self.act(self.W11(h_EV)))
        h_E = self.norm(h_E + self.dropout(h_message))
        return h_E


class Context(nn.Module):
    def __init__(self, num_hidden):
        super(Context, self).__init__()

        self.V_MLP_g = nn.Sequential(
            nn.Linear(num_hidden, num_hidden),
            nn.LeakyReLU(),
            nn.Linear(num_hidden, num_hidden),
            nn.Sigmoid()
        )

    def forward(self, h_V, batch_id):
        c_V = scatter_mean(h_V, batch_id, dim=0)
        h_V = h_V * self.V_MLP_g(c_V[batch_id])
        return h_V


class GNNLayer(nn.Module):
    def __init__(self, num_hidden, dropout=0.3, num_heads=8):
        super(GNNLayer, self).__init__()
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.ModuleList([nn.LayerNorm(num_hidden) for _ in range(2)])

        self.attention = TransformerConv(in_channels=num_hidden, out_channels=int(num_hidden / num_heads), heads=num_heads, dropout=dropout,
                                         edge_dim=num_hidden, root_weight=False)
        self.PositionWiseFeedForward = nn.Sequential(
            nn.Linear(num_hidden, num_hidden * 4),
            nn.LeakyReLU(),
            nn.Linear(num_hidden * 4, num_hidden)
        )
        self.edge_update = EdgeMLP(num_hidden, dropout)
        self.context = Context(num_hidden)

    def forward(self, h_V, edge_index, h_E, batch_id):
        dh = self.attention(h_V, edge_index, h_E)
        h_V = self.norm[0](h_V + self.dropout(dh))

        dh = self.PositionWiseFeedForward(h_V)
        h_V = self.norm[1](h_V + self.dropout(dh))

        h_E = self.edge_update(h_V, edge_index, h_E)

        h_V = self.context(h_V, batch_id)

        return h_V, h_E


class Graph_encoder(nn.Module):
    def __init__(self, node_in_dim, edge_in_dim, hidden_dim, num_layers=4, drop_rate=0.3):
        super(Graph_encoder, self).__init__()

        self.node_embedding = nn.Linear(node_in_dim, hidden_dim, bias=True)
        self.edge_embedding = nn.Linear(edge_in_dim, hidden_dim, bias=True)
        self.norm_nodes = nn.LayerNorm(hidden_dim)
        self.norm_edges = nn.LayerNorm(hidden_dim)

        self.W_v = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.W_e = nn.Linear(hidden_dim, hidden_dim, bias=True)

        self.layers = nn.ModuleList(
            GNNLayer(num_hidden=hidden_dim, dropout=drop_rate, num_heads=8)
            for _ in range(num_layers))

    def forward(self, h_V, edge_index, h_E, batch_id):
        h_V = self.W_v(self.norm_nodes(self.node_embedding(h_V)))
        h_E = self.W_e(self.norm_edges(self.edge_embedding(h_E)))

        for layer in self.layers:
            h_V, h_E = layer(h_V, edge_index, h_E, batch_id)

        return h_V


class GCN(torch.nn.Module):
    def __init__(self, in_dim, hidden_dim, edge_dim=25, num_layers=4):
        super(GCN, self).__init__()
        self.graph_encoder = Graph_encoder(
            node_in_dim=in_dim,
            edge_in_dim=edge_dim,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            drop_rate=0.3
        )
        self.hidden_dim = hidden_dim

        self.node_norm = nn.LayerNorm(hidden_dim)

    def forward(self, data):
        x, edge_index, batch = data.x, data.edge_index, data.batch

        esm_features = x[:, 20:2580]

        if hasattr(data, 'edge_attr') and data.edge_attr is not None:
            edge_attr = data.edge_attr
        else:
            edge_attr = torch.zeros((edge_index.size(1), 25), device=x.device)

        node_features = self.graph_encoder(x, edge_index, edge_attr, batch)

        graph_vector = global_mean_pool(node_features, batch)

        esm_pooled = global_mean_pool(esm_features, batch)

        return graph_vector, esm_pooled


class Classifier(nn.Module):
    def __init__(self, input_dim, num_classes):
        super().__init__()
        hidden = input_dim * 2
        self.classify = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.Dropout(0.3),
            nn.GELU(),
            nn.Linear(hidden, hidden),
            nn.Dropout(0.3),
            nn.GELU(),
            nn.Linear(hidden, num_classes)
        )

    def forward(self, protein_vector):
        return self.classify(protein_vector)


class ProteinModel(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, text_dim):
        super().__init__()
        self.gcn = GCN(in_dim, hidden_dim)

        self.protein_proj = nn.Sequential(
            nn.Linear(hidden_dim, text_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(text_dim, text_dim),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        esm_dim = 2560
        b = 1
        gamma = 2
        kernel_size = int(abs((math.log)(esm_dim, 2) + b) / gamma)
        kernel_size = kernel_size if kernel_size % 2 else kernel_size + 1
        self.esm_GAP = nn.AdaptiveAvgPool1d(1)
        self.esm_GMP = nn.AdaptiveMaxPool1d(1)
        self.esm_Conv1D = nn.Conv1d(2, esm_dim, kernel_size=kernel_size, padding=(kernel_size - 1) // 2)
        self.esm_OUT = nn.Dropout(0.3)
        self.esm_FClayer = nn.Sequential(
            nn.Linear(esm_dim, text_dim),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(text_dim, text_dim),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        self.description_proj = nn.Sequential(
            nn.Linear(text_dim, text_dim),
            nn.GELU(),
            nn.Dropout(0.3)
        )

        self.global_classifier = Classifier(text_dim * 3, num_classes)
        self.tail_classifier = Classifier(text_dim * 3, num_classes)

    def forward_shared(self, data, description_features, text_features):
        description_pross = self.description_proj(description_features)
        graph_vector, esm_pooled = self.gcn(data)
        protein_features = self.protein_proj(graph_vector)
        protein_norm = F.normalize(protein_features, p=2, dim=-1)
        description_norm = F.normalize(description_pross, p=2, dim=-1)
        text_norm = F.normalize(text_features, p=2, dim=-1)
        esm_norm = F.normalize(esm_pooled, p=2, dim=-1)

        protein_sim = torch.matmul(protein_norm, text_norm.t())
        protein_weights = (protein_sim * 100).softmax(dim=-1)
        protein_mapped = torch.matmul(protein_weights, text_norm)
        protein_mapped = F.normalize(protein_mapped, p=2, dim=-1)
        protein_fused = 0.7 * protein_norm + 0.3 * protein_mapped

        avg_out = self.esm_GAP(esm_norm)
        max_out = self.esm_GMP(esm_norm)
        x = torch.cat((avg_out, max_out), dim=1).permute(1, 0)
        x = self.esm_Conv1D(x)
        x = self.esm_OUT(esm_norm * x.T)
        seq_out = x.view(x.size(0), -1)
        seq_out = F.dropout(self.esm_FClayer(seq_out), p=0.3, training=self.training)
        seq_out = F.relu(seq_out)

        combined_features = torch.cat([protein_fused, seq_out, description_norm], dim=1)

        return combined_features, protein_norm, text_norm

    def forward(self, data, description_features, text_features, branch='tail'):
        combined_features, protein_norm, text_norm = self.forward_shared(
            data, description_features, text_features
        )

        if branch == 'global':
            logits = self.global_classifier(combined_features)
        elif branch == 'tail':
            logits = self.tail_classifier(combined_features)
        else:
            raise ValueError(f"Unknown branch: {branch}. Must be 'global' or 'tail'")

        return logits, protein_norm, text_norm
