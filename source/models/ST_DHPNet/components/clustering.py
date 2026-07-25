import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Parameter
from torch.nn.functional import normalize
from entmax import entmax15



class PriorGuidedClustering(nn.Module):
    """
    Groups node features into functional communities using cross-attention
    guided by an anatomical prior (Dice score matrix). This module is the
    core of the "Prior-Guided Clustering Module" from the paper.
    """

    def __init__(
            self,
            cluster_number: int,
            embedding_dimension: int,
            node_number: int,
            dice_prior: torch.Tensor,
            encoder_hidden_dimension: int = 32,
            num_heads: int = 8,
            dropout: float = 0.1,
            orthogonal_init: bool = True,
            freeze_centers: bool = True,
    ):
        super().__init__()
        self.embedding_dimension = embedding_dimension
        self.cluster_number = cluster_number
        self.num_heads = num_heads

        assert embedding_dimension % num_heads == 0, "Embedding dimension must be divisible by num_heads"
        self.head_dim = embedding_dimension // num_heads

        self.register_buffer('dice_prior', normalize(dice_prior, p=2, dim=1))

        self.intra_q_proj = nn.Linear(self.embedding_dimension, self.embedding_dimension)
        self.intra_k_proj = nn.Linear(self.embedding_dimension, self.embedding_dimension)
        self.intra_v_proj = nn.Linear(self.embedding_dimension, self.embedding_dimension)
        self.intra_dropout = nn.Dropout(0.1)
        self.intra_norm = nn.LayerNorm(self.embedding_dimension)
        self.norm_intra_fuse = nn.LayerNorm(self.embedding_dimension)
        self.inter_dropout = nn.Dropout(0.1)
        self.norm_inter_fuse = nn.LayerNorm(self.embedding_dimension)

        self.encoder = nn.Sequential(
            nn.Linear(embedding_dimension * node_number, encoder_hidden_dimension),
            nn.LeakyReLU(),
            nn.Linear(encoder_hidden_dimension, encoder_hidden_dimension),
            nn.LeakyReLU(),
            nn.Linear(encoder_hidden_dimension, embedding_dimension * node_number),
        )

        # Initialize community prototypes (cluster centers)
        initial_centers = torch.zeros(cluster_number, embedding_dimension)
        nn.init.xavier_uniform_(initial_centers)

        if orthogonal_init:
            with torch.no_grad():
                for i in range(1, cluster_number):
                    proj = torch.sum(initial_centers[:i] * initial_centers[i], dim=1, keepdim=True)
                    initial_centers[i] -= torch.sum(proj * initial_centers[:i], dim=0)
                    initial_centers[i] /= torch.norm(initial_centers[i], p=2)

        self.community_prototypes = Parameter(initial_centers, requires_grad=not freeze_centers)

        # Projection layers for cross-attention
        self.q_proj = nn.Linear(embedding_dimension, embedding_dimension)
        self.k_proj = nn.Linear(embedding_dimension, embedding_dimension)
        self.v_proj = nn.Linear(embedding_dimension, embedding_dimension)

        # Self-attention and FFN to refine community representations
        self.self_attn = nn.MultiheadAttention(
            embed_dim=embedding_dimension, num_heads=num_heads, dropout=dropout, batch_first=True)

        self.ffn = nn.Sequential(
            nn.Linear(embedding_dimension, embedding_dimension * 4),
            nn.LeakyReLU(),
            nn.Dropout(dropout),
            nn.Linear(embedding_dimension * 4, embedding_dimension)
        )

        # Normalization and Dropout layers
        self.norm1 = nn.LayerNorm(embedding_dimension)
        self.norm2 = nn.LayerNorm(embedding_dimension)
        self.norm3 = nn.LayerNorm(embedding_dimension)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

    def forward(self, node_features: torch.Tensor, ec: torch.Tensor):
        batch_size, node_num, _ = node_features.shape

        flattened_features = node_features.view(batch_size, -1)
        encoded_flat = self.encoder(flattened_features)
        refined_node_features = encoded_flat.view(batch_size, node_num, self.embedding_dimension)

        q_input = self.community_prototypes.unsqueeze(0).expand(batch_size, -1, -1)
        q = self.q_proj(q_input).view(batch_size, self.cluster_number, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(refined_node_features).view(batch_size, node_num, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(refined_node_features).view(batch_size, node_num, self.num_heads, self.head_dim).transpose(1, 2)

        attn_scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)
        dice_expanded = self.dice_prior.T.unsqueeze(0).unsqueeze(0)
        biased_attn_scores = attn_scores * dice_expanded
        attn_weights = entmax15(biased_attn_scores, dim=-1)
        soft_assignment = attn_weights.mean(dim=1).transpose(1, 2)
        hard_assignment = soft_assignment.argmax(dim=-1)
        hard_membership = F.one_hot(
            hard_assignment, num_classes=self.cluster_number
        ).to(dtype=refined_node_features.dtype)

        cross_attn_output = torch.matmul(attn_weights, v)
        cross_attn_output = cross_attn_output.transpose(1, 2).contiguous().view(batch_size, self.cluster_number,
                                                                                self.embedding_dimension)
        community_features = self.norm1(q_input + self.dropout1(cross_attn_output))

        cluster_sizes = hard_membership.sum(dim=1)
        roi_cluster_sizes = torch.gather(cluster_sizes, 1, hard_assignment)
        if ec is not None:
            ec = torch.clamp(ec, min=0.0)
            ec = ec / (ec.sum(dim=-1, keepdim=True) + 1e-8)
            same_cluster_mask = torch.bmm(
                hard_membership, hard_membership.transpose(1, 2)
            )
            intra_update = torch.bmm(
                ec * same_cluster_mask, refined_node_features
            )
        else:
            intra_update = refined_node_features

        updated_candidate = self.intra_norm(
            refined_node_features + self.intra_dropout(intra_update)
        )
        updated_roi_features = torch.where(
            (roi_cluster_sizes > 1).unsqueeze(-1),
            updated_candidate,
            refined_node_features,
        )

        community_feature_sums = torch.einsum(
            'bnk,bnd->bkd', hard_membership, updated_roi_features
        )
        refined_community_features_v2 = (
            community_feature_sums / cluster_sizes.unsqueeze(-1).clamp_min(1.0)
        )

        community_features = self.norm_intra_fuse(
            community_features + refined_community_features_v2
        )

        if ec is not None:
            inter_ec_sums = torch.einsum(
                'bnk,bnm,bml->bkl', hard_membership, ec, hard_membership
            )
            inter_ec_counts = (
                cluster_sizes.unsqueeze(2) * cluster_sizes.unsqueeze(1)
            )
            inter_ec = inter_ec_sums / inter_ec_counts.clamp_min(1.0)

            # Optional: row-normalize inter_ec (so each community's outgoing sums to 1)
            inter_ec = inter_ec / (inter_ec.sum(dim=-1, keepdim=True) + 1e-8)

            # Use inter_ec to refine community features via directed aggregation
            # community_features: (B, K, D)
            refined_by_inter = torch.bmm(inter_ec, community_features)  # (B, K, D)
            community_features = community_features + self.inter_dropout(refined_by_inter)
            community_features = self.norm_inter_fuse(community_features)

        # --- 5. Refine Community Representations (community-to-community interaction) ---
        self_attn_output, community_interaction = self.self_attn(
            community_features, community_features, community_features
        )
        community_features = self.norm2(community_features + self.dropout2(self_attn_output))

        ffn_output = self.ffn(community_features)
        refined_community_features = self.norm3(community_features + self.dropout3(ffn_output))

        return refined_community_features, soft_assignment, community_interaction
