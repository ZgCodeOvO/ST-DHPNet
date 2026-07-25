import torch
import torch.nn as nn
from omegaconf import DictConfig
import math
import torch.nn.functional as F
from .components.attention import LSRATransformerEncoder
from .components.OriginalAttention import Original_LSRATransformerEncoder
from .components.clustering import PriorGuidedClustering
from .utils import calculate_shortest_path_distances, get_dice
from .components.Spikelayer import LIFAct
from torch.nn import TransformerEncoder, TransformerEncoderLayer



class AttentionLayer(nn.Module):
    def __init__(self, d_model, dim_hidden, n_heads, d_values=None):
        super(AttentionLayer, self).__init__()

        self.d_model = d_model
        self.dim_hidden = dim_hidden
        self.d_keys = d_keys = (dim_hidden // n_heads)
        self.query_projection = nn.Linear(d_model, dim_hidden)
        self.key_projection = nn.Linear(d_model, dim_hidden)
        self.value_projection = nn.Linear(d_model, dim_hidden)
        self.out_projection = nn.Linear(dim_hidden, dim_hidden)
        self.n_heads = n_heads

    def forward(self, queries, keys, values, attn_mask=None, tau=None, delta=None):
        batch_size = queries.size(0)
        H = self.n_heads

        queries = self.query_projection(queries).view(batch_size, -1, self.n_heads, self.d_keys).transpose(1, 2)
        keys = self.key_projection(keys).view(batch_size, -1, self.n_heads, self.d_keys).transpose(1, 2)
        values = self.value_projection(values).view(batch_size, -1, self.n_heads, self.d_keys).transpose(1, 2)

        # --- Time Patch Attention ---
        attn_raw = torch.matmul(queries, keys.transpose(-1, -2)) / math.sqrt(queries.size(-1))
        attn_weights = F.softmax(attn_raw, dim=-1)
        output = torch.matmul(attn_weights, values)

        out = output.transpose(1, 2).contiguous().view(batch_size, -1, self.dim_hidden)
        out = self.out_projection(out)
        return out, attn_weights

class LD(nn.Module):
    def __init__(self, kernel_size=25):
        super(LD, self).__init__()
        # Define a shared convolution layers for all channels
        self.conv = nn.Conv1d(1, 1, kernel_size=kernel_size, stride=1, padding=int(kernel_size // 2),
                              padding_mode='replicate', bias=True)
        # Define the parameters for Gaussian initialization
        kernel_size_half = kernel_size // 2
        sigma = 1.0  # 1 for variance
        weights = torch.zeros(1, 1, kernel_size)
        for i in range(kernel_size):
            weights[0, 0, i] = math.exp(-((i - kernel_size_half) / (2 * sigma)) ** 2)

        # Set the weights of the convolution layer
        self.conv.weight.data = F.softmax(weights, dim=-1)
        self.conv.bias.data.fill_(0.0)

    def forward(self, inp):
        # Permute the input tensor to match the expected shape for 1D convolution (B, N, T)
        # inp = inp.permute(0, 2, 1)
        # Split the input tensor into separate channels
        input_channels = torch.split(inp, 1, dim=1)

        # Apply convolution to each channel
        conv_outputs = [self.conv(input_channel) for input_channel in input_channels]

        # Concatenate the channel outputs
        out = torch.cat(conv_outputs, dim=1)
        # out = out.permute(0, 2, 1)
        return out


class STDHPNet(nn.Module):
    def __init__(self, cfg: DictConfig):
        super().__init__()

        num_nodes = cfg.dataset.node_sz
        node_feature_sz = cfg.dataset.node_feature_sz
        dim_hidden = cfg.model.dim_hidden
        num_heads = cfg.model.num_heads
        num_layers = cfg.model.num_layers
        dropout = cfg.model.dropout
        dim_feedforward = cfg.model.dim_feedforward
        num_clusters = cfg.model.num_communities
        encoder_hidden_dim = cfg.model.encoder_hidden_dim
        num_class = cfg.dataset.num_class
        dice_prior = get_dice(cfg.model.dice_path)

        self.LD = LD(kernel_size=25)

        self.embedding = nn.Linear(in_features=node_feature_sz, out_features=dim_hidden)

        self.time_embedding = nn.Linear(in_features=100, out_features=dim_hidden//2)

        self.stride_list = [2] 

        self.lifs = [LIFAct(step=stride) for stride in self.stride_list]

        self.trend = nn.Linear(100, dim_hidden)

        self.Time_Patch_attentions = nn.ModuleList(
            [
                AttentionLayer(
                    d_model=100//stride,
                    dim_hidden=dim_hidden,
                    n_heads=num_heads,
                )
                for stride in self.stride_list
            ]
        )

        linear_layers = [
            nn.Conv2d(
                in_channels=1,
                out_channels=1,
                kernel_size=(1, stride),
                stride=(1, stride),
                padding=0,
                padding_mode="circular",
                bias=False,
            )
            for stride in self.stride_list
        ]

        linear_layers_1 = [
            nn.Linear(in_features=100, out_features=dim_hidden)
            for stride in self.stride_list
        ]

        bn = [
            nn.BatchNorm2d(100//stride)
            for stride in self.stride_list
        ]
        self.time_values = nn.ModuleList(linear_layers)
        self.intra = nn.ModuleList(linear_layers_1)
        self.bn = nn.ModuleList(bn)

        self.lsra_layers = nn.ModuleList([
            LSRATransformerEncoder(d_model=dim_hidden, nhead=num_heads, dim_feedforward=dim_feedforward, dropout=dropout)
            for _ in range(num_layers)
        ])

        self.clustering_module = PriorGuidedClustering(
            cluster_number=num_clusters,
            embedding_dimension=dim_hidden,
            node_number=num_nodes,
            dice_prior=dice_prior,
            encoder_hidden_dimension=encoder_hidden_dim,
            num_heads=num_heads,
            dropout=dropout
        )

        self.classifier = nn.Sequential(
            nn.Linear(dim_hidden, 32),
            nn.LeakyReLU(),
            nn.Linear(32, num_class)
        )

    def forward(self, time_series, node_feature: torch.Tensor, ec: torch.Tensor):
        B, C, T = time_series.shape

        adj = (node_feature > 0).float()

        shp = calculate_shortest_path_distances(adj)

        node_embed = self.embedding(node_feature)
        time_embed = self.time_embedding(time_series)

        # time branch
        # seasonal-trend decompose
        x_trend = self.LD(time_series)
        x_season = time_series - x_trend
        x_trend = self.trend(x_trend)

        x_list_embed = []
        x_list_intra = []
        T_out = []

        # Spike
        # =======================================
        for stride, tc, lif, linear_intra, attention in zip(self.stride_list, self.time_values, self.lifs, self.intra, self.Time_Patch_attentions):
            x_copy = x_season.clone()
            time_series_1 = tc(x_copy.unsqueeze(1))
            time_series_1 = time_series_1.squeeze(1)
            x_out, _ = attention(time_series_1, time_series_1, time_series_1)
            x_list_embed.append(x_out)
        
            inter = []
            i = 0
            x_copy = x_copy.permute(2, 0, 1)
            for j in range(int(T / stride)):
                inter_patch = lif(x_copy[i:i + stride])
                i = i + stride
                for k in range(stride):
                    inter.append(inter_patch[k])
            inter = torch.stack(inter, dim=0)  #
            x_copy = inter.permute(1, 2, 0)
            x_copy = linear_intra(x_copy)
            x_list_intra.append(x_copy)
        
            T_out.append(x_out * x_copy + x_trend)
        # =======================================


        T_out = torch.stack(T_out, dim=0)
        T_out = torch.mean(T_out, dim=0)

        # Node-level Feature Learning (LSRA)
        node_interaction = None
        for lsra_layer in self.lsra_layers:
            node_embed, node_interaction, time_embed = lsra_layer(node_embed, time_embed, sph=shp)

        # add time branch
        node_embed = node_embed + T_out

        # Community-level Feature Learning
        community_features, assignment, community_interaction = self.clustering_module(node_embed, ec=ec)

        # Classification
        graph_representation = torch.mean(community_features, dim=1)
        output = self.classifier(graph_representation)

        return output, output, output, output
