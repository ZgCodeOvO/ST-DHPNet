import numpy as np
import torch
from .preprocess import StandardScaler
# from preprocess import StandardScaler
from omegaconf import DictConfig, open_dict


def threshold_ec_sparsity(ec_matrix, sparsity=0.1):
    """
    Keep only the top (1 - sparsity) fraction of connections.
    Example: sparsity=0.9 → keep top 10% strongest connections.
    """
    ec_thresh = np.copy(ec_matrix)

    if ec_matrix.ndim == 2:
        # Single matrix [N, N]
        thresh_val = np.quantile(ec_matrix, sparsity)
        ec_thresh[ec_matrix < thresh_val] = 0.0
    elif ec_matrix.ndim == 3:
        # Batch [B, N, N]
        ec_thresh = np.zeros_like(ec_matrix)
        for b in range(ec_matrix.shape[0]):
            thresh_val = np.quantile(ec_matrix[b], sparsity)
            ec_thresh[b] = np.where(ec_matrix[b] < thresh_val, 0.0, ec_matrix[b])
    else:
        raise ValueError("Unsupported EC matrix shape")

    return ec_thresh

def load_abide_data(cfg: DictConfig):
    data = np.load(cfg.dataset.path, allow_pickle=True).item()
    # final_timeseries = data["timeseries"]
    # final_pearson = data["corr"]
    # labels = data["label"]
    # adj = data["omst"]
    # site = data['site']
    final_timeseries = data["timeseires"]
    final_pearson = data["corr"]
    labels = data["label"]
    # adj = data["pcorr"]
    adj = final_pearson
    site = data['site']
    # site = None
    data_ec = np.load(cfg.dataset.ec_path, allow_pickle=True)
    data_ec_thresh = threshold_ec_sparsity(data_ec, sparsity=0.9)
    scaler = StandardScaler(mean=np.mean(
        final_timeseries), std=np.std(final_timeseries))

    final_timeseries = scaler.transform(final_timeseries)

    final_timeseries, final_pearson, adj, labels, ec = [torch.from_numpy(
        data).float() for data in (final_timeseries, final_pearson, adj, labels, data_ec_thresh)]

    with open_dict(cfg):
        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]

    return final_timeseries, final_pearson, adj, labels.squeeze(), site, ec

def load_adni_data(cfg: DictConfig):
    data = np.load(cfg.dataset.path, allow_pickle=True).item()
    final_timeseries = data["timeseires"]
    final_pearson = data["corr"]
    labels = data["label"]
    # adj = data["pcorr"]
    adj = final_pearson
    # site = data['site']
    site = labels
    data_ec = np.load(cfg.dataset.ec_path, allow_pickle=True)
    data_ec_thresh = threshold_ec_sparsity(data_ec, sparsity=0.9)
    scaler = StandardScaler(mean=np.mean(
        final_timeseries), std=np.std(final_timeseries))

    final_timeseries = scaler.transform(final_timeseries)

    final_timeseries, final_pearson, adj, labels, ec = [torch.from_numpy(
        data).float() for data in (final_timeseries, final_pearson, adj, labels, data_ec_thresh)]

    with open_dict(cfg):
        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]

    return final_timeseries, final_pearson, adj, labels.squeeze(), site, ec

def load_mdd_1_data(cfg: DictConfig):
    data = np.load(cfg.dataset.path, allow_pickle=True).item()
    if "timeseries" in data:
        final_timeseries = data["timeseries"]
    elif "timeseires" in data:
        final_timeseries = data["timeseires"]
    else:
        raise KeyError("Expected 'timeseries' or 'timeseires' in data")
    final_pearson = data["corr"]
    labels = data["label"]
    # adj = data["pcorr"]
    adj = final_pearson
    # site = data['site']
    site = labels
    data_ec = np.load(cfg.dataset.ec_path, allow_pickle=True)
    data_ec_thresh = threshold_ec_sparsity(data_ec, sparsity=0.9)
    scaler = StandardScaler(mean=np.mean(
        final_timeseries), std=np.std(final_timeseries))

    final_timeseries = scaler.transform(final_timeseries)

    final_timeseries, final_pearson, adj, labels, ec = [torch.from_numpy(
        data).float() for data in (final_timeseries, final_pearson, adj, labels, data_ec_thresh)]

    with open_dict(cfg):
        cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]

    return final_timeseries, final_pearson, adj, labels.squeeze(), site, ec

# def load_abide_data_test():
#     data = np.load("ABIDE_1/abide.npy", allow_pickle=True).item()
#     final_timeseries = data["timeseires"]
#     final_pearson = data["corr"]
#     labels = data["label"]
#     adj = data["pcorr"]
#     site = data['site']
#
#     scaler = StandardScaler(mean=np.mean(
#         final_timeseries), std=np.std(final_timeseries))
#
#     final_timeseries = scaler.transform(final_timeseries)
#
#     final_timeseries, final_pearson, adj, labels = [torch.from_numpy(
#         data).float() for data in (final_timeseries, final_pearson, adj, labels)]
#
#     # with open_dict(cfg):
#     #     cfg.dataset.node_sz, cfg.dataset.node_feature_sz = final_pearson.shape[1:]
#
#     return final_timeseries, final_pearson, adj, labels.squeeze(), site
#
#
# final_timeseries, final_pearson, adj, labels, site = load_abide_data_test()

