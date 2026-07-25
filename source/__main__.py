# import wandb
# import hydra
# from omegaconf import DictConfig, open_dict
# from .dataset import dataset_factory
# from .models import model_factory
# from .components import lr_scheduler_factory, optimizers_factory, logger_factory
# from .training import training_factory
# from datetime import datetime
# import time
# import numpy as np
# import random
# import torch


# def model_training(cfg: DictConfig):
#     with open_dict(cfg):
#         cfg.unique_id = datetime.now().strftime("%m-%d-%H-%M-%S")

#     dataloaders = dataset_factory(cfg)
#     logger = logger_factory(cfg)
#     model = model_factory(cfg)
#     optimizers = optimizers_factory(
#         model=model, optimizer_configs=cfg.optimizer)
#     lr_schedulers = lr_scheduler_factory(lr_configs=cfg.optimizer,
#                                          cfg=cfg)
#     training = training_factory(cfg, model, optimizers,
#                                 lr_schedulers, dataloaders, logger)
#     t_acc, t_auc, t_sen, t_spec = training.train()
#     return t_acc, t_auc, t_sen, t_spec


# @hydra.main(version_base=None, config_path="conf", config_name="config")
# def main(cfg: DictConfig):
#     group_name = f"{cfg.dataset.name}_{cfg.model.name}_{cfg.datasz.percentage}_{cfg.preprocess.name}"
#     acc_list = []
#     auc_list = []
#     sen_list = []
#     spec_list = []

#     base_seed = 42
#     seeds = [base_seed + i * 1000 for i in range(cfg.repeat_time)]

#     for seed in seeds:
#         run = wandb.init(project=cfg.model.project, group=f"{group_name}", name=f"{group_name}-seed{seed}",
#                          reinit=True, tags=[f"{cfg.dataset.name}"])
#         random.seed(seed)
#         np.random.seed(seed)
#         torch.manual_seed(seed)
#         t_acc, t_auc, t_sen, t_spec = model_training(cfg)
#         acc_list.append(t_acc)
#         auc_list.append(t_auc)
#         sen_list.append(t_sen)
#         spec_list.append(t_spec)
#         run.finish()

#     print("test acc mean:{}  std: {}".format(np.mean(acc_list), np.std(acc_list)))
#     print("test auc mean:{}  std: {}".format(np.mean(auc_list), np.std(auc_list)))
#     print("test sensitivity mean:{}  std: {}".format(np.mean(sen_list), np.std(sen_list)))
#     print("test specficity mean:{}  std: {}".format(np.mean(spec_list), np.std(spec_list)))


# if __name__ == '__main__':
#     tic = time.time()
#     TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
#     main()
#     # Running time: end⏰
#     toc = time.time()
#     print("⏰Time:", (toc - tic), "second \n", (toc - tic) / 3600, "hour")

import hydra
from omegaconf import DictConfig, open_dict
from .dataset import dataset_factory
from .models import model_factory
from .components import lr_scheduler_factory, optimizers_factory, logger_factory
from .training import training_factory
from datetime import datetime
import time
import numpy as np
import random
import torch
import logging


def model_training(cfg: DictConfig):
    with open_dict(cfg):
        cfg.unique_id = datetime.now().strftime("%m-%d-%H-%M-%S")

    dataloaders = dataset_factory(cfg)
    logger = logger_factory(cfg)
    model = model_factory(cfg)
    optimizers = optimizers_factory(
        model=model, optimizer_configs=cfg.optimizer)
    lr_schedulers = lr_scheduler_factory(lr_configs=cfg.optimizer,
                                         cfg=cfg)
    training = training_factory(cfg, model, optimizers,
                                lr_schedulers, dataloaders, logger)
    t_acc, t_auc, t_sen, t_spec = training.train()
    return t_acc, t_auc, t_sen, t_spec


@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig):
    group_name = f"{cfg.dataset.name}_{cfg.model.name}_{cfg.datasz.percentage}_{cfg.preprocess.name}"
    acc_list = []
    auc_list = []
    sen_list = []
    spec_list = []

    base_seed = 42
    seeds = [base_seed + i * 1000 for i in range(cfg.repeat_time)]

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        handlers=[
            logging.FileHandler(f"{group_name}.log"),
            logging.StreamHandler()
        ]
    )
    logger = logging.getLogger(__name__)
    
    logger.info(f"🚀 Starting experiment: {group_name}")
    logger.info(f"🔁 Repeat times: {cfg.repeat_time}, Seeds: {seeds}")

    for idx, seed in enumerate(seeds, 1):
        logger.info(f"\n{'='*60}")
        logger.info(f"▶️ Run {idx}/{cfg.repeat_time} | Seed: {seed}")
        logger.info(f"{'='*60}")
        
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        
        t_acc, t_auc, t_sen, t_spec = model_training(cfg)
        
        acc_list.append(t_acc)
        auc_list.append(t_auc)
        sen_list.append(t_sen)
        spec_list.append(t_spec)
        
        logger.info(f"✅ Run {idx} completed:")
        logger.info(f"   Acc: {t_acc:.4f} | AUC: {t_auc:.4f} | Sen: {t_sen:.4f} | Spec: {t_spec:.4f}")

    print("\n" + "="*60)
    print("📊 FINAL RESULTS (across all runs)")
    print("="*60)
    print(f"Test Acc     → mean: {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}")
    print(f"Test AUC     → mean: {np.mean(auc_list):.4f} ± {np.std(auc_list):.4f}")
    print(f"Test Sens    → mean: {np.mean(sen_list):.4f} ± {np.std(sen_list):.4f}")
    print(f"Test Spec    → mean: {np.mean(spec_list):.4f} ± {np.std(spec_list):.4f}")
    print("="*60)
    
    results_path = f"{group_name}_results.txt"
    with open(results_path, "w") as f:
        f.write(f"Experiment: {group_name}\n")
        f.write(f"Seeds: {seeds}\n\n")
        f.write(f"Acc: {acc_list}\n")
        f.write(f"AUC: {auc_list}\n")
        f.write(f"Sen: {sen_list}\n")
        f.write(f"Spec: {spec_list}\n\n")
        f.write(f"Mean ± Std:\n")
        f.write(f"Acc: {np.mean(acc_list):.4f} ± {np.std(acc_list):.4f}\n")
        f.write(f"AUC: {np.mean(auc_list):.4f} ± {np.std(auc_list):.4f}\n")
        f.write(f"Sen: {np.mean(sen_list):.4f} ± {np.std(sen_list):.4f}\n")
        f.write(f"Spec: {np.mean(spec_list):.4f} ± {np.std(spec_list):.4f}\n")
    logger.info(f"💾 Results saved to {results_path}")


if __name__ == '__main__':
    tic = time.time()
    TIMESTAMP = "{0:%Y-%m-%dT%H-%M-%S/}".format(datetime.now())
    main()
    toc = time.time()
    elapsed = toc - tic
    print(f"\n⏰ Total Running Time: {elapsed:.2f} seconds ({elapsed/3600:.2f} hours)")
