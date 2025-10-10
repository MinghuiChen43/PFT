import os
import time
import hydra
from omegaconf import DictConfig, open_dict, OmegaConf

from pft.trainer.coord_trainer import CoordTrainer
from pft.utils.config_validator import validate_and_raise
from loguru import logger
from typing import Callable

from pft.callbacks.comet_logger import CometLogger
from pft.callbacks.fedsoup import FedSoup
from pft.callbacks.fednova import FedNova
from pft.callbacks.fedprox import FedProx
from pft.callbacks.ditto import Ditto
from pft.callbacks.scaffold import Scaffold
from pft.callbacks.moon import Moon
from pft.callbacks.fedrep import FedRep
from pft.callbacks.fedbabu import FedBABU
from pft.callbacks.per_fedavg import PerFedAvg
from pft.callbacks.local_superior_soup import LocalSuperiorSoup
from pft.callbacks.apfl import APFL
from pft.callbacks.fedbn import FedBN
from pft.callbacks.pfedme import pFedMe
from pft.callbacks.feddyn import FedDyn
from pft.callbacks.fedfomo import FedFomo
from pft.callbacks.fedrod import FedRod
from pft.callbacks.pgfed import PGFed
from pft.callbacks.ewc import EWC
from pft.callbacks.fedcbt import FedCBT
from pft.callbacks.fedst import FedST
from pft.callbacks.lpft import LPFT
from pft.callbacks.btft import BTFT
from pft.callbacks.fedselect import FedSelect


def algo_factory(cfg: DictConfig, algo_name: str) -> Callable:
    # Dictionary mapping algorithm names to their respective classes/functions
    algo_map = {
        "fedsoup": FedSoup,
        "fednova": FedNova,
        "fedprox": FedProx,
        "ditto": Ditto,
        "scaffold": Scaffold,
        "moon": Moon,
        "fedrep": FedRep,
        "fedbabu": FedBABU,
        "per_fedavg": PerFedAvg,
        "local_superior_soup": LocalSuperiorSoup,
        "apfl": APFL,
        "fedbn": FedBN,
        "feddyn": FedDyn,
        "fedfomo": FedFomo,
        "fedrod": FedRod,
        "pgfed": PGFed,
        "pfedme": pFedMe,
        "ewc": EWC,
        "fedcbt": FedCBT,
        "fedst": FedST,
        "lpft": LPFT,
        "btft": BTFT,
        "fedselect": FedSelect,
    }

    # Special cases for AMP (Automatic Mixed Precision) support
    if algo_name in {"scaffold", "pfedme"} and cfg.models.amp:
        raise ValueError(f"Current implementation of {algo_name} does not support AMP.")

    # Retrieve the algorithm class/function or raise an error if unsupported
    try:
        return algo_map[algo_name](cfg)
    except KeyError:
        raise ValueError(f"Not supported algorithm: {algo_name}")


@hydra.main(version_base=None, config_path="../configs", config_name="default")
def main(cfg: DictConfig) -> None:
    # Validate configuration
    validate_and_raise(cfg)

    # set up local logger configuration
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    save_dir = os.path.join(
        cfg.monitors.local_log_dir, cfg.recipes.name, cfg.datasets.name, timestamp
    )
    ckpt_dir = os.path.join(
        cfg.monitors.model_saving_dir,
        cfg.datasets.name,
        cfg.models.name,
        cfg.recipes.name,
    )

    # add save_dir attribute for model saving
    with open_dict(cfg):
        cfg.monitors.local_log_save_dir = save_dir

    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    if not os.path.exists(ckpt_dir):
        os.makedirs(ckpt_dir)

    log_path = os.path.join(save_dir, "output.log")
    logger.add(log_path, rotation="10MB")
    OmegaConf.save(config=cfg, f=os.path.join(save_dir, "config.yaml"))

    # set up online comet logger configuration
    if cfg.monitors.name == "default":
        monitor = CometLogger(cfg)
    else:
        raise ValueError("To be supported...")

    # set up algorithm configuration
    algorithms = []
    for algo_name in cfg.recipes.algorithms.callback_list:
        algorithms.append(algo_factory(cfg, algo_name))

    fed_trainer = CoordTrainer(cfg, algorithms=algorithms, monitor=monitor)
    if cfg.fed.mode == "GFL":
        fed_trainer.fed_fit()
    elif cfg.fed.mode == "PFT":
        fed_trainer.personalized_tuning()
        flag_path = os.path.join(
            save_dir, str(cfg.recipes.base_fed_algo + "_PFT")
        )
        with open(flag_path, "w") as fp:
            fp.write(str(cfg.recipes.base_fed_algo))
            fp.flush()
    elif cfg.fed.mode == "PFL":
        fed_trainer.fed_fit()
        fed_trainer.personalized_tuning()
        flag_path = os.path.join(
            save_dir, str(cfg.recipes.base_fed_algo + "_PFL")
        )
        with open(flag_path, "w") as fp:
            fp.write(str(cfg.recipes.base_fed_algo))
            fp.flush()
    else:
        raise ValueError("Not supported federated setting...")


if __name__ == "__main__":
    main()
