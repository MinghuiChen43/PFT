
import flwr as fl
from flwr.server.strategy import FedAvg, Strategy
from omegaconf import DictConfig
from loguru import logger

from typing import Tuple, Dict


class CustomFedAvg(FedAvg):
    def __init__(self, cfg: DictConfig, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cfg = cfg
        # Initialize any custom components from CoordTrainer if needed

    def aggregate_fit(
        self, rnd: int, results, failures
    ):
        """
        Override aggregate_fit to implement custom aggregation logic.
        """
        logger.info(f"Aggregating fit results for round {rnd}.")
        # Custom aggregation logic can be added here
        aggregated_parameters = super().aggregate_fit(rnd, results, failures)
        # Example: Modify aggregated_parameters if needed
        return aggregated_parameters


class SCAFFOLDStrategy(fl.server.strategy.Strategy):
    def __init__(self, cfg: DictConfig, **kwargs):
        super().__init__(**kwargs)
        self.cfg = cfg
        # Initialize any necessary state

    def initialize_parameters(self, client_manager):
        # Initialize global parameters
        pass

    def aggregate_fit(
        self, rnd: int, results, failures
    ) -> fl.common.NDArrays:
        # Implement SCAFFOLD aggregation logic
        # Access client-specific control variates from `results`
        aggregated_parameters = ...  # Custom aggregation
        return aggregated_parameters

    def aggregate_evaluate(
        self, rnd: int, results, failures
    ) -> Tuple[float, Dict[str, fl.common.Scalar]]:
        # Implement evaluation aggregation logic if needed
        return super().aggregate_evaluate(rnd, results, failures)
