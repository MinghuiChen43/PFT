# main.py

import os
import hydra
from omegaconf import DictConfig
from loguru import logger

import flwr as fl

from pft.trainer.flwr_client import Client, FlowerClient  # Ensure client.py defines FlowerClient
from pft.trainer.flwr_coordinator import CustomFedAvg  # If using a custom strategy
# If using built-in FedAvg, no need to import CustomFedAvg
# main.py


@hydra.main(version_base=None, config_path="configs", config_name="default")
def main(cfg: DictConfig) -> None:
    """
    Entry point for running Flower server or client based on configuration.
    """

    mode = cfg.mode  # 'server' or 'client'

    if mode == "server":
        # Define Flower strategy
        if cfg.fed.strategy == "custom_fedavg":
            strategy = CustomFedAvg(
                cfg=cfg,
                fraction_fit=cfg.fed.fraction_fit,
                fraction_evaluate=cfg.fed.fraction_evaluate,
                min_fit_clients=cfg.fed.min_fit_clients,
                min_evaluate_clients=cfg.fed.min_evaluate_clients,
                min_available_clients=cfg.fed.min_available_clients,
            )
        else:
            strategy = fl.server.strategy.FedAvg(
                fraction_fit=cfg.fed.fraction_fit,
                fraction_evaluate=cfg.fed.fraction_evaluate,
                min_fit_clients=cfg.fed.min_fit_clients,
                min_evaluate_clients=cfg.fed.min_evaluate_clients,
                min_available_clients=cfg.fed.min_available_clients,
            )

        # Start Flower server
        logger.info(f"Starting Flower server at {cfg.server.address} with {cfg.fed.comm_rounds} rounds.")
        fl.server.start_server(
            server_address=cfg.server.address,  # e.g., "0.0.0.0:8080"
            config=fl.server.ServerConfig(num_rounds=cfg.fed.comm_rounds),
            strategy=strategy,
        )
    
    elif mode == "client":
        # Assign a unique client ID, possibly from environment variables or command-line args
        client_id = int(os.environ.get("FLOR_CLIENT_ID", "0"))  # Default to 0 if not set

        # Initialize your existing Client class
        client = Client(cfg, idx=client_id)

        # Wrap Client class into Flower's client interface
        fl_client = FlowerClient(client)

        # Start Flower client using the updated start_client function
        logger.info(f"Client {client_id}: Starting Flower client.")
        fl.client.start_client(server_address=cfg.server.address, client=fl_client)
        logger.info(f"Client {client_id}: Flower client has stopped.")
    
    else:
        raise ValueError("Mode must be 'server' or 'client'.")

if __name__ == "__main__":
    main()
