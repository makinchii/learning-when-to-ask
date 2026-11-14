from gymnasium.envs.registration import register

from .env import DRIVE, REQUESTS, BlindTurnEnv

register(id="BlindTurn-v0", entry_point="lwta.env:BlindTurnEnv")

__all__ = ["BlindTurnEnv", "DRIVE", "REQUESTS"]
