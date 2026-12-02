from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class ServiceSettings(BaseSettings):
    """Where the model to serve lives. There is no default: the model must be chosen explicitly."""

    model_config = SettingsConfigDict(env_prefix="I2V_")
    model_dir: Path
