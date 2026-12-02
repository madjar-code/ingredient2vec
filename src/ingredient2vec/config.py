from pathlib import Path
from typing import Literal

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
)
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)


class TrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dim: int = Field(ge=1)
    weighting: Literal["count", "inverse_length"]
    x_max: float = Field(gt=0)
    epochs: int = Field(ge=1)
    seed: int


class DataConfig(BaseModel):
    """Where the data lives and how it is prepared."""

    model_config = ConfigDict(extra="forbid")

    raw_dir: Path
    processed_dir: Path
    min_count: int = Field(ge=1)
    seed: int

    @field_serializer("raw_dir", "processed_dir")
    def path_as_posix(self, path: Path) -> str:
        return path.as_posix()


class Config(BaseSettings):
    """All settings. Environment variables (I2V_TRAIN__DIM=50) override the YAML file."""

    model_config = SettingsConfigDict(
        env_prefix="I2V_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    train: TrainConfig
    data: DataConfig
    runs_dir: Path

    @field_serializer("runs_dir")
    def path_as_posix(self, path: Path) -> str:
        return path.as_posix()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # Earlier sources win: environment variables first, then the values from the file
        return env_settings, init_settings


def load_config(path: Path) -> Config:
    """Read a YAML config; a missing key, an unknown key or a bad value raises an error."""
    text = path.read_text(encoding="utf-8")
    values = yaml.safe_load(text)
    return Config(**values)
