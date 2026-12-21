"""Runtime paths and the validated, frozen configuration.

The configuration is read from one TOML file only (mode 0600); environment variables and dotenv
files are never consulted. An invalid configuration raises ConfigError (reason "invalid_config"):
the core stays up but refuses motion. No I/O happens at import time.

This is the published subset: the sections for the bridge link, the body, the battery, the
resource governor and the status page. The private project has more sections that follow the
same pattern.
"""

from __future__ import annotations

import logging
import os
import stat
import tomllib
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    TomlConfigSettingsSource,
)

SOCKET_PATH_LIMIT = 100  # bytes; sockaddr_un.sun_path is 104 on macOS, keep a margin
PORT_MIN = 47100
PORT_MAX = 47199
INVALID_CONFIG = "invalid_config"
# The one configuration file: <data root>/config/config.toml.
CONFIG_FILE_NAME = "config.toml"
_log = logging.getLogger("aibrain.config")


class ConfigError(Exception):
    """Configuration unusable. `reason` is the no-motion reason code."""

    reason: str = INVALID_CONFIG

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.reason = INVALID_CONFIG


def find_repo_root() -> Path | None:
    """The directory holding pyproject.toml above this package, or None when not in a checkout."""
    for parent in Path(__file__).resolve().parents:
        if (parent / "pyproject.toml").is_file():
            return parent
    return None


@dataclass(frozen=True)
class Paths:
    """Resolved runtime directories (none is inside the repository)."""

    root: Path
    config: Path
    data: Path
    state: Path
    run: Path
    secrets: Path
    logs: Path
    caches: Path
    repo_root: Path | None = field(default=None, repr=False, compare=False)

    @classmethod
    def resolve(
        cls,
        environ: Mapping[str, str] | None = None,
        repo_root: Path | None = None,
    ) -> Paths:
        """Resolve the runtime paths. ValueError when the data root is relative or lies
        inside the repository (repo_root is injectable for tests)."""
        env = os.environ if environ is None else environ
        repo = repo_root if repo_root is not None else find_repo_root()
        override = env.get("AIBRAIN_DATA_ROOT")
        if override:
            root = Path(override)
            if not root.is_absolute():
                raise ValueError("AIBRAIN_DATA_ROOT must be an absolute path")
            logs = root / "logs"
            caches = root / "caches"
        else:
            home = Path(env.get("HOME") or os.path.expanduser("~"))
            root = home / "Library" / "Application Support" / "Aibrain"
            logs = home / "Library" / "Logs" / "Aibrain"
            caches = home / "Library" / "Caches" / "Aibrain"
        if repo is not None and Path(os.path.realpath(root)).is_relative_to(
            Path(os.path.realpath(repo))
        ):
            raise ValueError("the data root must not lie inside the repository")
        return cls(
            repo_root=repo,
            root=root,
            config=root / "config",
            data=root / "data",
            state=root / "state",
            run=root / "run",
            secrets=root / "secrets",
            logs=logs,
            caches=caches,
        )

    @property
    def config_file(self) -> Path:
        """<data root>/config/config.toml: the one configuration file."""
        return self.config / CONFIG_FILE_NAME

    def resolve_file(self, value: str) -> Path:
        """A configured file path, always confined under the data root.

        ValueError for an absolute path, any ".." part, a real path (all symlinks followed)
        outside the real data root, or a real path inside the repository."""
        p = Path(value)
        if p.is_absolute() or ".." in p.parts:
            raise ValueError("configured file must be relative to the data root, without '..'")
        target = self.root / p
        real = Path(os.path.realpath(target))
        if not real.is_relative_to(Path(os.path.realpath(self.root))):
            raise ValueError("configured file resolves outside the data root")
        if self.repo_root is not None and real.is_relative_to(
            Path(os.path.realpath(self.repo_root))
        ):
            raise ValueError("configured file resolves inside the repository")
        return target

    def socket(self, name: str) -> Path:
        """UDS path run/<name>.sock; ValueError when it would not fit sockaddr_un."""
        if not name or "/" in name or name.startswith("."):
            raise ValueError("invalid socket name")
        path = self.run / (name + ".sock")
        if len(os.fsencode(path)) >= SOCKET_PATH_LIMIT:
            raise ValueError(f"socket path too long ({len(os.fsencode(path))} bytes)")
        return path


class _Section(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BridgeCfg(_Section):
    host: Literal["127.0.0.1"] = "127.0.0.1"
    port: int = Field(default=47178, ge=PORT_MIN, le=PORT_MAX)
    stop_token_file: str = "secrets/stop.token"  # noqa: S105 (a path, not a secret)


class BodyCfg(_Section):
    max_axis: float = Field(default=0.4, gt=0.0, le=1.0)  # cautious default cap
    max_burst_s: float = Field(default=1.5, gt=0.0, le=3.0)  # 3.0 hard cap
    refresh_hz: float = Field(default=15.0, ge=5.0, le=30.0)
    ttl_ms: int = Field(default=350, ge=100, le=1000)

    @model_validator(mode="after")
    def _ttl_covers_refresh(self) -> BodyCfg:
        if self.ttl_ms <= 1000.0 / self.refresh_hz:
            raise ValueError("ttl_ms must exceed the refresh period")
        return self


class BatteryCfg(_Section):
    warn_pct: int = Field(default=30, ge=1, le=100)
    dock_pct: int = Field(default=25, ge=1, le=100)
    hard_pct: int = Field(default=10, ge=1, le=100)
    dock_timeout_s: float = Field(default=120.0, gt=0.0, le=600.0)
    dock_retries: int = Field(default=3, ge=1, le=10)
    # the bridge sends BATTERY every ~10 s or on a percent change: three missed reports
    # plus margin before the reading counts as unknown; never below two missed reports (20 s)
    stale_after_s: float = Field(default=35.0, ge=20.0, le=300.0)
    # after motion this core commanded, a "docked and charging" reading counts only once one more
    # BATTERY report (every ~10 s) has had time to arrive: the live flag stayed true 6.7 s after
    # the robot left the contacts. 12 s = one period plus 2 s.
    dock_fresh_s: float = Field(default=12.0, ge=10.0, le=60.0)

    @model_validator(mode="after")
    def _ordered(self) -> BatteryCfg:
        if not self.warn_pct > self.dock_pct > self.hard_pct:
            raise ValueError("battery thresholds need warn_pct > dock_pct > hard_pct")
        return self


class GovernorCfg(_Section):
    # Available memory (free + inactive + speculative + purgeable) at or below each value is an
    # L1/L2/L3 signal. The defaults were set from measurements on the 8 GB machine this runs on,
    # with the local model and the voice loaded; another machine needs its own numbers.
    sample_s: float = Field(default=2.0, ge=0.5, le=60.0)
    l1_free_mb: int = Field(default=1600, ge=100, le=8192)
    l2_free_mb: int = Field(default=650, ge=100, le=8192)
    l3_free_mb: int = Field(default=600, ge=100, le=8192)
    # A free-memory signal releases only above its threshold + this margin (no self-flapping).
    free_release_margin_mb: int = Field(default=200, ge=0, le=4096)
    # a band latches (holds to threshold + margin) only after this long in it
    free_latch_s: float = Field(default=45.0, ge=0.0, le=600.0)
    # sawtooth guard: over-threshold pause, and the in-band share that also latches
    free_pause_mb: int = Field(default=10, ge=0, le=1024)
    free_duty_window_s: float = Field(default=180.0, gt=0.0, le=3600.0)
    free_duty_frac: float = Field(default=0.7, gt=0.0, le=1.0)
    # The governor's thresholds (core.governor.GovernorPolicy). The defaults ARE the policy's
    # defaults (a unit test pins them); GovernorPolicy.from_config reads every field by name.
    pageout_pages_per_min: float = Field(default=5000.0, gt=0.0, le=1e9)
    swapout_pages_per_min: float = Field(default=1000.0, gt=0.0, le=1e9)
    compressor_growth_mb: float = Field(default=600.0, gt=0.0, le=65536.0)
    compressor_window_s: float = Field(default=600.0, gt=0.0, le=86400.0)
    swap_growth_mb_per_h: float = Field(default=500.0, gt=0.0, le=1e6)
    swap_window_s: float = Field(default=3600.0, gt=0.0, le=86400.0)
    swap_min_span_s: float = Field(default=600.0, gt=0.0, le=86400.0)
    swap_settle_s: float = Field(default=900.0, ge=0.0, le=3600.0)  # skip the boot swap fill
    rate_window_s: float = Field(default=30.0, gt=0.0, le=3600.0)
    rate_min_span_s: float = Field(default=4.0, gt=0.0, le=3600.0)
    battery_lean_after_s: float = Field(default=600.0, gt=0.0, le=86400.0)
    up_after_s: float = Field(default=60.0, gt=0.0, le=3600.0)
    down_after_s: float = Field(default=120.0, gt=0.0, le=86400.0)
    announce_every_s: float = Field(default=3600.0, gt=0.0, le=86400.0)

    @model_validator(mode="after")
    def _ordered(self) -> GovernorCfg:
        if not self.l1_free_mb > self.l2_free_mb > self.l3_free_mb:
            raise ValueError("governor levels need l1_free_mb > l2_free_mb > l3_free_mb")
        if not self.free_latch_s < self.up_after_s:
            raise ValueError("governor free_latch_s must be under up_after_s (latch before a rise)")
        return self


class StatusCfg(_Section):
    port: int = Field(default=47192, ge=PORT_MIN, le=PORT_MAX)


class BrainConfig(BaseSettings):
    """All settings. TOML file only: environment and dotenv sources are disabled."""

    model_config: ClassVar[SettingsConfigDict] = SettingsConfigDict(frozen=True, extra="forbid")

    bridge: BridgeCfg = BridgeCfg()
    body: BodyCfg = BodyCfg()
    battery: BatteryCfg = BatteryCfg()
    governor: GovernorCfg = GovernorCfg()
    status: StatusCfg = StatusCfg()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        del env_settings, dotenv_settings, file_secret_settings
        sources: list[PydanticBaseSettingsSource] = [init_settings]
        if settings_cls.model_config.get("toml_file"):
            sources.append(TomlConfigSettingsSource(settings_cls))
        return tuple(sources)


def load_config(path: str | os.PathLike[str]) -> BrainConfig:
    """Load and validate the TOML file; ConfigError on any problem (reason invalid_config)."""
    p = Path(path)
    try:
        st = p.stat()
    except OSError as exc:
        raise ConfigError(f"config file unreadable: {exc.strerror}") from None
    if not stat.S_ISREG(st.st_mode):
        raise ConfigError("config path is not a regular file")
    if stat.S_IMODE(st.st_mode) != 0o600:
        raise ConfigError(f"config file mode must be 0600, found {stat.S_IMODE(st.st_mode):o}")
    try:
        with p.open("rb") as fh:
            raw = tomllib.load(fh)  # reject bad TOML with a precise error before pydantic-settings
    except (tomllib.TOMLDecodeError, OSError, UnicodeDecodeError) as exc:
        raise ConfigError(f"config is not valid TOML: {exc}") from None
    if not raw:  # an empty file is a truncated write, never "all defaults"
        raise ConfigError("config file is empty")
    for name, value in raw.items():  # `[battery]` with no keys is a write cut at a table boundary
        if isinstance(value, dict) and not value:
            raise ConfigError(f"config section [{name}] is empty (truncated write?)")
    loaded: type[BrainConfig] = type(
        "LoadedBrainConfig",
        (BrainConfig,),
        {"model_config": SettingsConfigDict(frozen=True, extra="forbid", toml_file=str(p))},
    )
    try:
        return loaded()
    except ValidationError as exc:
        raise ConfigError(f"invalid configuration: {_brief(exc)}") from None
    except (ValueError, TypeError, OSError) as exc:
        raise ConfigError(f"invalid configuration: {exc}") from None


def _brief(exc: ValidationError) -> str:
    parts: list[str] = []
    for err in exc.errors():
        loc: Any = ".".join(str(x) for x in err["loc"])
        parts.append("{}: {}".format(loc, err["msg"]))
    return "; ".join(parts)


def default_config(paths: Paths) -> BrainConfig:
    """Defaults. File settings stay relative exactly as load_config leaves them;
    consumers anchor them with Paths.resolve_file, so TOML and defaults behave alike."""
    del paths
    return BrainConfig()


def load_deployed_config(paths: Paths) -> BrainConfig:
    """The deployed configuration, Paths.config_file. A missing file gives the code defaults,
    logged as a warning; an unusable file raises ConfigError, as load_config does."""
    path = paths.config_file
    if not path.is_file():
        _log.warning("no %s in the data root config dir: running on code defaults", path.name)
        return default_config(paths)
    return load_config(path)
