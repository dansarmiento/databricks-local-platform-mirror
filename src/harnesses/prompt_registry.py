"""MLflow 3 Prompt Registry harness implementing L0 PromptRegistryProtocol."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Literal

from mlflow.entities.model_registry.prompt_version import PromptVersion
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from src.contracts.platform import PlatformConfig
from src.contracts.protocols import PromptRegistryProtocol

__all__ = [
    "AliasTransitionReceipt",
    "MlflowPromptRegistryHarness",
    "PromptRegistryError",
    "PromptRollbackUnavailableError",
    "PromptVersionRecord",
]


class PromptRegistryError(RuntimeError):
    """Raised when an MLflow Prompt Registry operation fails."""


class PromptRollbackUnavailableError(PromptRegistryError):
    """Raised when an alias rollback cannot resolve a valid prior prompt version."""


class PromptVersionRecord(BaseModel):
    """Immutable metadata record for a registered MLflow Prompt version."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    name: str = Field(min_length=1)
    version: int = Field(ge=1)
    template: str
    commit_message: str | None = None
    tags: dict[str, str] = Field(default_factory=dict)
    aliases: tuple[str, ...] = ()
    created_at_utc: datetime

    @field_validator("created_at_utc")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "created_at_utc must be timezone-aware UTC."
            raise ValueError(msg)
        return value

    @property
    def uri(self) -> str:
        """Canonical MLflow prompt version URI."""
        return f"prompts:/{self.name}/{self.version}"


class AliasTransitionReceipt(BaseModel):
    """Immutable audit receipt for a prompt alias promote or rollback transition."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    schema_version: Literal["1.0.0"] = "1.0.0"
    name: str = Field(min_length=1)
    alias: str = Field(min_length=1)
    action: Literal["promote", "rollback"]
    previous_version: int | None = Field(default=None, ge=1)
    target_version: int = Field(ge=1)
    verified_version: int = Field(ge=1)
    verified_template: str
    transitioned_at_utc: datetime

    @field_validator("transitioned_at_utc")
    @classmethod
    def _validate_utc_datetime(cls, value: datetime) -> datetime:
        if value.tzinfo is None or value.utcoffset() != timedelta(0):
            msg = "transitioned_at_utc must be timezone-aware UTC."
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def _validate_verified_version(self) -> AliasTransitionReceipt:
        if self.verified_version != self.target_version:
            msg = (
                f"Alias readback mismatch: expected version {self.target_version}, "
                f"verified {self.verified_version}."
            )
            raise ValueError(msg)
        if self.action == "rollback":
            if self.previous_version is None:
                msg = "Rollback receipt requires a non-null previous_version."
                raise ValueError(msg)
            if self.target_version >= self.previous_version:
                msg = (
                    f"Rollback target_version {self.target_version} must be strictly less than "
                    f"previous_version {self.previous_version}."
                )
                raise ValueError(msg)
        return self

    @property
    def alias_uri(self) -> str:
        """Canonical MLflow prompt alias URI."""
        return f"prompts:/{self.name}@{self.alias}"

    @property
    def target_uri(self) -> str:
        """Canonical MLflow prompt target version URI."""
        return f"prompts:/{self.name}/{self.target_version}"


def _require_non_empty(value: str, *, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        msg = f"{field_name} must be a non-empty string."
        raise PromptRegistryError(msg)
    return stripped


def _extract_template_text(prompt_version: PromptVersion) -> str:
    raw_template = prompt_version.template
    if isinstance(raw_template, str):
        return raw_template
    return json.dumps(raw_template, ensure_ascii=True, default=str)


def _to_version_record(prompt_version: PromptVersion) -> PromptVersionRecord:
    ts_ms = prompt_version.creation_timestamp
    created_at_utc = (
        datetime.fromtimestamp(ts_ms / 1000.0, tz=UTC)
        if isinstance(ts_ms, (int, float)) and ts_ms > 0
        else datetime.now(tz=UTC)
    )
    raw_tags = prompt_version.tags or {}
    tags = {str(k): str(v) for k, v in raw_tags.items()}
    raw_aliases = prompt_version.aliases or ()
    aliases = tuple(sorted(str(alias) for alias in raw_aliases))
    return PromptVersionRecord(
        name=str(prompt_version.name),
        version=int(prompt_version.version),
        template=_extract_template_text(prompt_version),
        commit_message=(
            str(prompt_version.commit_message)
            if prompt_version.commit_message is not None
            else None
        ),
        tags=tags,
        aliases=aliases,
        created_at_utc=created_at_utc,
    )


class MlflowPromptRegistryHarness(PromptRegistryProtocol):
    """Isolated per-instance MLflow 3 Prompt Registry harness (no global URI mutation)."""

    def __init__(
        self,
        *,
        tracking_uri: str | None = None,
        registry_uri: str | None = None,
        config: PlatformConfig | None = None,
        client: MlflowClient | None = None,
    ) -> None:
        if client is not None:
            self._client = client
            self._tracking_uri = tracking_uri or client.tracking_uri
            self._registry_uri = registry_uri or self._tracking_uri
        else:
            default_uri = (
                config.mlflow_tracking_uri
                if config is not None
                else PlatformConfig().mlflow_tracking_uri
            )
            self._tracking_uri = tracking_uri or default_uri
            self._registry_uri = registry_uri or self._tracking_uri
            self._client = MlflowClient(
                tracking_uri=self._tracking_uri,
                registry_uri=self._registry_uri,
            )

    @property
    def tracking_uri(self) -> str:
        """Tracking URI bound to this isolated MlflowClient instance."""
        return self._tracking_uri

    @property
    def registry_uri(self) -> str:
        """Registry URI bound to this isolated MlflowClient instance."""
        return self._registry_uri

    @property
    def client(self) -> MlflowClient:
        """Isolated MlflowClient instance owned by this harness."""
        return self._client

    def register_prompt(
        self,
        *,
        name: str,
        template: str,
        tags: Mapping[str, str] | None = None,
        commit_message: str | None = None,
    ) -> str:
        """Register a new immutable prompt version and return canonical prompts:/<name>/<ver>."""
        prompt_name = _require_non_empty(name, field_name="name")
        if not template:
            msg = "template must be a non-empty string."
            raise PromptRegistryError(msg)

        normalized_tags = {str(k): str(v) for k, v in tags.items()} if tags is not None else None
        try:
            created = self._client.register_prompt(
                name=prompt_name,
                template=template,
                commit_message=commit_message,
                tags=normalized_tags,
            )
        except MlflowException as exc:
            msg = f"Failed to register prompt {prompt_name!r}: {exc}"
            raise PromptRegistryError(msg) from exc

        return f"prompts:/{created.name}/{int(created.version)}"

    def load_prompt(self, *, name: str, alias: str = "production") -> str:
        """Load the prompt template for an alias with cache bypass (cache_ttl_seconds=0)."""
        prompt_name = _require_non_empty(name, field_name="name")
        alias_name = _require_non_empty(alias, field_name="alias")
        loaded = self._load_alias_prompt(name=prompt_name, alias=alias_name)
        return _extract_template_text(loaded)

    def promote_alias(
        self,
        *,
        name: str,
        alias: str,
        version: int,
    ) -> AliasTransitionReceipt:
        """Point an alias at an existing prompt version and verify via uncached readback."""
        prompt_name = _require_non_empty(name, field_name="name")
        alias_name = _require_non_empty(alias, field_name="alias")
        if version < 1:
            msg = f"version must be >= 1, got {version}."
            raise PromptRegistryError(msg)

        # Ensure the target version exists before mutating the alias.
        _ = self.get_prompt_version(name=prompt_name, version=version)

        previous_prompt = self._load_alias_prompt_or_none(name=prompt_name, alias=alias_name)
        previous_version = int(previous_prompt.version) if previous_prompt is not None else None

        try:
            self._client.set_prompt_alias(name=prompt_name, alias=alias_name, version=version)
        except MlflowException as exc:
            msg = f"Failed to promote alias {alias_name!r} of {prompt_name!r} to v{version}: {exc}"
            raise PromptRegistryError(msg) from exc

        verified = self._load_alias_prompt(name=prompt_name, alias=alias_name)
        verified_version = int(verified.version)
        if verified_version != version:
            msg = (
                f"Uncached alias readback for {prompt_name}@{alias_name} returned "
                f"v{verified_version}, expected v{version}."
            )
            raise PromptRegistryError(msg)

        return AliasTransitionReceipt(
            name=prompt_name,
            alias=alias_name,
            action="promote",
            previous_version=previous_version,
            target_version=version,
            verified_version=verified_version,
            verified_template=_extract_template_text(verified),
            transitioned_at_utc=datetime.now(tz=UTC),
        )

    def rollback_alias(
        self,
        *,
        name: str,
        alias: str = "production",
        target_version: int | None = None,
    ) -> AliasTransitionReceipt:
        """Roll back an alias to an explicit version or the deterministic highest prior version."""
        prompt_name = _require_non_empty(name, field_name="name")
        alias_name = _require_non_empty(alias, field_name="alias")

        current_prompt = self._load_alias_prompt_or_none(name=prompt_name, alias=alias_name)
        if current_prompt is None:
            msg = (
                f"Alias {alias_name!r} is not assigned on prompt {prompt_name!r}; "
                "cannot roll back an unset alias."
            )
            raise PromptRollbackUnavailableError(msg)
        previous_version = int(current_prompt.version)

        if target_version is not None:
            if isinstance(target_version, bool) or target_version < 1:
                msg = f"Rollback target_version must be >= 1, got {target_version}."
                raise PromptRollbackUnavailableError(msg)
            if target_version >= previous_version:
                msg = (
                    f"Rollback target_version v{target_version} must be strictly less than "
                    f"current alias version v{previous_version} for prompt {prompt_name!r} "
                    f"alias {alias_name!r}."
                )
                raise PromptRollbackUnavailableError(msg)
            try:
                _ = self.get_prompt_version(name=prompt_name, version=target_version)
            except PromptRegistryError as exc:
                msg = (
                    f"Rollback target version v{target_version} is unavailable for "
                    f"prompt {prompt_name!r}."
                )
                raise PromptRollbackUnavailableError(msg) from exc
            resolved_target = target_version
        else:
            all_versions = self._search_all_prompt_versions(name=prompt_name)
            prior_versions = [
                int(item.version) for item in all_versions if int(item.version) < previous_version
            ]
            if not prior_versions:
                msg = (
                    f"No prior version exists below v{previous_version} for prompt "
                    f"{prompt_name!r} alias {alias_name!r}."
                )
                raise PromptRollbackUnavailableError(msg)
            resolved_target = max(prior_versions)

        try:
            self._client.set_prompt_alias(
                name=prompt_name,
                alias=alias_name,
                version=resolved_target,
            )
        except MlflowException as exc:
            msg = (
                f"Failed to roll back alias {alias_name!r} of {prompt_name!r} to "
                f"v{resolved_target}: {exc}"
            )
            raise PromptRegistryError(msg) from exc

        verified = self._load_alias_prompt(name=prompt_name, alias=alias_name)
        verified_version = int(verified.version)
        if verified_version != resolved_target:
            msg = (
                f"Uncached rollback readback for {prompt_name}@{alias_name} returned "
                f"v{verified_version}, expected v{resolved_target}."
            )
            raise PromptRegistryError(msg)

        return AliasTransitionReceipt(
            name=prompt_name,
            alias=alias_name,
            action="rollback",
            previous_version=previous_version,
            target_version=resolved_target,
            verified_version=verified_version,
            verified_template=_extract_template_text(verified),
            transitioned_at_utc=datetime.now(tz=UTC),
        )

    def get_prompt_version(self, *, name: str, version: int) -> PromptVersionRecord:
        """Fetch an immutable record for a specific prompt version."""
        prompt_name = _require_non_empty(name, field_name="name")
        if version < 1:
            msg = f"version must be >= 1, got {version}."
            raise PromptRegistryError(msg)

        try:
            prompt_version = self._client.get_prompt_version(name=prompt_name, version=version)
        except MlflowException as exc:
            msg = f"Prompt version {prompt_name!r} v{version} not found: {exc}"
            raise PromptRegistryError(msg) from exc

        if prompt_version is None:
            msg = f"Prompt version {prompt_name!r} v{version} not found."
            raise PromptRegistryError(msg)
        return _to_version_record(prompt_version)

    def list_versions(self, *, name: str) -> list[PromptVersionRecord]:
        """List all registered versions for a prompt in ascending version order."""
        prompt_name = _require_non_empty(name, field_name="name")
        raw_versions = self._search_all_prompt_versions(name=prompt_name)
        records: list[PromptVersionRecord] = []
        for item in raw_versions:
            version_num = int(item.version)
            # Enrich via get_prompt_version so aliases are populated on SQLite/Postgres stores.
            try:
                detailed = self._client.get_prompt_version(name=prompt_name, version=version_num)
            except MlflowException:
                detailed = None
            records.append(_to_version_record(detailed if detailed is not None else item))
        records.sort(key=lambda rec: rec.version)
        return records

    def delete_alias(self, *, name: str, alias: str) -> None:
        """Delete an alias from a registered prompt."""
        prompt_name = _require_non_empty(name, field_name="name")
        alias_name = _require_non_empty(alias, field_name="alias")
        try:
            self._client.delete_prompt_alias(name=prompt_name, alias=alias_name)
        except MlflowException as exc:
            msg = f"Failed to delete alias {alias_name!r} on prompt {prompt_name!r}: {exc}"
            raise PromptRegistryError(msg) from exc

    def delete_prompt(self, *, name: str) -> None:
        """Delete a registered prompt and all of its versions."""
        prompt_name = _require_non_empty(name, field_name="name")
        try:
            self._client.delete_prompt(name=prompt_name)
        except MlflowException as exc:
            msg = f"Failed to delete prompt {prompt_name!r}: {exc}"
            raise PromptRegistryError(msg) from exc

    def _load_alias_prompt(self, *, name: str, alias: str) -> PromptVersion:
        prompt_uri = f"prompts:/{name}@{alias}"
        try:
            loaded = self._client.load_prompt(prompt_uri, cache_ttl_seconds=0)
        except MlflowException as exc:
            msg = f"Failed to load prompt {prompt_uri!r}: {exc}"
            raise PromptRegistryError(msg) from exc

        if loaded is None:
            msg = f"Prompt {prompt_uri!r} was not found."
            raise PromptRegistryError(msg)
        return loaded

    def _load_alias_prompt_or_none(self, *, name: str, alias: str) -> PromptVersion | None:
        prompt_uri = f"prompts:/{name}@{alias}"
        try:
            return self._client.load_prompt(
                prompt_uri,
                allow_missing=True,
                cache_ttl_seconds=0,
            )
        except MlflowException:
            return None

    def _search_all_prompt_versions(self, *, name: str) -> list[PromptVersion]:
        collected: list[PromptVersion] = []
        page_token: str | None = None
        while True:
            try:
                page = self._client.search_prompt_versions(name=name, page_token=page_token)
            except MlflowException as exc:
                if exc.error_code in {"RESOURCE_DOES_NOT_EXIST", "NOT_FOUND"}:
                    return []
                msg = f"Failed to search versions for prompt {name!r}: {exc}"
                raise PromptRegistryError(msg) from exc
            collected.extend(page)
            next_token = getattr(page, "token", None)
            if not next_token:
                break
            page_token = str(next_token)
        return collected
