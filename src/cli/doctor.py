"""L3 Platform Doctor CLI (`uv run python -m src.cli.doctor`) using Click and Rich."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

if __package__ in {None, ""}:
    _repo_root = str(Path(__file__).resolve().parents[2])
    if _repo_root not in sys.path:
        sys.path.insert(0, _repo_root)

from src.contracts.enums import ServiceStatus
from src.contracts.receipt import ParitySmokeReceipt
from src.probes.mcp_probe import validate_mcp_endpoint_url
from src.probes.models import DoctorMode, DoctorReport
from src.probes.runner import (
    build_parity_smoke_receipt,
    run_doctor_sync,
    write_parity_smoke_receipt,
)
from src.probes.runtime_probes import _DEFAULT_WORKSTATION_REGISTRY


def _status_style(status: ServiceStatus) -> str:
    if status == ServiceStatus.HEALTHY:
        return "bold green"
    if status == ServiceStatus.DEGRADED:
        return "bold yellow"
    return "bold red"


def render_doctor_table(
    report: DoctorReport,
    *,
    strict: bool = False,
    receipt_passed: bool | None = None,
) -> str:
    """Render a ``DoctorReport`` as formatted Rich tables for terminal display."""
    buffer = io.StringIO()
    console = Console(file=buffer, force_terminal=False, width=120)

    resolved_receipt_passed = (
        receipt_passed if receipt_passed is not None else report.receipt_passed
    )
    effective_pass = report.strict_passed if strict else report.passed
    if resolved_receipt_passed is not None:
        effective_pass = effective_pass and resolved_receipt_passed
    verdict = "PASS" if effective_pass else "FAIL"
    receipt_segment = (
        f" | C7 Receipt: {'PASS' if resolved_receipt_passed else 'FAIL'}"
        if resolved_receipt_passed is not None
        else ""
    )
    header = (
        f"Run ID: {report.run_id} | Mode: {report.mode.value} | Env: {report.env.value}\n"
        f"Config Valid: {report.platform_config_valid} | "
        f"Quota Audit: {'PASS' if report.quota_audit.passed else 'FAIL'} | "
        f"Memory Audit: {'PASS' if report.memory_audit.passed else 'FAIL'}"
        f"{receipt_segment} | "
        f"Overall ({'strict' if strict else 'standard'}): {verdict}"
    )
    console.print(Panel(header, title="Databricks Local Platform Mirror Doctor"))

    probes_table = Table(title="Service & Runtime Probes")
    probes_table.add_column("Service", style="bold")
    probes_table.add_column("Endpoint")
    probes_table.add_column("Status")
    probes_table.add_column("Latency (ms)", justify="right")
    probes_table.add_column("Version / Details")
    probes_table.add_column("Remediation")

    for probe in report.probes:
        probes_table.add_row(
            probe.service_name,
            probe.endpoint,
            f"[{_status_style(probe.status)}]{probe.status.value}[/]",
            f"{probe.latency_ms:.1f}",
            probe.version_info or "-",
            probe.remediation_hint or "-",
        )
    console.print(probes_table)

    quota = report.quota_audit
    usage = quota.usage
    quota_table = Table(
        title=(
            f"Free Edition Quota Ledger ({quota.edition}, "
            f"spend ceiling=${quota.spend_ceiling_usd:.2f})"
        )
    )
    quota_table.add_column("Resource", style="bold")
    quota_table.add_column("Declared", justify="right")
    quota_table.add_column("Ceiling", justify="right")
    quota_table.add_column("Status")

    quota_rows = [
        ("Databricks Apps", usage.total_databricks_apps, usage.max_databricks_apps),
        ("AI Search Endpoints", usage.total_ai_search_endpoints, usage.max_ai_search_endpoints),
        ("Lakebase Projects", usage.total_lakebase_projects, usage.max_lakebase_projects),
        (
            "Active Lakeflow Pipelines",
            usage.total_active_lakeflow_pipelines,
            usage.max_active_lakeflow_pipelines_per_type,
        ),
    ]
    for label, used, cap in quota_rows:
        ok = used <= cap
        quota_table.add_row(label, str(used), str(cap), "OK" if ok else "EXCEEDED")
    console.print(quota_table)

    if quota.violations:
        for violation in quota.violations:
            console.print(f"[red]- [{violation.code}] {violation.message}[/]")

    mem = report.memory_audit
    mem_table = Table(
        title=(
            f"Memory Recipe Audit (ceiling={mem.ram_ceiling_gb:.1f} GiB, "
            f"routes={mem.routes_validated}, sidecars_guarded={mem.sidecar_routes_guarded}, "
            f"spark_active={mem.spark_process_detected})"
        )
    )
    mem_table.add_column("Recipe", style="bold")
    mem_table.add_column("Active Models")
    mem_table.add_column("Weights (GiB)", justify="right")
    mem_table.add_column("Spark Stopped")
    mem_table.add_column("Status")
    mem_table.add_column("Issues")

    for recipe in mem.recipes:
        mem_table.add_row(
            recipe.recipe_name,
            ", ".join(recipe.active_models),
            f"{recipe.declared_weights_gb:.2f}",
            "yes" if recipe.spark_stopped_verified else "no",
            "PASS" if recipe.passed else "FAIL",
            "; ".join(recipe.issues) if recipe.issues else "-",
        )
    console.print(mem_table)

    for err in mem.errors:
        console.print(f"[red]- Memory audit error: {err}[/]")
    for warning in report.warnings:
        console.print(f"[yellow]- Warning: {warning}[/]")
    for error in report.errors:
        console.print(f"[red]- Error: {error}[/]")
    if resolved_receipt_passed is False and not any(
        "ParitySmokeReceipt" in error for error in report.errors
    ):
        console.print("[red]- Error: C7 ParitySmokeReceipt verification failed.[/]")

    return buffer.getvalue()


@click.command(name="doctor")
@click.option(
    "--mode",
    "mode_str",
    type=click.Choice(["offline", "live"], case_sensitive=False),
    default="offline",
    show_default=True,
    help="Doctor execution mode: offline (zero network) or live (probes loopback services).",
)
@click.option(
    "--format",
    "output_format",
    type=click.Choice(["table", "json"], case_sensitive=False),
    default=None,
    help="Output format (table or json). Defaults to table unless --json is specified.",
)
@click.option(
    "--json",
    "json_flag",
    is_flag=True,
    default=False,
    help="Shorthand for --format json. Cannot be combined with --format table.",
)
@click.option(
    "--recipe",
    "recipe_name",
    type=str,
    default=None,
    help="Audit only the specified memory recipe name from config/gateway_routes.yaml.",
)
@click.option(
    "--include-gateway",
    is_flag=True,
    default=False,
    help="Include local Unity Gateway (:4000) probe in live mode and live C7 receipts.",
)
@click.option(
    "--mcp-url",
    type=str,
    default=None,
    help="Optional loopback MCP Streamable HTTP URL to probe in live mode.",
)
@click.option(
    "--receipt-out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write a live C7 ParitySmokeReceipt JSON file (live mode only).",
)
@click.option(
    "--strict",
    is_flag=True,
    default=False,
    help="Fail (exit code 1) on any degraded required probe, warning, or error.",
)
@click.option(
    "--quotas-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    hidden=True,
    help="Optional override path for free_edition_quotas.yaml.",
)
@click.option(
    "--routes-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    hidden=True,
    help="Optional override path for gateway_routes.yaml.",
)
@click.option(
    "--workstation-registry-path",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    hidden=True,
    help="Optional override path for workstation-models registry.yaml.",
)
def main(
    *,
    mode_str: str,
    output_format: str | None,
    json_flag: bool,
    recipe_name: str | None,
    include_gateway: bool,
    mcp_url: str | None,
    receipt_out: Path | None,
    strict: bool,
    quotas_path: Path | None,
    routes_path: Path | None,
    workstation_registry_path: Path | None,
) -> None:
    """Run Databricks Local Platform Mirror diagnostics and quota/memory audits."""
    normalized_format = output_format.lower() if output_format is not None else None
    if json_flag and normalized_format == "table":
        raise click.UsageError("--json cannot be combined with --format table.")

    effective_format = "json" if (json_flag or normalized_format == "json") else "table"
    mode = DoctorMode(mode_str.lower())

    if mode == DoctorMode.OFFLINE:
        if mcp_url is not None:
            raise click.UsageError(
                "--mcp-url requires --mode live and cannot be used in offline mode."
            )
        if receipt_out is not None:
            raise click.UsageError(
                "--receipt-out requires --mode live; offline mode never fabricates C7 receipts."
            )

    if receipt_out is not None and mcp_url is None:
        raise click.UsageError(
            "--receipt-out requires --mcp-url in --mode live so the C7 ParitySmokeReceipt "
            "can verify Streamable HTTP MCP compliance."
        )

    validated_mcp_url: str | None = None
    if mcp_url is not None:
        try:
            validated_mcp_url = validate_mcp_endpoint_url(mcp_url)
        except ValueError as exc:
            raise click.UsageError(f"Invalid --mcp-url: {exc}") from exc

    resolved_registry = (
        workstation_registry_path
        if workstation_registry_path is not None
        else _DEFAULT_WORKSTATION_REGISTRY
    )
    report = run_doctor_sync(
        mode=mode,
        quotas_yaml_path=quotas_path,
        routes_yaml_path=routes_path,
        recipe_name=recipe_name,
        include_gateway=include_gateway,
        mcp_url=validated_mcp_url,
        workstation_registry_path=resolved_registry,
    )

    receipt: ParitySmokeReceipt | None = None
    if receipt_out is not None:
        receipt = build_parity_smoke_receipt(report, include_gateway=include_gateway)
        write_parity_smoke_receipt(receipt, receipt_out)

    effective_report = report
    if receipt is not None:
        if receipt.passed:
            effective_report = report.model_copy(update={"receipt_passed": True})
        else:
            effective_report = report.model_copy(
                update={
                    "receipt_passed": False,
                    "passed": False,
                    "strict_passed": False,
                    "errors": (
                        *report.errors,
                        (
                            f"C7 ParitySmokeReceipt failed (written to {receipt_out}); "
                            "verify required probes and parity flags."
                        ),
                    ),
                }
            )

    if effective_format == "json":
        click.echo(effective_report.model_dump_json(indent=2))
    else:
        click.echo(
            render_doctor_table(effective_report, strict=strict),
            nl=False,
        )

    effective_passed = effective_report.strict_passed if strict else effective_report.passed
    raise SystemExit(0 if effective_passed else 1)


if __name__ == "__main__":
    main()
