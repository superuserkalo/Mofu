"""Mofu command-line interface."""

from __future__ import annotations

import socket
from pathlib import Path

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from mofu import __version__, exporters
from mofu.config import (
    ConfigError,
    FusionModelConfig,
    MofuConfig,
    config_exists,
    default_config_path,
    load_config,
    write_default_config,
)
from mofu.registry import Registry, is_local_model
from mofu.routing import (
    DirectPlan,
    FusionPlan,
    NoBackendAvailableError,
    Resolver,
)

app = typer.Typer(
    add_completion=False,
    help="Mofu — a local fusion router for AI coding agents. "
    "Configure models once. Use them everywhere.",
    no_args_is_help=True,
)
console = Console()


def _load_or_exit():
    try:
        return load_config()
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1)


def _port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind((host, port))
            return True
        except OSError:
            return False


def _expand_ref(ref: str, config: MofuConfig, registry: Registry, seen: set[str]) -> list[str]:
    """Expand one config reference to concrete model ids, *ignoring* availability.
    ``channel:``/``judge:`` refs are followed; aliases are resolved; concrete ids
    pass through. ``seen`` guards against circular channel/judge references."""
    if ref.startswith("channel:"):
        if ref in seen:
            return []
        seen.add(ref)
        channel = config.channels.get(ref[len("channel:"):])
        out: list[str] = []
        for cand in (channel.candidates if channel else []):
            out.extend(_expand_ref(cand, config, registry, seen))
        return out
    if ref.startswith("judge:"):
        if ref in seen:
            return []
        seen.add(ref)
        judge = config.judges.get(ref) or config.judges.get(ref[len("judge:"):])
        return _expand_ref(judge.model, config, registry, seen) if judge else []
    return [registry.resolve_alias(ref)]


def referenced_concrete_models(config: MofuConfig, registry: Registry) -> set[str]:
    """Every concrete model id the config could route to, regardless of key
    presence: channel candidates, fusion panel/judge/synthesizer, direct models,
    and judges. This is what ``doctor`` checks for keys — channels alone miss
    models that reference concrete ids (e.g. ``opencode/...``) inline."""
    refs: list[str] = []
    for channel in config.channels.values():
        refs.extend(channel.candidates)
    for spec in config.models.values():
        if isinstance(spec, FusionModelConfig):
            refs.extend(spec.panel)
            refs.append(spec.judge)
            if spec.synthesizer:
                refs.append(spec.synthesizer)
        else:  # DirectModelConfig
            refs.append(spec.model)
    for judge in config.judges.values():
        refs.append(judge.model)
    out: set[str] = set()
    for ref in refs:
        out.update(_expand_ref(ref, config, registry, set()))
    return out


# --- init ------------------------------------------------------------------
@app.command()
def init(
    force: bool = typer.Option(False, "--force", help="Overwrite an existing config."),
) -> None:
    """Create ~/.mofu/config.yaml with a working minimal config."""
    try:
        path = write_default_config(overwrite=force)
    except ConfigError as exc:
        console.print(f"[yellow]{exc}[/yellow]")
        raise typer.Exit(code=1)
    console.print(f"[green]Created config:[/green] {path}")
    console.print("Next: set provider API keys, then run [bold]mofu serve[/bold].")


# --- serve -----------------------------------------------------------------
@app.command()
def serve(
    host: str = typer.Option(None, help="Override server host."),
    port: int = typer.Option(None, help="Override server port."),
) -> None:
    """Start the local Mofu router."""
    import uvicorn

    from mofu.server import create_app

    config = _load_or_exit()
    if host:
        config.server.host = host
    if port:
        config.server.port = port

    if not _port_available(config.server.host, config.server.port):
        console.print(
            f"[red]Port {config.server.port} on {config.server.host} is in use.[/red]"
        )
        raise typer.Exit(code=1)

    app_instance = create_app(config)
    console.print(
        Panel.fit(
            f"[bold]Mofu[/bold] v{__version__}\n"
            f"Listening on http://{config.server.host}:{config.server.port}\n"
            f"OpenAI base URL: http://{config.server.host}:{config.server.port}/v1\n"
            f"API key: {config.server.api_key}",
            title="serving",
            border_style="green",
        )
    )
    uvicorn.run(app_instance, host=config.server.host, port=config.server.port, log_level="info")


# --- doctor ----------------------------------------------------------------
@app.command()
def doctor() -> None:
    """Diagnose config, dependencies, keys, trace store, and port."""
    table = Table(title="mofu doctor", show_lines=False)
    table.add_column("Check", style="cyan", no_wrap=True)
    table.add_column("Status")
    table.add_column("Detail", style="dim")

    ok = "[green]OK[/green]"
    warn = "[yellow]WARN[/yellow]"
    fail = "[red]FAIL[/red]"
    problems = 0

    # 1. config exists
    cfg_path = default_config_path()
    if config_exists(cfg_path):
        table.add_row("config file", ok, str(cfg_path))
    else:
        problems += 1
        table.add_row("config file", fail, f"missing — run `mofu init` ({cfg_path})")

    # 2. litellm import
    try:
        import litellm  # noqa: F401

        table.add_row("litellm import", ok, getattr(litellm, "__version__", "installed"))
        litellm_ok = True
    except Exception as exc:  # pragma: no cover
        problems += 1
        litellm_ok = False
        table.add_row("litellm import", fail, str(exc))

    config = None
    if config_exists(cfg_path):
        try:
            config = load_config(cfg_path)
        except ConfigError as exc:
            problems += 1
            table.add_row("config valid", fail, str(exc).splitlines()[0])

    # 3. provider keys for configured concrete models
    if config and litellm_ok:
        import litellm

        from mofu.backend import OPENCODE_PREFIX, get_default_backend

        backend = get_default_backend()
        registry = Registry(config.registry.aliases)
        concretes = referenced_concrete_models(config, registry)
        present, missing = [], []
        for model in sorted(concretes):
            if is_local_model(model):
                continue
            try:
                if model.startswith(OPENCODE_PREFIX):
                    ready = backend.keys_present(model)
                else:
                    info = litellm.validate_environment(model=model)
                    ready = bool(info.get("keys_in_environment"))
                (present if ready else missing).append(model)
            except Exception:
                pass
        if present:
            table.add_row("provider keys", ok, f"{len(present)} model(s) ready: " + ", ".join(present[:4]) + (" ..." if len(present) > 4 else ""))
        else:
            table.add_row("provider keys", warn, "no API keys detected - set at least one provider key")
        if missing:
            table.add_row("keys missing", warn, ", ".join(missing[:6]) + (" ..." if len(missing) > 6 else ""))

    # 4. trace store writable
    try:
        from mofu.traces import TraceStore

        if TraceStore().writable():
            table.add_row("trace store", ok, "writable")
        else:
            problems += 1
            table.add_row("trace store", fail, "not writable")
    except Exception as exc:
        problems += 1
        table.add_row("trace store", fail, str(exc))

    # 5. port available
    if config:
        host, port = config.server.host, config.server.port
        if _port_available(host, port):
            table.add_row("server port", ok, f"{host}:{port} free")
        else:
            table.add_row("server port", warn, f"{host}:{port} in use (already serving?)")

    console.print(table)
    if problems:
        console.print(f"[red]{problems} problem(s) found.[/red]")
        raise typer.Exit(code=1)
    console.print("[green]All checks passed.[/green]")


# --- models ----------------------------------------------------------------
@app.command()
def models() -> None:
    """List Mofu virtual models and their resolved backend configuration."""
    config = _load_or_exit()
    from mofu.backend import get_default_backend

    try:
        backend = get_default_backend()
    except Exception as exc:
        console.print(f"[red]Could not init backend: {exc}[/red]")
        raise typer.Exit(code=1)
    resolver = Resolver(config, backend)

    table = Table(title="Mofu virtual models", show_lines=True)
    table.add_column("Model", style="bold cyan")
    table.add_column("Mode")
    table.add_column("Resolved backend(s)", style="dim")

    for name in config.model_names():
        try:
            plan = resolver.resolve(name)
        except NoBackendAvailableError as exc:
            table.add_row(name, "-", f"[yellow]{exc}[/yellow]")
            continue
        if isinstance(plan, DirectPlan):
            table.add_row(name, "direct", plan.model)
        elif isinstance(plan, FusionPlan):
            detail = (
                "panel: " + ", ".join(plan.panel)
                + f"\njudge: {plan.judge or '-'}"
                + f"\nsynth: {plan.synthesizer or '-'}"
            )
            table.add_row(name, f"fusion ({plan.preset})", detail)

    console.print(table)


# --- export ----------------------------------------------------------------
export_app = typer.Typer(help="Print setup instructions for agents/clients.", no_args_is_help=True)
app.add_typer(export_app, name="export")


@export_app.command("generic-openai")
def export_generic() -> None:
    """Print generic OpenAI-compatible setup values."""
    console.print(exporters.generic_openai(_load_or_exit()))


@export_app.command("openclaw")
def export_openclaw() -> None:
    """Print OpenClaw provider setup."""
    console.print(exporters.openclaw(_load_or_exit()))


@export_app.command("pi")
def export_pi() -> None:
    """Print Pi Agent provider setup."""
    console.print(exporters.pi(_load_or_exit()))


@app.command()
def version() -> None:
    """Print the Mofu version."""
    console.print(__version__)


def main() -> None:
    """Console-script entry point (``mofu``)."""
    app()


if __name__ == "__main__":
    main()
