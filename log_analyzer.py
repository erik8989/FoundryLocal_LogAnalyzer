#!/usr/bin/env python3
"""
Foundry Local Log Analyzer
===========================
Dual-Mode: HTTP-API (CPU/GPU) oder Subprocess (NPU).

NPU-Modelle in Foundry Local unterstützen aktuell keine HTTP-API,
funktionieren aber im interaktiven Modus. Dieses Script nutzt
automatisch den passenden Modus.

Voraussetzungen:
  pip install foundry-local-sdk openai rich

Nutzung:
  python log_analyzer.py --demo
  python log_analyzer.py --demo --model qwen2.5-1.5b
  python log_analyzer.py -f server.log --mode subprocess --model qwen2.5-1.5b
"""

import json, re, os, sys, time, logging, argparse, subprocess as sp
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock, Thread

from rich.console import Console
from rich.table import Table
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn
from rich.panel import Panel
from rich import box

console = Console()
log = logging.getLogger("fla")
REQUEST_TIMEOUT = 600


# ── Data Classes ────────────────────────────────────────────────────────────

@dataclass
class LogBatch:
    batch_id: int
    lines: list[str]

@dataclass
class AnalysisResult:
    batch_id: int
    summary: str = ""
    severity: str = "INFO"
    anomalies: list[str] = field(default_factory=list)
    recommendations: list[str] = field(default_factory=list)
    raw_response: str = ""
    error: Optional[str] = None
    duration_s: float = 0.0


SYSTEM_PROMPT = (
    "You are a log analyzer. Reply ONLY in English. Reply ONLY with valid JSON, no other text:\n"
    '{"summary":"<1-2 sentences in English>","severity":"CRITICAL|WARNING|INFO",'
    '"anomalies":["<issue in English>"],"recommendations":["<action in English>"]}'
)


# ═══════════════════════════════════════════════════════════════════════════
# MODE 1: HTTP (via foundry-local-sdk + OpenAI) — für CPU/GPU Modelle
# ═══════════════════════════════════════════════════════════════════════════

class HttpBackend:
    """Nutzt foundry-local-sdk + OpenAI SDK für HTTP-basierte Inference."""

    def __init__(self, model_alias: str):
        try:
            from foundry_local import FoundryLocalManager
            import openai
        except ImportError:
            console.print(
                "[red bold]Fehlende Pakete![/red bold]\n\n"
                "  [bold cyan]pip install foundry-local-sdk openai[/bold cyan]\n"
            )
            sys.exit(1)

        console.print(f"[dim]HTTP-Modus: Initialisiere SDK mit '{model_alias}'...[/dim]")
        self.manager = FoundryLocalManager(model_alias)
        info = self.manager.get_model_info(model_alias)
        self.model_id = info.id if info else model_alias
        self.endpoint = self.manager.endpoint

        self.client = openai.OpenAI(
            base_url=self.endpoint,
            api_key=self.manager.api_key or "not-needed",
        )
        console.print(f"[dim]  Endpoint: {self.endpoint}[/dim]")
        console.print(f"[dim]  Model-ID: {self.model_id}[/dim]")

    def preflight(self) -> bool:
        for attempt in range(1, 4):
            console.print(f"[dim]Pre-Flight [{attempt}/3]...[/dim]", end=" ")
            try:
                r = self.client.chat.completions.create(
                    model=self.model_id,
                    messages=[{"role": "user", "content": "Say OK"}],
                    max_tokens=5,
                )
                text = r.choices[0].message.content.strip() if r.choices else ""
                console.print(f'[green]✓[/green] [dim]("{text}")[/dim]')
                return True
            except Exception as e:
                console.print(f"[yellow]✗ {str(e)[:120]}[/yellow]")
                if attempt < 3:
                    time.sleep(5)
        return False

    def chat(self, system: str, user: str) -> str:
        r = self.client.chat.completions.create(
            model=self.model_id,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=0.1,
            max_tokens=1024,
        )
        return r.choices[0].message.content if r.choices else ""

    @property
    def info(self) -> dict:
        return {"Modus": "[cyan]HTTP[/cyan]", "Endpoint": self.endpoint,
                "Model-ID": self.model_id}


# ═══════════════════════════════════════════════════════════════════════════
# MODE 2: Subprocess (via foundry CLI) — für NPU Modelle
# ═══════════════════════════════════════════════════════════════════════════

class SubprocessBackend:
    """
    Startet 'foundry model run' und kommuniziert via stdin/stdout.
    Funktioniert zuverlässig mit NPU-Modellen.
    Auto-Restart bei Crash und periodisch für frischen Context.
    """

    MAX_QUERIES_BEFORE_RESTART = 3  # Frischer Prozess alle N Queries

    def __init__(self, model_alias: str):
        self.model_alias = model_alias
        self.proc: Optional[sp.Popen] = None
        self._buffer = ""
        self._buffer_lock = Lock()
        self._reader_thread: Optional[Thread] = None
        self._query_count = 0
        self._start()

    def _start(self):
        """Startet (oder restartet) den Foundry-Prozess."""
        # Alten Prozess aufräumen
        self._kill_if_alive()

        console.print(f"[dim]Subprocess-Modus: Starte 'foundry model run {self.model_alias}'...[/dim]")
        console.print("[dim]  (Modell wird geladen, kann 30-60s dauern...)[/dim]")

        cmd = ["foundry", "model", "run", self.model_alias]
        try:
            self.proc = sp.Popen(
                cmd,
                stdin=sp.PIPE, stdout=sp.PIPE, stderr=sp.PIPE,
                text=True, encoding="utf-8", errors="replace",
                bufsize=0,
            )
        except FileNotFoundError:
            console.print("[red]'foundry' CLI nicht gefunden![/red]")
            sys.exit(1)

        self._buffer = ""
        self._query_count = 0
        self._start_reader()

        console.print("[dim]  Warte auf Modell-Bereitschaft...[/dim]")
        self._wait_for_ready(timeout=120)
        console.print("[green]  ✓ Modell bereit[/green]")

    def _kill_if_alive(self):
        """Beendet den Prozess falls er noch läuft."""
        if self.proc and self.proc.poll() is None:
            try:
                self.proc.kill()
                self.proc.wait(timeout=5)
            except Exception:
                pass
        self.proc = None

    def _restart(self):
        """Neustart für frischen Context."""
        console.print("[dim]  ↻ Neustart (frischer Context)...[/dim]")
        self._kill_if_alive()
        time.sleep(2)  # Kurze Pause damit NPU frei wird
        self._start()

    def _ensure_alive(self) -> bool:
        """Prüft ob Prozess lebt, startet neu falls nötig."""
        if self.proc is None or self.proc.poll() is not None:
            console.print("[yellow]  ⚠ Prozess gestorben, starte neu...[/yellow]")
            self._restart()
            return True
        return False

    def _start_reader(self):
        """Background-Thread der stdout kontinuierlich liest."""
        def _read():
            while self.proc and self.proc.poll() is None:
                try:
                    ch = self.proc.stdout.read(1)
                    if not ch:
                        break
                    with self._buffer_lock:
                        self._buffer += ch
                except Exception:
                    break

        self._reader_thread = Thread(target=_read, daemon=True)
        self._reader_thread.start()

    def _wait_for_ready(self, timeout: int = 120):
        """Wartet bis der interactive Prompt erscheint."""
        deadline = time.time() + timeout
        while time.time() < deadline:
            with self._buffer_lock:
                # Suche nach typischen Prompt-Mustern
                if (self._buffer.rstrip().endswith(">")
                    or "User:" in self._buffer
                    or ">>>" in self._buffer):
                    self._buffer = ""  # Buffer leeren
                    return
            time.sleep(0.1)
        raise TimeoutError(f"Kein Prompt innerhalb von {timeout}s")

    def _send_and_receive(self, message: str, timeout: int = 300) -> str:
        """Sendet eine Nachricht und liest die Antwort."""
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("Foundry-Prozess nicht aktiv")

        # Buffer leeren
        with self._buffer_lock:
            self._buffer = ""

        # Nachricht senden (Newlines entfernen für einzeilige Eingabe)
        clean = message.replace("\n", " | ").strip()
        try:
            self.proc.stdin.write(clean + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError):
            raise RuntimeError("Foundry-Prozess nicht aktiv")

        # Warte auf Antwort + nächsten Prompt
        deadline = time.time() + timeout
        last_len = 0
        idle_since = None
        IDLE_TIMEOUT = 1.5  # 1.5s ohne neuen Output → fertig
        got_content = False

        while time.time() < deadline:
            # Prozess-Check
            if self.proc.poll() is not None:
                # Prozess gestorben → gib zurück was wir haben
                with self._buffer_lock:
                    buf = self._buffer
                    self._buffer = ""
                if buf.strip():
                    return self._clean_response(buf, clean)
                raise RuntimeError("Foundry-Prozess gestorben")

            with self._buffer_lock:
                buf = self._buffer
                cur_len = len(buf)

            # Prompt-Erkennung (sofort fertig)
            if cur_len > 5:
                tail = buf[-50:].rstrip()
                if (tail.endswith(">") or tail.endswith(">>>")
                    or "User:" in tail or "\n> " in buf[-20:]):
                    with self._buffer_lock:
                        self._buffer = ""
                    return self._clean_response(buf, clean)

            # Content vorhanden?
            if cur_len > 20:
                got_content = True

            # Idle-Erkennung
            if got_content and cur_len == last_len:
                if idle_since is None:
                    idle_since = time.time()
                elif time.time() - idle_since > IDLE_TIMEOUT:
                    with self._buffer_lock:
                        self._buffer = ""
                    return self._clean_response(buf, clean)
            else:
                idle_since = None
                last_len = cur_len

            time.sleep(0.05)

        # Timeout
        with self._buffer_lock:
            buf = self._buffer
            self._buffer = ""
        return self._clean_response(buf, clean)

    @staticmethod
    def _clean_response(raw: str, sent: str) -> str:
        """Bereinigt die Antwort von Prompt-Markern und Echo."""
        lines = raw.strip().splitlines()
        result = []
        for line in lines:
            s = line.strip()
            # Skip Prompt-Zeilen
            if s in (">", ">>>", "") or s.endswith("User:"):
                continue
            # Skip Echo der eigenen Nachricht
            if sent[:40] and sent[:40] in s:
                continue
            result.append(line)
        return "\n".join(result).strip()

    def preflight(self) -> bool:
        console.print("[dim]Pre-Flight (Subprocess)...[/dim]", end=" ")
        try:
            resp = self._send_and_receive("Reply in English only. Say: OK ready", timeout=60)
            if resp:
                short = resp[:60].replace("\n", " ")
                console.print(f'[green]✓[/green] [dim]("{short}")[/dim]')
                self._query_count = 0  # Reset nach Preflight
                return True
            console.print("[yellow]✗ Leere Antwort[/yellow]")
            return False
        except Exception as e:
            console.print(f"[red]✗ {e}[/red]")
            return False

    def chat(self, system: str, user: str) -> str:
        # Periodischer Neustart für frischen Context (verhindert Slowdown)
        if self._query_count >= self.MAX_QUERIES_BEFORE_RESTART:
            self._restart()

        # Auto-Recovery bei Crash
        self._ensure_alive()

        # Kompakter English-only Prompt
        prompt = (
            "You are a log analyzer. Reply ONLY in English. Reply ONLY with JSON, "
            "no other text. Format: "
            '{\"summary\":\"...\",\"severity\":\"CRITICAL|WARNING|INFO\",'
            '\"anomalies\":[\"...\"],\"recommendations\":[\"...\"]} '
            f"LOGS: {user}"
        )

        try:
            result = self._send_and_receive(prompt, timeout=REQUEST_TIMEOUT)
            self._query_count += 1
            return result
        except RuntimeError:
            # Prozess gestorben während der Anfrage → Neustart + Retry
            console.print("[yellow]  ⚠ Crash während Anfrage, Retry...[/yellow]")
            self._restart()
            result = self._send_and_receive(prompt, timeout=REQUEST_TIMEOUT)
            self._query_count = 1
            return result

    def close(self):
        self._kill_if_alive()
        console.print("[dim]Foundry-Prozess beendet[/dim]")

    @property
    def info(self) -> dict:
        return {"Modus": "[yellow]Subprocess (NPU)[/yellow]",
                "Modell": self.model_alias,
                "PID": str(self.proc.pid) if self.proc else "–"}


# ═══════════════════════════════════════════════════════════════════════════
# Analysis Engine (backend-agnostisch)
# ═══════════════════════════════════════════════════════════════════════════

class AnalysisEngine:
    def __init__(self, backend, workers: int = 1):
        self.backend = backend
        self.workers = workers
        self._lock = Lock()

    def _run(self, batch: LogBatch) -> AnalysisResult:
        t0 = time.perf_counter()
        try:
            content = self.backend.chat(SYSTEM_PROMPT, "\n".join(batch.lines))
            dt = time.perf_counter() - t0
            return self._parse(batch.batch_id, content, dt)
        except Exception as e:
            return AnalysisResult(
                batch_id=batch.batch_id, error=str(e),
                duration_s=time.perf_counter() - t0,
            )

    @staticmethod
    def _parse(bid, content, dt):
        m = re.search(r"\{[\s\S]*\}", content)
        if not m:
            return AnalysisResult(batch_id=bid, summary=content[:500],
                raw_response=content, duration_s=dt)
        try:
            j = json.loads(m.group())
            return AnalysisResult(batch_id=bid,
                summary=j.get("summary",""), severity=j.get("severity","INFO"),
                anomalies=j.get("anomalies",[]),
                recommendations=j.get("recommendations",[]),
                raw_response=content, duration_s=dt)
        except json.JSONDecodeError:
            return AnalysisResult(batch_id=bid, summary=content[:500],
                raw_response=content, duration_s=dt)

    def analyze(self, batches):
        results = []
        is_subprocess = isinstance(self.backend, SubprocessBackend)

        with Progress(SpinnerColumn(), TextColumn("[bold green]Analyse"), BarColumn(),
                      TextColumn("{task.completed}/{task.total}"),
                      TextColumn("[dim]{task.fields[info]}[/dim]"),
                      console=console) as prog:
            task = prog.add_task("", total=len(batches), info="")

            if is_subprocess:
                # Single-threaded mit direktem Loop
                for batch in batches:
                    res = self._run(batch)
                    results.append(res)
                    info = (f"#{res.batch_id} {res.severity} ({res.duration_s:.0f}s)"
                            if not res.error else f"#{res.batch_id} ERR")
                    prog.update(task, advance=1, info=info)
            else:
                # HTTP: multi-threaded
                with ThreadPoolExecutor(max_workers=self.workers) as pool:
                    futs = {pool.submit(self._run, b): b for b in batches}
                    for fut in as_completed(futs):
                        res = fut.result()
                        info = (f"#{res.batch_id} {res.severity} ({res.duration_s:.0f}s)"
                                if not res.error else f"#{res.batch_id} ERR")
                        with self._lock:
                            results.append(res)
                        prog.update(task, advance=1, info=info)

        results.sort(key=lambda r: r.batch_id)
        return results


# ── Display ─────────────────────────────────────────────────────────────────

SEV = {"CRITICAL": "bold red", "WARNING": "yellow", "INFO": "green"}

def display_results(results):
    t = Table(title="📊 Ergebnisse", box=box.ROUNDED, title_style="bold cyan")
    t.add_column("Batch", justify="center")
    t.add_column("Severity", justify="center")
    t.add_column("Anomalien", justify="center")
    t.add_column("Dauer", justify="right")
    t.add_column("Status", justify="center")
    for r in results:
        c = SEV.get(r.severity, "white")
        t.add_row(f"#{r.batch_id}", f"[{c}]{r.severity}[/{c}]",
                  str(len(r.anomalies)), f"{r.duration_s:.0f}s",
                  "[red]✗[/red]" if r.error else "[green]✓[/green]")
    console.print(t); console.print()

    for r in results:
        c = SEV.get(r.severity, "white")
        if r.error:
            console.print(Panel(f"[red]{r.error}[/red]",
                title=f"Batch #{r.batch_id}", border_style="red"))
            continue
        parts = [f"[bold]Summary:[/bold] {r.summary}"]
        if r.anomalies:
            parts.append("\n[bold]Anomalien:[/bold]")
            parts.extend(f"  ⚠  {a}" for a in r.anomalies)
        if r.recommendations:
            parts.append("\n[bold]Empfehlungen:[/bold]")
            parts.extend(f"  →  {rec}" for rec in r.recommendations)
        border = c.split()[-1] if " " in c else c
        console.print(Panel("\n".join(parts),
            title=f"Batch #{r.batch_id} [{r.severity}]",
            border_style=border, box=box.ROUNDED))

def export_json(results, path):
    Path(path).write_text(json.dumps([{
        "batch_id": r.batch_id, "severity": r.severity, "summary": r.summary,
        "anomalies": r.anomalies, "recommendations": r.recommendations,
        "error": r.error, "duration_s": round(r.duration_s, 2)
    } for r in results], indent=2, ensure_ascii=False))
    console.print(f"[dim]Export: {path}[/dim]")


# ── Demo Logs ───────────────────────────────────────────────────────────────

DEMO_LOGS = """\
2025-02-10T08:05:33Z WARN kernel: [UFW BLOCK] SRC=185.220.101.34 DPT=22
2025-02-10T08:06:01Z ERROR sshd: Failed password for root from 185.220.101.34
2025-02-10T08:06:03Z ERROR sshd: Failed password for admin from 185.220.101.34
2025-02-10T08:10:56Z ERROR backup.sh: Backup FAILED exit code 12
2025-02-10T09:00:16Z ERROR certbot: Failed to renew certificate
2025-02-10T09:15:00Z CRITICAL kernel: Out of memory: Killed process 1847 (java)
""".strip()


def load_logs(path: str) -> list[str]:
    p = Path(path)
    lines = []
    if p.is_file():
        lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
    elif p.is_dir():
        for f in sorted(p.glob("*.log")) + sorted(p.glob("*.txt")):
            lines.extend(f.read_text(encoding="utf-8", errors="replace").splitlines())
    return [l for l in lines if l.strip()]


# ── Main ────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Foundry Local Log Analyzer (Dual-Mode)",
        epilog="""\
Modi:
  --mode auto        Versucht HTTP, bei Fehler Subprocess (default)
  --mode http        Nur HTTP-API (CPU/GPU Modelle)
  --mode subprocess  Nur Subprocess via 'foundry model run' (NPU)

Beispiele:
  %(prog)s --demo
  %(prog)s --demo --model qwen2.5-1.5b
  %(prog)s --demo --model qwen2.5-1.5b --mode subprocess
  %(prog)s -f server.log --model phi-3.5-mini --mode http
""",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("-f", "--file", help="Log-Datei oder Verzeichnis")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--model", default="phi-3.5-mini",
                    help="Foundry Modell-Alias (default: phi-3.5-mini)")
    ap.add_argument("--mode", choices=["auto", "http", "subprocess"], default="auto",
                    help="Inference-Modus (default: auto)")
    ap.add_argument("--batch-size", type=int, default=15,
                    help="Zeilen pro Batch (default: 15)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--export", metavar="FILE")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    global REQUEST_TIMEOUT
    REQUEST_TIMEOUT = args.timeout
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING)

    console.print(Panel(
        "[bold cyan]Foundry Local Log Analyzer[/bold cyan]\n"
        "[dim]Dual-Mode: HTTP (CPU/GPU) | Subprocess (NPU)[/dim]",
        box=box.DOUBLE,
    ))

    # ── Backend wählen ──
    backend = None

    if args.mode in ("auto", "http"):
        console.print("[bold]Versuche HTTP-Modus...[/bold]")
        try:
            http = HttpBackend(args.model)
            if http.preflight():
                backend = http
                console.print("[green]✓ HTTP-Modus aktiv[/green]")
            else:
                console.print("[yellow]HTTP Pre-Flight fehlgeschlagen[/yellow]")
        except Exception as e:
            console.print(f"[yellow]HTTP-Init Fehler: {e}[/yellow]")

        if not backend and args.mode == "http":
            console.print("[red]HTTP-Modus fehlgeschlagen. NPU? Versuche --mode subprocess[/red]")
            sys.exit(1)

    if not backend and args.mode in ("auto", "subprocess"):
        console.print()
        console.print("[bold]Wechsle zu Subprocess-Modus (NPU-kompatibel)...[/bold]")
        try:
            sub = SubprocessBackend(args.model)
            if sub.preflight():
                backend = sub
                console.print("[green]✓ Subprocess-Modus aktiv[/green]")
            else:
                console.print("[red]Subprocess Pre-Flight fehlgeschlagen[/red]")
        except Exception as e:
            console.print(f"[red]Subprocess Fehler: {e}[/red]")

    if not backend:
        console.print("[red bold]Kein Backend verfügbar![/red bold]")
        sys.exit(1)

    # ── Info ──
    console.print()
    t = Table(box=box.ROUNDED, show_header=False, title="✅ Bereit",
              title_style="bold green")
    t.add_column("", style="bold"); t.add_column("")
    for k, v in backend.info.items():
        t.add_row(k, v)
    console.print(t); console.print()

    # ── Logs laden ──
    if args.demo:
        demo = Path(os.path.dirname(os.path.abspath(__file__))) / "demo_logs.log"
        demo.write_text(DEMO_LOGS, encoding="utf-8")
        log_path = str(demo)
    elif args.file:
        log_path = args.file
    else:
        console.print("[red]--file oder --demo angeben[/red]"); sys.exit(1)

    lines = load_logs(log_path)
    if not lines:
        console.print(f"[red]Keine Logs in {log_path}[/red]"); sys.exit(1)

    console.print(f"[dim]{len(lines)} Zeilen geladen[/dim]")
    batches = [LogBatch(i, lines[s:s+args.batch_size])
               for i, s in enumerate(range(0, len(lines), args.batch_size))]
    console.print(f"[dim]{len(batches)} Batches à {args.batch_size} Zeilen[/dim]\n")

    # ── Analyse ──
    engine = AnalysisEngine(backend, workers=args.workers)
    results = engine.analyze(batches)

    console.print()
    display_results(results)
    if args.export:
        export_json(results, args.export)

    # Cleanup
    if isinstance(backend, SubprocessBackend):
        backend.close()

    # Status
    sevs = [r.severity for r in results if not r.error]
    errs = sum(1 for r in results if r.error)
    if errs: console.print(f"[red]{errs}/{len(results)} fehlgeschlagen[/red]")
    if "CRITICAL" in sevs: console.print("[bold red]⚠  KRITISCH[/bold red]")
    elif "WARNING" in sevs: console.print("[bold yellow]⚡ Warnungen[/bold yellow]")
    elif sevs: console.print("[bold green]✓ OK[/bold green]")


if __name__ == "__main__":
    main()