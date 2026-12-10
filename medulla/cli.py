"""Medulla CLI — dual-layer memory for Claude Code and Kiro: the session journal and the wiki."""
from __future__ import annotations

import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Optional
import typer
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.progress import (BarColumn, Progress, SpinnerColumn, TaskProgressColumn, TextColumn, TimeElapsedColumn,
                           TimeRemainingColumn)
from rich.table import Table
from rich.text import Text

app = typer.Typer(
    name="medulla",
    help="Dual-layer memory for Claude Code and Kiro.",
    no_args_is_help=True,
)
console = Console()


# ── scan ──────────────────────────────────────────────────────────────────────

@app.command()
def scan(
    force: Annotated[bool, typer.Option("--force", "-f", help="Re-index all sessions, not just new ones")] = False,
    source: Annotated[Optional[str], typer.Option("--source", help="Only scan: claude | kiro | gemini")] = None,
):
    """Index new/changed Claude, Kiro, and Gemini sessions."""
    from medulla.db.database import connect
    from medulla.episodic.scanner import scan as do_scan

    conn = connect()
    with _scan_progress() as progress:
        counts = do_scan(conn, force=force, source=source, progress=progress)

    empty_note = f", {counts['empty']} empty/stub" if counts.get('empty') else ""
    empty_note += f", {counts['removed']} removed (no longer a conversation)" if counts.get('removed') else ""
    empty_note += f", {counts['forgotten']} forgotten" if counts.get('forgotten') else ""
    console.print(f"[green]✓[/green] Sessions: {counts['indexed']} indexed, {counts['skipped']} unchanged{empty_note}, {counts['errors']} errors",
                  soft_wrap=True)
    console.print(f"[green]✓[/green] Agents:   {counts['agents_indexed']} indexed, {counts['agents_skipped']} unchanged")


class _TwoRows(Progress):
    """Spinner, bar, session count, %, elapsed and ETA, with the session being indexed on the row below."""

    def get_renderables(self):
        yield self.make_tasks_table(self.tasks)
        for task in self.tasks:
            yield Text(f"  ↳ {task.fields.get('name', '')}", style="dim", no_wrap=True, overflow="ellipsis")


class _PlainProgress:
    """`[k/N pct%] m:ss elapsed · ETA m:ss` every 10% (of the bytes) or 30 s, for Claude's Bash tool, a pipe or a log."""

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._start = self._last = clock()
        self._next_pct = 10

    def __call__(self, p) -> None:
        if not p.bytes_done:
            return
        pct, now = p.bytes_done * 100 // p.bytes_total, self._clock()
        if pct < self._next_pct and now - self._last < 30:
            return
        spent = now - self._start
        eta = spent / p.bytes_done * (p.bytes_total - p.bytes_done)
        _plain(f"[{p.done}/{p.total} {pct}%] {_mmss(spent)} elapsed · ETA {_mmss(eta)}")
        self._next_pct, self._last = pct - pct % 10 + 10, now


def _mmss(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


@contextmanager
def _scan_progress():
    """The two-row display in a terminal, plain lines anywhere else; transient, so only the summary stays. The bar
    and ETA follow transcript bytes at the speed of the whole scan, so one big session cannot stall them."""
    if not console.is_terminal:
        yield _PlainProgress()
        return
    with _TwoRows(SpinnerColumn("dots"), TextColumn("[bold]Scanning"), BarColumn(bar_width=28),
                  TextColumn("{task.fields[count]}"), TaskProgressColumn(), TimeElapsedColumn(), TextColumn("ETA"),
                  TimeRemainingColumn(), console=console, transient=True, speed_estimate_period=24 * 3600) as bar:
        task = bar.add_task("scan", total=None, count="", name="")
        yield lambda p: bar.update(task, completed=p.bytes_done, total=p.bytes_total, count=f"{p.done}/{p.total}",
                                   name=p.label)


# ── search ─────────────────────────────────────────────────────────────────────

@app.command()
def search(
    query: Annotated[str, typer.Argument(help="Search query")],
    limit: Annotated[int, typer.Option("--limit", "-n")] = 10,
    layer: Annotated[Optional[str], typer.Option("--layer", help="episodic | semantic | events")] = None,
    bm25_only: Annotated[bool, typer.Option("--bm25-only", help="Force keyword-only search, skip vector reranking")] = False,
    expand: Annotated[int, typer.Option("--expand", help="Print the full text of the top N session-chunk hits")] = 0,
    refresh: Annotated[bool, typer.Option("--refresh", help="Index transcripts changed since the last scan first")] = False,
):
    """Search across all memory layers. Uses hybrid BM25+vector search when embeddings exist."""
    from medulla.db.database import connect
    from medulla.episodic import resume as recall
    from medulla.episodic import scanner
    from medulla.search import search as do_search

    conn = connect()
    if refresh:
        scanner.scan(conn)
    results = do_search(conn, query, limit=limit, layer=layer, bm25_only=bm25_only)
    note = recall.stale_note(conn, hint="Run with --refresh to index first.")

    if not results:
        console.print("[yellow]No results found.[/yellow]")
        if note:
            console.print(note, markup=False, highlight=False, soft_wrap=True)
        raise typer.Exit()

    for r in results:
        if expand and r.result_type == "chunk" and r.chunk_index is not None:
            expand -= 1
            date_str = r.date[:10] if r.date else ""
            console.print(f"\n[bold cyan]{r.id[:8]}[/bold cyan]  [dim]{date_str}  chunk {r.chunk_index}[/dim]")
            read_on = f"medulla session-detail {r.id[:8]} --chunk {r.chunk_index}"
            console.print(recall.expanded(conn, r.id, r.chunk_index, read_on), markup=False, highlight=False, soft_wrap=True)
            continue
        if r.result_type == "tool_event":
            sid = r.id.split("#")[0][:8]
            date_str = r.date[:10] if r.date else ""
            err = " [red]✗[/red]" if r.is_error else ""
            console.print(f"\n[bold cyan]{sid}[/bold cyan]{err}  [dim]{date_str}  command[/dim]")
            first = r.excerpt.splitlines()[0][:100] if r.excerpt else ""
            console.print(f"  [green]$[/green] {rich_escape(first)}")
            continue
        if r.layer == "semantic":
            label = f"[magenta]{rich_escape(r.title)}[/magenta]"
        else:
            date_str = r.date[:10] if r.date else ""
            proj = r.project_dir.split("/")[-1] if r.project_dir else ""
            chunk_hint = f"  [dim]chunk {r.chunk_index}[/dim]" if r.chunk_index is not None else ""
            label = f"[bold cyan]{r.id[:8]}[/bold cyan]  [dim]{date_str}  {rich_escape(proj)}[/dim]{chunk_hint}"
        console.print(f"\n{label}")
        console.print(f"  [italic]{rich_escape(r.excerpt or '')}[/italic]")
    if note:
        console.print(note, markup=False, highlight=False, soft_wrap=True)


@app.command()
def resume(
    name: Annotated[str, typer.Argument(help="The session's /rename title (e.g. fooPart3) or a session-id prefix")],
    last: Annotated[int, typer.Option("--last", help="Chunks to print when the session has no handoff report")] = 2,
):
    """Pick a session back up: index it if it changed, then print its handoff report and its parts."""
    from medulla.db.database import connect
    from medulla.episodic import resume as recall

    try:
        console.print(recall.resume(connect(), name, last=last), markup=False, highlight=False, soft_wrap=True)
    except recall.NotFound as e:
        console.print(str(e), markup=False, highlight=False, soft_wrap=True)
        raise typer.Exit(1)


@app.command()
def forget(
    name: Annotated[Optional[str], typer.Argument(help="The session's /rename title or a session-id prefix")] = None,
    delete_transcript: Annotated[bool, typer.Option("--delete-transcript", help="Also delete its transcript from disk, without asking")] = False,
    undo: Annotated[bool, typer.Option("--undo", help="Take it off the forgotten list, so the next scan indexes it again")] = False,
    list_: Annotated[bool, typer.Option("--list", help="Show the forgotten sessions")] = False,
):
    """Remove a session from the index and keep it out of every scan, then offer to delete its transcript."""
    from medulla.db.database import connect
    from medulla.episodic import forget as forgetting
    from medulla.episodic.resume import NotFound

    conn = connect()
    if list_:
        _plain(forgetting.listing(conn))
        return
    if not name:
        _plain("Name the session to forget (its title or an id prefix), or pass --list.")
        raise typer.Exit(1)
    try:
        if undo:
            _plain(forgetting.undo(conn, name))
            return
        target = forgetting.find(conn, name)
    except (NotFound, forgetting.Ambiguous) as e:
        _plain(str(e))
        raise typer.Exit(1)

    _plain(forgetting.forget(conn, target))
    if not forgetting.transcript(target):
        return
    if not delete_transcript:
        if not _can_ask():
            _plain("Transcript kept: there is no terminal to ask. Rerun with --delete-transcript to delete it.")
            return
        if not typer.confirm("Also delete the transcript from disk? It cannot be recovered.", default=False):
            _plain("Transcript kept.")
            return
    try:
        _plain(forgetting.delete_transcript(conn, target))
    except forgetting.LiveTranscript as e:
        _plain(str(e))
        raise typer.Exit(1)


def _can_ask() -> bool:
    """A prompt needs a person at a terminal; under Claude's Bash tool, a pipe or cron there is none."""
    return sys.stdin.isatty()


def _plain(text: str) -> None:
    console.print(text, markup=False, highlight=False, soft_wrap=True)


@app.command()
def nextpart(
    from_: Annotated[Optional[str], typer.Option("--from", help="Title of the session to continue (default: the session this runs in)")] = None,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Print the command instead of opening it")] = False,
    harness: Annotated[Optional[str], typer.Option("--harness", help="Target harness: claude | gemini (default: auto-detect)")] = None,
):
    """Open the next part of a session beside it, running pickoff on it."""
    from medulla import autohandoff

    ok, message = autohandoff.nextpart(from_, dry_run, harness=harness)
    console.print(message, markup=False, highlight=False, soft_wrap=True)
    if not ok:
        raise typer.Exit(1)


# ── eval ─────────────────────────────────────────────────────────────────────

@app.command(name="eval")
def eval_command(
    test_set: Annotated[Optional[Path], typer.Argument(
        help="Eval set JSON (default: <MEDULLA_DIR>/eval_set.json)")] = None,
    k: Annotated[int, typer.Option("--k", help="Cutoff for NDCG@k")] = 5,
):
    """Evaluate search quality (NDCG@k, MRR) over a labeled query set."""
    import json
    from medulla.db.database import connect
    from medulla.config import get_config
    from medulla.eval import run_eval

    path = test_set or (get_config().medulla_dir / "eval_set.json")
    if not path.exists():
        console.print(f"[red]No eval set at {path}[/red]")
        console.print('Create one, e.g.: [{"query": "logD outliers", "relevant": ["<session_id>"]}]')
        raise typer.Exit(1)
    cases = json.loads(path.read_text())

    report = run_eval(connect(), cases, k=k)
    table = Table(show_header=True, header_style="bold")
    table.add_column("Query", width=44)
    table.add_column(f"NDCG@{k}", justify="right", width=8)
    table.add_column("MRR", justify="right", width=6)
    table.add_column("hits", justify="right", width=6)
    for r in report["per_query"]:
        table.add_row(r["query"][:44], f"{r['ndcg']:.3f}", f"{r['mrr']:.3f}",
                      f"{r['hits']}/{r['relevant']}")
    console.print(table)
    console.print(f"\n[bold]NDCG@{k}: {report['ndcg']:.3f}   MRR: {report['mrr']:.3f}[/bold]"
                  f"   [dim]({report['n']} queries)[/dim]")


@app.command(name="eval-gen")
def eval_gen_command(
    mode: Annotated[str, typer.Option("--mode", help="known-item (auto-labeled) | history (real queries, hand-label)")] = "known-item",
    n: Annotated[int, typer.Option("--n", help="Number of cases to generate")] = 20,
    out: Annotated[Optional[Path], typer.Option("--out", help="Write JSON here (default: stdout)")] = None,
):
    """Generate eval-set candidates from your local DB (private — never commit real sets)."""
    import json
    from medulla.db.database import connect
    from medulla.eval_gen import generate

    cases = generate(connect(), mode=mode, n=n)
    text = json.dumps(cases, indent=2)
    if out:
        out.write_text(text)
        console.print(f"Wrote [cyan]{len(cases)}[/cyan] {mode} case(s) to {out}")
        if mode == "history":
            console.print("[dim]Fill in each case's 'relevant' from its 'candidates' before running eval.[/dim]")
    else:
        console.print(text)


# ── list ───────────────────────────────────────────────────────────────────────

@app.command(name="list")
def list_sessions(
    project: Annotated[Optional[str], typer.Option("--project", "-p")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n")] = 20,
):
    """List recent sessions."""
    from medulla.db.database import connect
    from medulla.episodic.store import list_sessions as do_list

    conn = connect()
    rows = do_list(conn, project=project, limit=limit)

    if not rows:
        console.print("[yellow]No sessions found.[/yellow]")
        raise typer.Exit()

    table = Table(show_header=True, header_style="bold")
    table.add_column("Date", style="dim", width=12)
    table.add_column("Session ID", width=10)
    table.add_column("Project", width=25)
    table.add_column("Turns", justify="right", width=6)
    table.add_column("First message", width=50)

    for row in rows:
        date = (row["started_at"] or "")[:10]
        sid = (row["session_id"] or "")[:8]
        proj = (row["project_dir"] or "").split("/")[-1][:25]
        turns = str(row["turn_count"] or 0)
        msg = (row["first_message"] or "")[:80].replace("\n", " ")
        table.add_row(date, sid, proj, turns, msg)

    console.print(table)


# ── stats ──────────────────────────────────────────────────────────────────────

@app.command()
def stats():
    """Show aggregate statistics."""
    from medulla.db.database import connect
    from medulla.episodic.store import get_stats

    from medulla.semantic.store import get_wiki_stats
    conn = connect()
    s = get_stats(conn)
    ws = get_wiki_stats(conn)

    console.print(f"\n[bold]Medulla stats[/bold]")
    console.print(f"\n  [bold]Episodic[/bold]")
    console.print(f"    Sessions:      {s['sessions']:,}")
    console.print(f"    Chunks:        {s['chunks']:,}")
    console.print(f"    Agent sessions:{s['agent_sessions']:,}")
    console.print(f"    Turns:         {s['turns']:,}")
    console.print(f"    Tool calls:    {s['tool_calls']:,}")
    if s['oldest']:
        console.print(f"    Date range:    {s['oldest'][:10]} → {s['newest'][:10]}")

    console.print(f"\n  [bold]Semantic (wiki)[/bold]")
    console.print(f"    Pages:         {ws['total']:,}")
    _PLURAL = {"source": "sources", "concept": "concepts", "entity": "entities"}
    for page_type, count in ws.get("by_type", {}).items():
        console.print(f"    {_PLURAL.get(page_type, page_type + 's'):<14} {count:,}")

    if s['top_tools']:
        console.print(f"\n  [bold]Top tools:[/bold]")
        for name, count in s['top_tools'][:10]:
            console.print(f"    {name:<30} {count:>6}")


# ── session-detail ────────────────────────────────────────────────────────────

@app.command(name="session-detail")
def session_detail(
    session_id: Annotated[str, typer.Argument(help="Session ID (full or 8-char prefix)")],
    chunk: Annotated[Optional[int], typer.Option("--chunk", "-c", help="Show only this chunk index (0-based)")] = None,
    start: Annotated[Optional[int], typer.Option("--start", help="First chunk of a range (0-based, inclusive)")] = None,
    end: Annotated[Optional[int], typer.Option("--end", help="Last chunk of a range (0-based, inclusive; clamped)")] = None,
):
    """Show full detail for a session — chunks, agents, files touched."""
    from medulla.db.database import connect
    from medulla.episodic.store import get_session_detail

    conn = connect()

    # Allow 8-char prefix lookup
    if len(session_id) < 36:
        row = conn.execute(
            "SELECT session_id FROM sessions WHERE session_id LIKE ?",
            (f"{session_id}%",)
        ).fetchone()
        if not row:
            console.print(f"[red]Session not found: {session_id}[/red]")
            raise typer.Exit(1)
        session_id = row["session_id"]

    detail = get_session_detail(conn, session_id)
    if not detail:
        console.print(f"[red]Session not found: {session_id}[/red]")
        raise typer.Exit(1)

    s = detail["session"]
    total_chunks = len(detail["chunks"])

    if chunk is not None:
        matches = [c for c in detail["chunks"] if c["chunk_index"] == chunk]
        if not matches:
            console.print(f"[red]Chunk {chunk} not found. Session has {total_chunks} chunks (0–{total_chunks - 1}).[/red]")
            raise typer.Exit(1)
        console.print(f"\n[dim]── Chunk {chunk} of {total_chunks - 1} · Session {session_id[:8]} ──[/dim]")
        console.print(matches[0]["chunk_text"], markup=False, highlight=False, soft_wrap=True)
        return

    if start is not None or end is not None:
        lo = 0 if start is None else max(0, start)
        hi = total_chunks - 1 if end is None else min(total_chunks - 1, end)
        if lo > hi:
            console.print(f"[red]Empty range: --start {start} --end {end}. "
                          f"Session has {total_chunks} chunks (0–{total_chunks - 1}).[/red]")
            raise typer.Exit(1)
        console.print(f"\n[dim]── Chunks {lo}–{hi} of {total_chunks - 1} · Session {session_id[:8]} ──[/dim]")
        for c in detail["chunks"]:
            if lo <= c["chunk_index"] <= hi:
                console.print(f"\n[dim]── Chunk {c['chunk_index']} (turns {c['turn_start']}–{c['turn_end']}) ──[/dim]")
                console.print(c["chunk_text"], markup=False, highlight=False, soft_wrap=True)
        return

    console.print(f"\n[bold]Session:[/bold] {s['session_id']}")
    console.print(f"  Project:    {s.get('project_dir', '')}")
    console.print(f"  Model:      {s.get('model', '')}")
    console.print(f"  Date:       {(s.get('started_at') or '')[:10]} → {(s.get('ended_at') or '')[:10]}")
    console.print(f"  Turns:      {s.get('turn_count', 0)}   Tool calls: {s.get('tool_call_count', 0)}")

    if detail["agents"]:
        console.print(f"\n  [bold]Subagents ({len(detail['agents'])}):[/bold]")
        for a in detail["agents"]:
            console.print(f"    {a['agent_id'][:8]}  {a.get('first_message', '')[:60]}", markup=False, highlight=False)

    console.print(f"\n  [bold]Chunks ({total_chunks}):[/bold]")
    for c in detail["chunks"]:
        console.print(f"\n[dim]── Chunk {c['chunk_index']} (turns {c['turn_start']}–{c['turn_end']}) ──[/dim]")
        console.print(c["chunk_text"][:400], markup=False, highlight=False, soft_wrap=True)


# ── embed ─────────────────────────────────────────────────────────────────────


_embedding_provider = None

def _get_embedding_provider():
    global _embedding_provider
    if _embedding_provider is None:
        from medulla.embeddings import get_embedding_provider
        _embedding_provider = get_embedding_provider()
    return _embedding_provider


@app.command()
def embed(
    force: Annotated[bool, typer.Option("--force", help="Re-embed already-embedded content")] = False,
    reindex_edges: Annotated[bool, typer.Option("--reindex-edges", help="Recompute related: wikilinks for all wiki pages from cosine similarity")] = False,
):
    """Compute and store embeddings for all session chunks and wiki pages."""
    from medulla.db.database import connect
    from medulla.db.embedding_store import (
        get_chunks_without_embeddings, upsert_chunk_embedding,
        get_wiki_pages_without_embeddings, upsert_wiki_embedding,
    )
    conn = connect()
    provider = _get_embedding_provider()

    if force:
        conn.execute("DELETE FROM vec_chunks")
        conn.execute("DELETE FROM vec_wiki")
        conn.commit()

    # ── chunks ──────────────────────────────────────────────────────────────
    missing_chunks = get_chunks_without_embeddings(conn)
    if missing_chunks:
        console.print(f"Embedding [cyan]{len(missing_chunks)}[/cyan] session chunks…")
        texts = [r["chunk_text"] for r in missing_chunks]
        embeddings = provider.embed(texts)
        for row, emb in zip(missing_chunks, embeddings):
            upsert_chunk_embedding(conn, row["session_id"], row["chunk_index"], emb)
        console.print(f"  ✓ {len(missing_chunks)} chunks embedded")
    else:
        console.print("  ✓ 0 chunks to embed")

    # ── wiki pages ───────────────────────────────────────────────────────────
    missing_wiki = get_wiki_pages_without_embeddings(conn)
    if missing_wiki:
        console.print(f"Embedding [cyan]{len(missing_wiki)}[/cyan] wiki pages…")
        console.print("  [dim]Downloading embedding model on first run (~400MB, cached after)…[/dim]")
        texts = [r["content"] for r in missing_wiki]
        embeddings = provider.embed(texts)
        for row, emb in zip(missing_wiki, embeddings):
            upsert_wiki_embedding(conn, row["slug"], emb)
        console.print(f"  ✓ {len(missing_wiki)} wiki pages embedded")
    else:
        console.print("  ✓ 0 wiki pages to embed")

    # ── reindex edges ────────────────────────────────────────────────────────
    if reindex_edges:
        from medulla.semantic.wiki import reindex_wiki_edges
        console.print("Reindexing [cyan]related:[/cyan] wikilinks from cosine similarity…")
        updated = reindex_wiki_edges(conn, top_k=5)
        console.print(f"  ✓ {updated} wiki pages updated with related: edges")


# ── remove ─────────────────────────────────────────────────────────────────────

@app.command()
def remove(
    target: Annotated[str, typer.Argument(help="Page to remove: sources/slug, concepts/slug, entities/slug, or raw/filename")],
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation prompt")] = False,
    cascade: Annotated[bool, typer.Option("--cascade", help="Also remove concepts/entities that become orphaned (no sources)")] = False,
):
    """Remove a wiki page or raw file. Shows affected pages before confirming."""
    from medulla.db.database import connect
    from medulla.config import get_config
    from medulla.semantic.remove import plan_remove, execute_remove

    conn = connect()
    wiki_path = get_config().wiki_path
    plan = plan_remove(conn, target, wiki_path=wiki_path)

    if "error" in plan:
        console.print(f"[red]{plan['error']}[/red]")
        raise typer.Exit(1)

    # ── Show what will happen ────────────────────────────────────────────────
    console.print()
    if plan["target_type"] == "raw":
        console.print(f"[bold]Remove raw file:[/bold] [cyan]{plan['target_filename']}[/cyan]")
        if plan["linked_source_slug"]:
            console.print(f"  Also removes source page: [cyan]{plan['linked_source_slug']}[/cyan]")
        else:
            console.print("  [dim]No linked source page found.[/dim]")
    else:
        console.print(f"[bold]Remove {plan['target_type']}:[/bold] [cyan]{plan['target_slug']}[/cyan]")

        if plan.get("affected_sources_update"):
            console.print(f"\n  Removes from [magenta]sources:[/magenta] on {len(plan['affected_sources_update'])} page(s):")
            for s in plan["affected_sources_update"][:8]:
                console.print(f"    [magenta]•[/magenta] {s}")
            if len(plan["affected_sources_update"]) > 8:
                console.print(f"    [dim]... +{len(plan['affected_sources_update']) - 8} more[/dim]")

        if plan.get("would_orphan"):
            if cascade:
                console.print(f"\n  Also removes (orphaned, no remaining sources):")
                for s in plan["would_orphan"]:
                    folder = "concepts" if conn.execute(
                        "SELECT type FROM wiki_pages WHERE slug=?", (s,)
                    ).fetchone()["type"] == "concept" else "entities"
                    console.print(f"    [red]•[/red] {folder}/{s}")
            else:
                console.print(f"\n  [dim]Will have empty sources (orphaned):[/dim]")
                for s in plan["would_orphan"]:
                    console.print(f"    [dim]•[/dim] {s}")
                console.print(f"  [dim]  Add --cascade to remove them.[/dim]")

        if plan.get("related_cleanup"):
            console.print(f"\n  Cleans [green]related:[/green] links on {len(plan['related_cleanup'])} page(s):")
            for s in plan["related_cleanup"][:8]:
                console.print(f"    [green]•[/green] {s}")
            if len(plan["related_cleanup"]) > 8:
                console.print(f"    [dim]... +{len(plan['related_cleanup']) - 8} more[/dim]")

    # ── Confirm ──────────────────────────────────────────────────────────────
    if not yes:
        if not typer.confirm("\nProceed?", default=False):
            console.print("[dim]Aborted.[/dim]")
            raise typer.Exit(0)

    # ── Execute ──────────────────────────────────────────────────────────────
    result = execute_remove(conn, target, wiki_path=wiki_path, cascade=cascade)
    for path in result.get("removed", []):
        console.print(f"  [red]✗[/red] Removed: {path}")
    for slug in result.get("cleaned", []):
        console.print(f"  [dim]✓ Cleaned references in: {slug}[/dim]")
    console.print("[green]Done.[/green]")


# ── mcp ────────────────────────────────────────────────────────────────────────

@app.command()
def mcp():
    """Start the MCP stdio server (for: claude mcp add medulla ...)."""
    from medulla.mcp import serve
    serve()


# ── use ───────────────────────────────────────────────────────────────────────

@app.command()
def use(
    provider: Annotated[str, typer.Argument(help="bedrock | anthropic | ollama")],
    model: Annotated[Optional[str], typer.Option("--model", "-m", help="Model name override")] = None,
):
    """Switch the active LLM provider."""
    import os, subprocess
    valid = {"bedrock", "anthropic", "ollama"}
    if provider not in valid:
        console.print(f"[red]Unknown provider: {provider}. Choose: {', '.join(sorted(valid))}[/red]")
        raise typer.Exit(1)

    from medulla.config import set_active_provider, get_config, save_config

    if provider == "anthropic":
        if not os.environ.get("ANTHROPIC_API_KEY"):
            console.print("[yellow]Warning:[/yellow] ANTHROPIC_API_KEY is not set.")
            console.print("  Add to your shell profile:  [bold]export ANTHROPIC_API_KEY=sk-ant-...[/bold]")
            console.print("  Medulla will use it at ingest time (never stored in config.toml).")

    if provider == "ollama":
        # Check server is reachable
        try:
            import httpx
            httpx.get("http://localhost:11434/api/tags", timeout=3.0).raise_for_status()
        except Exception:
            console.print("[yellow]Warning:[/yellow] Ollama server not reachable at http://localhost:11434")
            console.print("  Start it with:  [bold]ollama serve[/bold]")
            console.print("  Install models: [bold]ollama pull llama3.2[/bold]")

        # Show available models if no --model given
        if not model:
            try:
                result = subprocess.run(["ollama", "list"], capture_output=True, text=True, timeout=5)
                lines = [l for l in result.stdout.strip().splitlines() if l and not l.startswith("NAME")]
                if lines:
                    console.print("\n  [bold]Available Ollama models:[/bold]")
                    for line in lines:
                        name = line.split()[0]
                        console.print(f"    {name}")
                    console.print(f"\n  Using default: [cyan]{get_config().llm.ollama.model}[/cyan]")
                    console.print("  Override with: [bold]medulla use ollama --model <name>[/bold]")
            except Exception:
                pass

    set_active_provider(provider)

    if model:
        cfg = get_config()
        if provider == "ollama":
            cfg.llm.ollama.model = model
        elif provider == "anthropic":
            cfg.llm.anthropic.model = model
        elif provider == "bedrock":
            cfg.llm.bedrock.model = model
        save_config(cfg)
        console.print(f"[green]✓[/green] Provider: [bold]{provider}[/bold]  Model: [bold]{model}[/bold]")
    else:
        console.print(f"[green]✓[/green] Active provider set to [bold]{provider}[/bold]")
    console.print("  Run [bold]medulla status[/bold] to verify.")


# ── status ─────────────────────────────────────────────────────────────────────

@app.command()
def status():
    """Show provider, model, pending sources, and unindexed sessions."""
    from medulla.config import get_config
    from medulla.db.database import connect
    from medulla.semantic.store import get_pending_count, get_wiki_stats
    import glob, os

    cfg = get_config()
    active = cfg.llm.active

    console.print(f"\n[bold]Medulla status[/bold]")
    console.print(f"\n  [bold]LLM Provider[/bold]")
    console.print(f"    Active:   [cyan]{active}[/cyan]")
    if active == "bedrock":
        console.print(f"    Model:    {cfg.llm.bedrock.model}")
        console.print(f"    Profile:  {cfg.llm.bedrock.aws_profile}  Region: {cfg.llm.bedrock.aws_region}")
    elif active == "anthropic":
        console.print(f"    Model:    {cfg.llm.anthropic.model}")
        key_set = bool(os.environ.get("ANTHROPIC_API_KEY"))
        console.print(f"    API key:  {'[green]set[/green]' if key_set else '[red]not set[/red]'}")
    elif active == "ollama":
        console.print(f"    Model:    {cfg.llm.ollama.model}")
        console.print(f"    Host:     {cfg.llm.ollama.host}")

    conn = connect()

    # Wiki stats
    wiki_stats = get_wiki_stats(conn)
    console.print(f"\n  [bold]Wiki (semantic layer)[/bold]")
    console.print(f"    Pages:    {wiki_stats['total']} total")
    for page_type, count in wiki_stats.get("by_type", {}).items():
        console.print(f"              {count} {page_type}s")

    # Pending ingests (raw/ files not yet processed)
    pending = get_pending_count(conn)
    raw_dir = cfg.wiki_path / "raw"
    raw_files = [f for f in raw_dir.iterdir() if f.is_file() and f.name != "url-references.md"] if raw_dir.exists() else []
    # Cross-check: only count pending entries where the raw/ file still exists
    valid_pending = conn.execute("""
        SELECT COUNT(*) FROM pending_ingests WHERE status = 'queued'
    """).fetchone()[0]
    console.print(f"\n  [bold]raw/ (intake queue)[/bold]")
    console.print(f"    Files:    {len(raw_files)} in raw/")
    if valid_pending:
        console.print(f"    Queued:   [yellow]{valid_pending} awaiting processing[/yellow]")
        console.print("    Run [bold]medulla ingest[/bold] to process them.")
    else:
        console.print(f"    Queued:   none — all processed")

    # Sessions on disk vs indexed
    from medulla.episodic.scanner import CLAUDE_PROJECTS_DIR, is_subagent_file
    all_jsonl = list(CLAUDE_PROJECTS_DIR.rglob("*.jsonl")) if CLAUDE_PROJECTS_DIR.exists() else []
    session_files = [f for f in all_jsonl if not is_subagent_file(f)]
    indexed = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()[0]
    agents_indexed = conn.execute("SELECT COUNT(*) FROM agent_sessions").fetchone()[0]
    console.print(f"\n  [bold]Sessions[/bold]")
    console.print(f"    Indexed:  {indexed} sessions, {agents_indexed} subagents")
    unindexed = len(session_files) - indexed
    if unindexed > 0:
        console.print(f"    On disk:  {len(session_files)} session files ({unindexed} not yet indexed — run [bold]medulla scan[/bold])")
    else:
        console.print(f"    On disk:  {len(session_files)} session files — all indexed ✓")


# ── ingest ─────────────────────────────────────────────────────────────────────

@app.command()
def ingest(
    source: Annotated[Optional[str], typer.Argument(help="File path or URL. Omit to process everything in raw/")] = None,
    title: Annotated[Optional[str], typer.Option("--title", "-t")] = None,
    scope: Annotated[str, typer.Option("--scope")] = "personal",
    force: Annotated[bool, typer.Option("--force", "-f", help="Re-ingest even if already processed")] = False,
    streaming: Annotated[bool, typer.Option("--streaming", help="Stream raw tokens (limits output to 4096 tokens — use for small sources or debugging only)")] = False,
):
    """Ingest sources into the semantic wiki via raw/.

    No args: discover new files in raw/ + process all queued.
    With path/URL: copy/fetch to raw/ then process immediately.
    --force: re-ingest even if this source was previously processed.
    --streaming: show raw LLM tokens as they arrive (caps output at 4096 tokens).
    """
    from pathlib import Path
    from medulla.db.database import connect
    from medulla.config import get_config
    from medulla.semantic.ingest import intake_to_raw, discover_raw, process_pending

    conn = connect()
    cfg = get_config()
    wiki_path = cfg.wiki_path

    def _get_provider():
        try:
            from medulla.llm import get_provider
            return get_provider()
        except Exception as e:
            return None, str(e)

    provider_result = _get_provider()
    has_provider = not isinstance(provider_result, tuple)

    if source:
        # Intake to raw/ first (copy/fetch)
        with console.status(f"Copying to raw/: {source}"):
            try:
                raw_path = intake_to_raw(conn, wiki_path, source, title, force=force)
                console.print(f"[dim]→ raw/{raw_path.name}[/dim]")
            except Exception as e:
                console.print(f"[red]✗ Failed: {e}[/red]")
                raise typer.Exit(1)

        if not has_provider:
            console.print(f"[yellow]⚠[/yellow]  No LLM provider — queued in raw/")
            console.print(f"  Configure: [bold]medulla use bedrock[/bold]  then run [bold]medulla ingest[/bold]")
            return
    else:
        # Discover any files dropped in raw/ (Obsidian Clipper, manual)
        new = discover_raw(wiki_path, conn)
        if new:
            console.print(f"[dim]Discovered {len(new)} new file(s) in raw/[/dim]")

        if not has_provider:
            from medulla.semantic.store import get_pending_count
            n = get_pending_count(conn)
            console.print(f"[yellow]⚠[/yellow]  No LLM provider — {n} file(s) queued in raw/")
            console.print(f"  Configure: [bold]medulla use bedrock[/bold]  then run [bold]medulla ingest[/bold]")
            return

    # Process all queued files with live streaming output
    from medulla.semantic.store import get_pending_count
    n = get_pending_count(conn)
    if n == 0:
        console.print("[dim]Nothing queued to process.[/dim]")
        return

    console.print(f"Processing {n} queued file(s)...\n")

    on_token = None
    if streaming:
        console.print(
            "[yellow]⚠ Streaming mode:[/yellow] output capped at 4096 tokens per call. "
            "Use for small sources or debugging only.\n"
        )
        def on_token(text: str) -> None:  # pragma: no cover
            print(text, end="", flush=True)

    results = process_pending(wiki_path, conn, provider_result, scope=scope, on_token=on_token)
    if streaming:
        print()  # pragma: no cover — newline after streamed output
    for r in results:
        name = Path(r["source_path"]).name
        if "error" in r:
            console.print(f"\n[red]✗[/red] {name}: {r['error']}")
        else:
            console.print(f"\n[green]✓[/green] {name} → {r['total_pages']} pages "
                          f"({', '.join(r['concepts'] + r['entities']) or 'source only'})")


# ── wiki subcommands ───────────────────────────────────────────────────────────

wiki_app = typer.Typer(help="Wiki management commands.")
app.add_typer(wiki_app, name="wiki")

statusline_app = typer.Typer(help="Claude Code statusline: context bar, and the window size autohandoff reads.")
app.add_typer(statusline_app, name="statusline")


@statusline_app.command(name="setup")
def statusline_setup(
    yes: Annotated[bool, typer.Option("--yes", help="Apply without asking")] = False,
    dry_run: Annotated[bool, typer.Option("--dry-run", help="Only say what would change")] = False,
    tap: Annotated[bool, typer.Option("--tap", help="Install only the launcher, and print the line for your own script")] = False,
    target: Annotated[str, typer.Option("--target", help="Target harness: claude | gemini")] = "claude",
):
    """Add medulla's statusline, or wrap yours so it keeps its output; settings.json is backed up first."""
    from medulla import statusline_setup as sl

    if tap:
        sl.install_launcher()
        console.print("Add this line where your statusline script has read its JSON into $input:\n"
                      + sl.tap_line(), markup=False, highlight=False, soft_wrap=True)
        return
    p = sl.plan(target=target)
    console.print(sl.describe(p), markup=False, highlight=False, soft_wrap=True)
    if p["mode"] == "present" or dry_run:
        return
    if not yes and not typer.confirm("Apply?"):
        raise typer.Exit(1)
    console.print(f"Done. statusLine command: {sl.apply(target=target)['command']}", markup=False, highlight=False, soft_wrap=True)


@statusline_app.command(name="undo")
def statusline_undo(
    target: Annotated[str, typer.Option("--target", help="Target harness: claude | gemini")] = "claude",
):
    """Remove medulla's statusline, or restore the one it wrapped."""
    from medulla import statusline_setup as sl

    console.print(sl.undo(target=target), markup=False, highlight=False, soft_wrap=True)


@wiki_app.command(name="list")
def wiki_list(
    page_type: Annotated[Optional[str], typer.Option("--type", "-t", help="source | concept | entity")] = None,
    limit: Annotated[int, typer.Option("--limit", "-n")] = 30,
):
    """List wiki pages."""
    from medulla.db.database import connect
    from medulla.semantic.store import list_wiki_pages

    conn = connect()
    rows = list_wiki_pages(conn, page_type=page_type, limit=limit)
    if not rows:
        console.print("[yellow]No wiki pages found. Run medulla ingest <source>[/yellow]")
        return

    table = Table(show_header=True, header_style="bold")
    table.add_column("Type", width=8)
    table.add_column("Slug", width=30)
    table.add_column("Title", width=40)
    table.add_column("Date", width=12, style="dim")
    for row in rows:
        table.add_row(row["type"], row["slug"][:30], row["title"][:40], (row["ingested_at"] or "")[:10])
    console.print(table)


@wiki_app.command(name="open")
def wiki_open():
    """Open the wiki vault in Obsidian."""
    from medulla.config import get_config
    wiki = get_config().wiki_path
    if not wiki.exists():
        console.print("[red]Wiki not found. Run medulla ingest first.[/red]")
        raise typer.Exit(1)
    subprocess.run(["open", "-a", "Obsidian", str(wiki)], check=False)
    console.print(f"[green]✓[/green] Opening {wiki} in Obsidian")


@wiki_app.command(name="lint")
def wiki_lint():
    """Check for broken links and orphaned pages."""
    from medulla.config import get_config
    from medulla.semantic.wiki import lint_wiki

    wiki_path = get_config().wiki_path
    report = lint_wiki(wiki_path)

    if "error" in report:
        console.print(f"[red]{report['error']}[/red]")
        return

    console.print(f"\n[bold]Wiki lint[/bold] — {report['total_pages']} pages")

    suggested = report.get("suggested_pages", [])
    if suggested:
        console.print(f"\n[dim]Suggested pages ({len(suggested)} linked but not yet created — ingest more sources to fill them):[/dim]")
        for link in suggested[:20]:
            console.print(f"  {link}", markup=False)
    else:
        console.print("[green]✓[/green] No forward references")

    if report["orphaned_pages"]:
        console.print(f"\n[yellow]Orphaned pages ({len(report['orphaned_pages'])}):[/yellow]")
        for slug in report["orphaned_pages"][:20]:
            console.print(f"  {slug}")
    else:
        console.print("[green]✓[/green] No orphaned pages")


@app.command()
def reset(
    all_data: Annotated[bool, typer.Option("--all", help="Also wipe raw/ and episodic sessions")] = False,
    yes: Annotated[bool, typer.Option("--yes", "-y", help="Skip confirmation")] = False,
):
    """Reset wiki state for a clean slate.

    Default: clears wiki pages (sources/concepts/entities), log, index.
    Keeps raw/ so your source files aren't lost.
    --all: also clears raw/, episodic sessions, and agent sessions.
    """
    from medulla.config import get_config
    from medulla.db.database import connect
    import shutil

    cfg = get_config()
    wiki = cfg.wiki_path

    what = "wiki pages, index.md, log.md (raw/ preserved)"
    if all_data:
        what = "ALL wiki data including raw/, episodic sessions, agent sessions"

    if not yes:
        console.print(f"[yellow]⚠[/yellow]  This will delete: {what}")
        console.print(f"  Wiki path: [dim]{wiki}[/dim]")
        typer.confirm("Continue?", abort=True)

    conn = connect()

    # Always clear wiki layer
    conn.execute("DELETE FROM wiki_pages")
    conn.execute("DELETE FROM pending_ingests")
    conn.commit()

    for subdir in ["sources", "concepts", "entities"]:
        d = wiki / subdir
        if d.exists():
            shutil.rmtree(d)

    for f in ["index.md", "log.md"]:
        p = wiki / f
        if p.exists():
            p.unlink()

    if all_data:
        raw = wiki / "raw"
        if raw.exists():
            shutil.rmtree(raw)
        conn.execute("DELETE FROM sessions")
        conn.execute("DELETE FROM session_chunks")
        conn.execute("DELETE FROM agent_sessions")
        conn.execute("DELETE FROM tool_events")
        conn.commit()

    console.print("[green]✓[/green] Reset complete.")
    if not all_data:
        console.print("  raw/ preserved — run [bold]medulla ingest[/bold] to re-process sources.")


def main():
    app()
