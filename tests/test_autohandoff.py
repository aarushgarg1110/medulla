"""autohandoff: when it asks for the handoff, when it opens the next part, how it sizes the window,
and that it does nothing at all until the user turns it on."""
import io
import json
import os
import subprocess
from pathlib import Path

import pytest

from medulla import autohandoff as ah

ROOT = Path(__file__).resolve().parents[1]
REPORT = "## 4. Immediate next action\nShip the PR."


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDULLA_DIR", str(tmp_path / "medulla"))
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "claude"))
    monkeypatch.setenv("ANTIGRAVITY_CONFIG_DIR", str(tmp_path / "agy"))
    for k in ("MEDULLA_AUTOHANDOFF", "MEDULLA_AUTOHANDOFF_AT", "MEDULLA_CONTEXT_WINDOW",
              "CLAUDE_PLUGIN_OPTION_AUTOHANDOFF", "CLAUDE_PLUGIN_OPTION_AUTOHANDOFF_AT",
              "CLAUDE_PLUGIN_OPTION_CONTEXT_WINDOW", "CLAUDE_CODE_SESSION_ID",
              "ANTIGRAVITY_CONVERSATION_ID", "ANTIGRAVITY_APP_DATA_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setattr(ah, "_sleep", lambda s: None)
    return tmp_path


def transcript(home, tokens, title="fooPart3", last="assistant", sidechain_tokens=None):
    rows = [{"type": "custom-title", "customTitle": title}] if title else []
    rows.append({"type": "user", "message": {"role": "user", "content": "go"}})
    if sidechain_tokens:
        rows.append({"type": "assistant", "isSidechain": True,
                     "message": {"usage": {"input_tokens": sidechain_tokens}}})
    if last == "assistant":
        rows.append({"type": "assistant", "message": {"usage": {
            "input_tokens": 10, "cache_creation_input_tokens": 0, "cache_read_input_tokens": tokens - 10}}})
    p = home / "t.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


def stop(home, tokens, **kw):
    return {"hook_event_name": "Stop", "session_id": "s1", "transcript_path": transcript(home, tokens), **kw}


def logged(home):
    return [json.loads(line) for line in (home / "medulla" / "state" / "autohandoff.log.jsonl").read_text().splitlines()]


# ── sizing the window ─────────────────────────────────────────────────────────

def test_next_names():
    assert ah.next_names("fooPart3") == ("fooPart4", "fooPart3")
    assert ah.next_names("foo") == ("fooPart2", "foo")


def test_context_tokens_are_the_last_main_chain_request(home):
    assert ah.context_tokens(transcript(home, 120_000, sidechain_tokens=900_000)) == 120_000


def test_the_statusline_record_wins(home):
    (home / "medulla" / "state").mkdir(parents=True)
    (home / "medulla" / "state" / "s1.ctx.json").write_text(json.dumps({"size": 500_000}))
    assert ah.window_size("s1") == 500_000


def test_then_a_configured_size_then_the_settings_model(home, monkeypatch):
    assert ah.window_size("s1") == 200_000
    (home / "claude").mkdir()
    (home / "claude" / "settings.json").write_text(json.dumps({"model": "opus[1m]"}))
    assert ah.window_size("s1") == 1_000_000
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_CONTEXT_WINDOW", "400000")
    assert ah.window_size("s1") == 400_000


def test_more_than_200k_tokens_can_only_be_the_1m_window(home):
    assert ah.window_size("s1", tokens=250_000) == 1_000_000
    assert ah.window_size("s1", tokens=150_000) == 200_000


def test_context_line_says_the_handoff_is_automatic_near_the_threshold(home):
    assert ah.context_line("s1", transcript(home, 100_000, title=None)) == "[context] 50.0% of 200,000 tokens (100,000)"
    assert "autohandoff takes over at 93%" in ah.context_line("s1", transcript(home, 180_000))
    assert ah.context_line("s1", None) is None


def test_context_line_names_the_session_since_claude_cannot_see_its_title(home):
    p = transcript(home, 100_000)
    assert ah.context_line("s1", p) == "[context] 50.0% of 200,000 tokens (100,000) · this session: fooPart3"
    with open(p, "a") as fh:
        fh.write("\n" + json.dumps({"type": "custom-title", "customTitle": "barPart1"}))       # a later /rename
    assert ah.context_line("s1", p).endswith("· this session: barPart1")
    assert "this session" not in ah.context_line("s1", transcript(home, 100_000, title=None))


# ── the Stop decision ─────────────────────────────────────────────────────────

def test_the_threshold_says_where_it_came_from(home, monkeypatch):
    assert "threshold 93%, the default)" in ah.on_stop(stop(home, 190_000), spawn=None)["reason"]
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_AUTOHANDOFF_AT", "80")
    assert "autohandoff takes over at 80% (set in /config)" in ah.context_line("s1", transcript(home, 170_000))
    monkeypatch.setenv("MEDULLA_AUTOHANDOFF_AT", "1")
    out = ah.on_stop(stop(home, 100_000, session_id="s2"), spawn=None)
    assert "threshold 1%, from MEDULLA_AUTOHANDOFF_AT)" in out["reason"]


def test_below_the_threshold_nothing_happens(home):
    assert ah.on_stop(stop(home, 100_000), spawn=None) is None


def test_at_the_threshold_it_asks_for_the_handoff_once(home):
    out = ah.on_stop(stop(home, 190_000), spawn=None)
    assert out["decision"] == "block" and "95%" in out["reason"]
    assert ah.on_stop(stop(home, 190_000, last_assistant_message="still working"), spawn=None) is None


def test_the_report_opens_the_next_part(home):
    ah._mark("s1", "", "hook")
    calls = []

    def spawn(prev, nxt, event):
        calls.append((prev, nxt))
        return True, "opened"
    out = ah.on_stop(stop(home, 190_000, last_assistant_message=REPORT), spawn)
    assert calls == [("fooPart3", "fooPart4")] and "fooPart4: opened" in out["systemMessage"]
    assert ah.on_stop(stop(home, 195_000), spawn) is None            # this session already handed off


def test_an_unnamed_session_is_told_instead_of_guessed(home):
    ah._mark("s1", "", "user")
    ev = {"hook_event_name": "Stop", "session_id": "s1", "transcript_path": transcript(home, 10, title=None),
          "last_assistant_message": REPORT}
    assert "no /rename title" in ah.on_stop(ev, spawn=None)["systemMessage"]


def test_a_failed_open_is_reported(home):
    ah._mark("s1", "", "user")
    out = ah.on_stop(stop(home, 10, last_assistant_message=REPORT), lambda p, n, e: (False, "no terminal"))
    assert "could not open fooPart4: no terminal" in out["systemMessage"]
    assert "medulla nextpart --from fooPart3" in out["systemMessage"]


def test_the_open_is_recorded_before_it_is_attempted(home):
    ah._mark("s1", "", "hook")
    seen = {}

    def spawn(prev, nxt, event):
        seen["opening"] = json.loads(ah._opening("s1").read_text())
        seen["logged"] = logged(home)[-1]["action"]
        return True, "opened"
    ah.on_stop(stop(home, 190_000, last_assistant_message=REPORT, cwd="/work"), spawn)
    assert seen == {"opening": {"prev": "fooPart3", "next": "fooPart4", "cwd": "/work"}, "logged": "opening"}
    assert not ah._opening("s1").exists() and logged(home)[-1]["action"] == "spawn"


def test_a_spawn_that_raises_is_reported_not_swallowed(home):
    ah._mark("s1", "", "user")

    def spawn(prev, nxt, event):
        raise ValueError("no such tty")
    out = ah.on_stop(stop(home, 10, last_assistant_message=REPORT), spawn)
    assert "could not open fooPart4: ValueError: no such tty" in out["systemMessage"]
    assert not ah._opening("s1").exists()


def killed_mid_open(home):
    """The Mac sleeps with the lid closed and Claude kills the hook on wake: nothing after spawn runs."""
    ah._mark("s1", "", "hook")

    def spawn(prev, nxt, event):
        raise SystemExit
    with pytest.raises(SystemExit):
        ah.on_stop(stop(home, 10, last_assistant_message=REPORT, cwd="/work"), spawn)


def test_an_interrupted_open_is_reported_on_the_next_prompt(home, monkeypatch):
    killed_mid_open(home)
    monkeypatch.setattr(ah, "_running", lambda nxt: False)
    out = ah.on_prompt({"session_id": "s1", "prompt": "where is part 4?"})
    assert "opening fooPart4 was interrupted" in out["systemMessage"]
    assert "cd /work && claude -n fooPart4 '/medulla:pickoff fooPart3" in out["systemMessage"]
    assert "medulla nextpart --from fooPart3" in out["systemMessage"]
    assert out["hookSpecificOutput"]["additionalContext"] == out["systemMessage"]
    assert logged(home)[-1] == {**logged(home)[-1], "action": "spawn", "ok": False, "detail": "interrupted"}
    assert ah.on_prompt({"session_id": "s1", "prompt": "and now?"}) is None      # reported once


def test_an_interrupted_open_whose_part_did_start_is_confirmed_quietly(home, monkeypatch):
    killed_mid_open(home)
    monkeypatch.setattr(ah, "_running", lambda nxt: nxt == "fooPart4")
    assert ah.on_prompt({"session_id": "s1", "prompt": "hi"}) is None
    assert ah._spawned("s1").read_text() == "fooPart4" and logged(home)[-1]["ok"] is True


def test_running_means_the_next_part_process_exists(monkeypatch):
    from medulla import terminals
    monkeypatch.setattr(terminals, "claude_started", lambda nxt: lambda: nxt == "fooPart4")
    assert ah._running("fooPart4") and not ah._running("fooPart5")


# ── nextpart: open the next part by hand ──────────────────────────────────────

def this_session(home, monkeypatch, title="fooPart3", sid="s9"):
    """The Claude session the command runs in: CLAUDE_CODE_SESSION_ID and its transcript."""
    (home / "projects" / "p").mkdir(parents=True)
    rows = ([{"type": "custom-title", "customTitle": title}] if title else []) + [{"type": "user"}]
    (home / "projects" / "p" / f"{sid}.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
    monkeypatch.setattr("medulla.episodic.scanner.CLAUDE_PROJECTS_DIR", home / "projects")
    monkeypatch.setenv("CLAUDE_CODE_SESSION_ID", sid)


def test_nextpart_continues_this_session_and_marks_it_handed_off(home, monkeypatch):
    this_session(home, monkeypatch)
    calls = []
    ok, msg = ah.nextpart(spawn=lambda p, n, e: calls.append((p, n, e["cwd"])) or (True, "opened"))
    assert ok and msg == "fooPart4: opened" and calls == [("fooPart3", "fooPart4", os.getcwd())]
    assert ah._spawned("s9").read_text() == "fooPart4" and logged(home)[-1]["detail"] == "nextpart: opened"


def test_nextpart_from_another_session_leaves_this_one_alone(home, monkeypatch):
    this_session(home, monkeypatch)
    ok, msg = ah.nextpart("barPart1", spawn=lambda p, n, e: (True, "opened"))
    assert ok and msg == "barPart2: opened" and not ah._spawned("s9").exists()


def test_nextpart_dry_run_opens_nothing(home):
    ok, msg = ah.nextpart("fooPart3", dry_run=True, spawn=None)
    assert ok and msg.startswith("would run: cd ") and "claude -n fooPart4 '/medulla:pickoff fooPart3" in msg


def test_nextpart_without_a_title_says_how(home, monkeypatch):
    this_session(home, monkeypatch, title=None)
    ok, msg = ah.nextpart(spawn=None)
    assert not ok and "pass --from <title>" in msg
    monkeypatch.setattr("medulla.episodic.scanner.CLAUDE_PROJECTS_DIR", home / "nowhere")
    assert ah.current_session() == ("s9", None)


def test_a_failed_nextpart_is_reported_and_not_marked(home, monkeypatch):
    this_session(home, monkeypatch)
    ok, msg = ah.nextpart(spawn=lambda p, n, e: (False, "no terminal"))
    assert not ok and msg == "could not open fooPart4: no terminal" and not ah._spawned("s9").exists()


def test_an_unreadable_opening_record_is_ignored(home):
    ah._opening("s1").write_text("not json")
    assert ah.on_prompt({"session_id": "s1", "prompt": "hi"}) is None


def test_subagents_and_a_continued_stop_are_left_alone(home):
    assert ah.on_stop(stop(home, 199_000, agent_id="a1"), spawn=None) is None
    assert ah.on_stop(stop(home, 199_000, stop_hook_active=True), spawn=None) is None


def test_waiting_for_the_reply_gives_up_after_a_moment(home, monkeypatch):
    t = iter([0.0, 0.5, 2.0, 0.0])          # deadline, still waiting, past it; then the second call's deadline
    monkeypatch.setattr(ah, "_clock", lambda: next(t))
    assert ah.wait_for_reply(transcript(home, 10, last="user")) is False
    assert ah.wait_for_reply(transcript(home, 10)) is True


# ── how a handoff gets marked ─────────────────────────────────────────────────

def test_a_typed_handoff_marks_one_and_nonext_clears_it(home):
    ev = {"hook_event_name": "UserPromptSubmit", "session_id": "s1", "transcript_path": transcript(home, 50_000)}
    out = ah.on_prompt({**ev, "prompt": "/medulla:handoff focus on the tests"})
    assert (home / "medulla" / "state" / "s1.handoff").read_text() == "user"
    assert out["hookSpecificOutput"]["additionalContext"].startswith("[context] 25.0%")
    ah.on_prompt({**ev, "prompt": "/handoff nonext"})
    assert not (home / "medulla" / "state" / "s1.handoff").exists()


def test_a_handoff_claude_starts_through_the_skill_tool_is_marked(home):
    ah.on_skill({"tool_name": "Skill", "session_id": "s1", "tool_input": {"skill": "medulla:handoff"}})
    assert (home / "medulla" / "state" / "s1.handoff").read_text() == "skill"
    ah.on_skill({"tool_name": "Skill", "session_id": "s2", "tool_input": {"skill": "medulla:pickoff"}})
    assert not (home / "medulla" / "state" / "s2.handoff").exists()


def test_where_no_terminal_can_be_driven_the_command_is_printed(home, monkeypatch):
    monkeypatch.setenv("MEDULLA_TERMINAL", "print")
    ok, detail = ah.terminal_spawn("fooPart3", "fooPart4", {"cwd": "/work"})
    assert ok and detail == f"run in a new terminal: cd /work && {ah.launch_line('fooPart3', 'fooPart4')}"
    assert ah.launch_line("fooPart3", "fooPart4").startswith("claude -n fooPart4 '/medulla:pickoff fooPart3 ")


# ── off until turned on ───────────────────────────────────────────────────────

def _main(event):
    out = io.StringIO()
    ah.main(stdin=io.StringIO(json.dumps(event)), stdout=out)
    return out.getvalue()


def test_off_by_default_even_at_the_threshold(home):
    assert _main(stop(home, 199_000)) == ""


def test_turned_on_it_routes_each_event(home, monkeypatch):
    monkeypatch.setenv("CLAUDE_PLUGIN_OPTION_AUTOHANDOFF", "true")
    assert json.loads(_main(stop(home, 199_000)))["decision"] == "block"
    ev = {"hook_event_name": "UserPromptSubmit", "session_id": "s9", "prompt": "hi",
          "transcript_path": transcript(home, 10)}
    assert "[context]" in _main(ev)
    assert _main({"hook_event_name": "PostToolUse", "session_id": "s9", "tool_name": "Skill",
                  "tool_input": {"skill": "handoff"}}) == ""
    assert (home / "medulla" / "state" / "s9.handoff").exists()


def test_a_broken_event_never_blocks(home, monkeypatch):
    monkeypatch.setenv("MEDULLA_AUTOHANDOFF", "1")
    out = io.StringIO()
    ah.main(stdin=io.StringIO("not json"), stdout=out)
    assert out.getvalue() == ""


@pytest.mark.parametrize("value,runs", [(None, False), ("false", False), ("true", True), ("ON", True)])
def test_the_shell_gate_matches_the_option(home, value, runs):
    env = {k: v for k, v in os.environ.items() if k != "CLAUDE_PLUGIN_OPTION_AUTOHANDOFF"}
    env["CLAUDE_PLUGIN_ROOT"] = str(ROOT)
    if value is not None:
        env["CLAUDE_PLUGIN_OPTION_AUTOHANDOFF"] = value
    r = subprocess.run([str(ROOT / "hooks" / "autohandoff.sh")], input=json.dumps(stop(home, 199_000)),
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0 and (('"block"' in r.stdout) == runs)


def test_a_long_or_messy_transcript_is_read_from_its_tail(home, monkeypatch):
    """Real transcripts run to hundreds of MB: only the tail is read, and broken lines are skipped."""
    p = Path(transcript(home, 120_000))
    p.write_text("x" * 64 + "\n" + "not json\n" + json.dumps({"type": "assistant", "message": {"role": "assistant"}})
                 + "\n" + p.read_text())
    monkeypatch.setattr(ah, "_TAIL_BYTES", len(p.read_bytes()) - 10)
    assert ah.context_tokens(str(p)) == 120_000
    monkeypatch.setenv("MEDULLA_AUTOHANDOFF", "1")
    assert _main({"hook_event_name": "SessionStart", "session_id": "s1"}) == ""
    assert _main({}) == ""


# ── Antigravity / Gemini CLI support ──────────────────────────────────────────

def agy_transcript(home, tokens, reply="done", last="assistant"):
    rows = [{"step_index": 0, "type": "USER_INPUT", "content": "<USER_REQUEST>\ngo\n</USER_REQUEST>"}]
    if last == "assistant":
        rows.append({"step_index": 1, "type": "PLANNER_RESPONSE", "model": "gemini-4-neon-high",
                     "input_tokens": 100, "cache_read_tokens": tokens - 100, "content": reply})
    p = home / "agy_transcript.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in rows))
    return str(p)


def _write_ctx(home, sid, size=1_000_000, name="introToNeon"):
    sdir = home / "medulla" / "state"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / f"{sid}.ctx.json").write_text(json.dumps({"size": size, "name": name}))


def test_agy_context_tokens_and_reply_detection(home):
    p = agy_transcript(home, 250_000)
    assert ah.context_tokens(p) == 250_000
    assert ah.wait_for_reply(p) is True
    assert ah._reply_written(ah._entries(agy_transcript(home, 100, last="user"), tail=True)) is False


def test_agy_pre_invocation_injects_context_once_per_turn_and_marks_handoff(home, monkeypatch):
    monkeypatch.setenv("MEDULLA_AUTOHANDOFF", "true")
    _write_ctx(home, "c1", size=1_000_000, name="introToNeon")
    tp = agy_transcript(home, 300_000)
    ev = {"hookEventName": "PreInvocation", "conversationId": "c1", "transcriptPath": tp,
          "lastUserInput": "/handoff focus on tests", "initialNumSteps": 4, "invocationNum": 1}
    out = json.loads(_main(ev))
    msg = out["injectSteps"][0]["systemMessage"]["systemMessage"]
    assert msg == "[context] 30.0% of 1,000,000 tokens (300,000) · this session: introToNeon"
    assert (home / "medulla" / "state" / "c1.handoff").read_text() == "user"
    # Second invocation in same turn (same initialNumSteps) is deduped -> {}
    assert json.loads(_main({**ev, "invocationNum": 2})) == {}
    # Next turn (new initialNumSteps) injects again; without initialNumSteps, invocationNum > 1 skips
    assert "injectSteps" in json.loads(_main({**ev, "initialNumSteps": 7, "lastUserInput": "next"}))
    ev_no_steps = {"hookEventName": "PreInvocation", "conversationId": "c2", "transcriptPath": tp, "invocationNum": 2}
    assert json.loads(_main(ev_no_steps)) == {}


def test_agy_post_tool_use_marks_handoff_skill_and_returns_empty_json(home, monkeypatch):
    monkeypatch.setenv("MEDULLA_AUTOHANDOFF", "true")
    ev = {"hookEventName": "PostToolUse", "conversationId": "c1",
          "toolCall": {"name": "read_file", "args": {"Path": "/x/skills/handoff/SKILL.md"}}}
    assert json.loads(_main(ev)) == {}
    assert (home / "medulla" / "state" / "c1.handoff").read_text() == "skill"
    other = {"hookEventName": "PostToolUse", "conversationId": "c2",
             "toolCall": {"name": "read_file", "args": {"Path": "/x/README.md"}}}
    assert json.loads(_main(other)) == {}
    assert not (home / "medulla" / "state" / "c2.handoff").exists()


def test_agy_stop_nudges_with_continue_and_respects_continuation_and_reason(home, monkeypatch):
    monkeypatch.setenv("MEDULLA_AUTOHANDOFF", "true")
    assert ah.threshold("claude") == 93.0
    assert ah.threshold("gemini") == 45.0
    _write_ctx(home, "c1", size=1_000_000, name="introToNeon")
    # Below Gemini's 45% default -> silent; above 45% (46%) -> nudges before agy's ~50% compaction
    tp_low = agy_transcript(home, 440_000)
    ev_low = {"hookEventName": "Stop", "conversationId": "c0", "transcriptPath": tp_low,
              "terminationReason": "NO_TOOL_CALL", "continuationActive": False}
    _write_ctx(home, "c0", size=1_000_000, name="introToNeon")
    assert json.loads(_main(ev_low)) == {}
    # Near 45% (42% >= 0.9 * 45%): context_line announces the 45% threshold
    assert "autohandoff takes over at 45%" in ah.context_line("c0", agy_transcript(home, 420_000), harness="gemini")

    tp = agy_transcript(home, 460_000)
    ev = {"hookEventName": "Stop", "conversationId": "c1", "transcriptPath": tp,
          "terminationReason": "NO_TOOL_CALL", "continuationActive": False}
    out = json.loads(_main(ev))
    assert out["decision"] == "continue" and "46%" in out["reason"] and "45%" in out["reason"]
    # Already continuing or user canceled -> empty {}
    assert json.loads(_main({**ev, "conversationId": "c2", "continuationActive": True})) == {}
    assert json.loads(_main({**ev, "conversationId": "c3", "terminationReason": "USER_CANCELED"})) == {}


def test_agy_stop_opens_next_agy_pane_on_handoff_report(home, monkeypatch):
    monkeypatch.setenv("MEDULLA_AUTOHANDOFF", "true")
    _write_ctx(home, "c1", size=1_000_000, name="introToNeon")
    tp = agy_transcript(home, 950_000, reply=REPORT)
    ah._mark("c1", "", "hook")
    seen = []

    def spawn(prev, nxt, event):
        seen.append((prev, nxt, event.get("cwd")))
        return True, "split right of Ghostty pane p1"

    out = io.StringIO()
    ev = {"hookEventName": "Stop", "conversationId": "c1", "transcriptPath": tp, "cwd": "/work",
          "terminationReason": "NO_TOOL_CALL", "continuationActive": False}
    ah.main(stdin=io.StringIO(json.dumps(ev)), stdout=out, spawn=spawn)
    assert json.loads(out.getvalue()) == {}
    assert seen == [("introToNeon", "introToNeonPart2", "/work")]
    assert ah._spawned("c1").read_text() == "introToNeonPart2"

    # Interrupted gemini open checks agy_started and formats `agy -i` command
    ah._opening("c2").write_text(json.dumps({"prev": "introToNeon", "next": "introToNeonPart2",
                                             "cwd": "/work", "harness": "gemini"}))
    monkeypatch.setattr(ah, "_running", lambda nxt, prev="", harness="claude": False)
    notice = ah.interrupted("c2")
    assert "agy -i '/pickoff introToNeon " in notice


def test_agy_nextpart_uses_antigravity_conversation_id_and_agy_launch_line(home, monkeypatch):
    _write_ctx(home, "c9", size=1_000_000, name="introToNeon")
    monkeypatch.setenv("ANTIGRAVITY_CONVERSATION_ID", "c9")
    assert ah.current_session() == ("c9", "introToNeon")
    ok, msg = ah.nextpart(dry_run=True)
    assert ok and "agy -i '/pickoff introToNeon " in msg
    monkeypatch.setenv("MEDULLA_TERMINAL", "print")
    ok, detail = ah.terminal_spawn("introToNeon", "introToNeonPart2", {"cwd": "/work"}, harness="gemini")
    assert ok and "agy -i '/pickoff introToNeon " in detail


def test_config_toml_autohandoff_and_shell_hook_without_claude_plugin_root(home):
    cfg = home / "medulla" / "config.toml"
    cfg.parent.mkdir(parents=True)
    cfg.write_text("[autohandoff]\nenabled = true\nat = 85\n")
    assert ah.enabled() is True
    assert ah.threshold() == 85.0
    assert ah.threshold("gemini") == 85.0
    assert ah.threshold_source() == "from config.toml"

    # Corrupt config.toml fails open to default
    cfg.write_text("not toml = [")
    assert ah.enabled() is False and ah.threshold_source() == "the default"

    # Shell gate honors config.toml AND resolves root without CLAUDE_PLUGIN_ROOT
    cfg.write_text("[autohandoff]\nenabled = true\n")
    env = {k: v for k, v in os.environ.items()
           if k not in ("CLAUDE_PLUGIN_ROOT", "PLUGIN_ROOT", "MEDULLA_AUTOHANDOFF", "CLAUDE_PLUGIN_OPTION_AUTOHANDOFF")}
    env["MEDULLA_DIR"] = str(home / "medulla")
    _write_ctx(home, "c1", size=1_000_000, name="introToNeon")
    ev = {"hookEventName": "Stop", "conversationId": "c1", "transcriptPath": agy_transcript(home, 950_000),
          "terminationReason": "NO_TOOL_CALL"}
    r = subprocess.run([str(ROOT / "hooks" / "autohandoff.sh")], input=json.dumps(ev),
                       capture_output=True, text=True, env=env, timeout=60)
    assert r.returncode == 0 and json.loads(r.stdout)["decision"] == "continue"

    # Explicit MEDULLA_AUTOHANDOFF=false overrides config.toml in shell gate too
    r_off = subprocess.run([str(ROOT / "hooks" / "autohandoff.sh")], input=json.dumps(ev),
                           capture_output=True, text=True, env={**env, "MEDULLA_AUTOHANDOFF": "false"}, timeout=60)
    assert r_off.returncode == 0 and r_off.stdout == ""


def test_agy_pre_invocation_auto_renames_on_pickoff_launch_prompt(home, monkeypatch):
    monkeypatch.setenv("MEDULLA_AUTOHANDOFF", "true")
    renamed = []
    g = ah.harnesses.get("gemini")
    monkeypatch.setattr(ah.harnesses, "HARNESSES", {
        **ah.harnesses.HARNESSES,
        "gemini": ah.harnesses.Harness(**{**g.__dict__, "rename_session": lambda sid, title: renamed.append((sid, title)) or True}),
    })
    tp = agy_transcript(home, 10_000)
    prompt = "/pickoff foo opened automatically: restate (suggest `/rename fooPart2`)"
    ev = {"hookEventName": "PreInvocation", "conversationId": "c-new", "transcriptPath": tp,
          "lastUserInput": prompt, "initialNumSteps": 0, "invocationNum": 1}
    _main(ev)
    assert renamed == [("c-new", "fooPart2")]
    # Non-pickoff prompts do not trigger rename
    ev2 = {**ev, "conversationId": "c-other", "lastUserInput": "just a normal question"}
    _main(ev2)
    assert renamed == [("c-new", "fooPart2")]
