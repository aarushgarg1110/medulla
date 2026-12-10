"""Which terminal a session is in, and how each adapter opens the next part beside it. A fake runner
stands in for tmux, osascript and ps, so this runs anywhere; the live checks are a manual script."""
from types import SimpleNamespace

import pytest

from medulla import terminals as t


class Runner:
    """Records each command; answers by program, with osascript answered by which script it got."""

    def __init__(self, answers=None):
        self.calls, self.answers = [], answers or {}

    def __call__(self, cmd, input=None, **kw):
        self.calls.append((cmd, input))
        key = cmd[0]
        if key == "osascript":
            key = next((k for k in self.answers if k.startswith("osa:") and k[4:] in (input or "")), "osa")
        out = self.answers.get(key, "")
        if callable(out):
            out = out(cmd)
        rc, text = (out if isinstance(out, tuple) else (0, out))
        return SimpleNamespace(returncode=rc, stdout=text, stderr="boom" if rc else "")


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    monkeypatch.setattr(t, "_sleep", lambda s: None)
    monkeypatch.setattr(t, "_display_asleep", lambda: False)


@pytest.mark.parametrize("env,platform,kind", [
    ({"TMUX": "/tmp/tmux-1/default,1,0", "TERM_PROGRAM": "ghostty"}, "darwin", "tmux"),
    ({"TMUX": "/tmp/tmux-1/default,1,0"}, "linux", "tmux"),
    ({"REX_BLOCK": "block:abc", "TERM_PROGRAM": "rex"}, "darwin", "rex"),
    ({"TERM_PROGRAM": "rex"}, "linux", "rex"),
    ({"REX_BLOCK": "block:abc", "MEDULLA_TERMINAL": "print"}, "darwin", "print"),
    ({"TERM_PROGRAM": "ghostty"}, "darwin", "ghostty"),
    ({"TERM_PROGRAM": "iTerm.app"}, "darwin", "iterm"),
    ({"TERM_PROGRAM": "Apple_Terminal"}, "darwin", "terminal"),
    ({"TERM_PROGRAM": "vscode"}, "darwin", "print"),
    ({"TERM_PROGRAM": "ghostty"}, "linux", "print"),
    ({"TERM_PROGRAM": "ghostty", "MEDULLA_TERMINAL": "print"}, "darwin", "print"),
    ({"CLAUDE_PLUGIN_OPTION_TERMINAL": "tmux"}, "darwin", "tmux"),
])
def test_detect(monkeypatch, env, platform, kind):
    monkeypatch.setattr(t.sys, "platform", platform)
    assert t.detect(env) == kind


def test_pane_command_runs_the_line_in_a_login_shell_and_keeps_one():
    cmd = t.pane_command("claude -n x", {"SHELL": "/bin/zsh"}, cwd="/w d")
    assert cmd == "/bin/zsh -lic 'cd '\"'\"'/w d'\"'\"' && claude -n x; exec /bin/zsh -l'"


def test_tmux_splits_this_sessions_own_pane_and_can_close_the_new_one():
    r = Runner({"tmux": "%7\n"})
    detail, close = t.tmux_open("echo hi", "/w", {"TMUX_PANE": "%3", "SHELL": "/bin/sh"}, r)
    assert detail == "split the tmux pane"
    assert r.calls[0][0][:9] == ["tmux", "split-window", "-h", "-P", "-F", "#{pane_id}", "-c", "/w", "-t"]
    assert r.calls[0][0][9] == "%3"
    close()
    assert r.calls[-1][0] == ["tmux", "kill-pane", "-t", "%7"]
    with pytest.raises(RuntimeError):
        t.tmux_open("echo hi", "/w", {}, Runner({"tmux": (1, "")}))


LISTING = "w1\tt1\tp1\t✳ fooPart3\t/w\nw1\tt2\tp2\tother\t/x\n"


def test_ghostty_finds_the_pane_by_title_and_splits_it_right_when_alone():
    r = Runner({"osa:repeat with w in windows": LISTING, "osa:new surface configuration": "p9"})
    detail, close = t.ghostty_open("echo hi", "/w", {"SHELL": "/bin/sh"}, r, title="fooPart3")
    assert detail == "split right of Ghostty pane p1" and r.calls[-1][0][2:5] == ["p1", "right", "/w"]
    close()
    assert r.calls[-1][0][2] == "p9" and "close" in r.calls[-1][1]          # the new pane, not this one


def test_find_pane_breaks_a_title_tie_by_directory_and_never_guesses():
    panes = [dict(window="w", tab="t", id="a", title="✳ foo", cwd="/one"),
             dict(window="w", tab="t", id="b", title="foo", cwd="/two")]
    assert t.find_pane(panes, "foo", "/two")["id"] == "b" and t.split_direction(panes, panes[0]) == "down"
    with pytest.raises(LookupError):
        t.find_pane(panes, "foo")
    with pytest.raises(LookupError):
        t.find_pane(panes, "bar")


def test_a_sleeping_display_is_woken_or_reported(monkeypatch):
    states = iter([True, True, False])
    monkeypatch.setattr(t, "_display_asleep", lambda: next(states))
    r = Runner()
    assert t.wake_display(r) is True and r.calls[0][0][0] == "caffeinate"
    monkeypatch.setattr(t, "_display_asleep", lambda: True)
    clock = iter([0.0, 10.0])
    monkeypatch.setattr(t, "_clock", lambda: next(clock))
    with pytest.raises(RuntimeError):
        t.wake_display(Runner())


def test_iterm_splits_the_session_on_this_processes_terminal():
    ps = iter(["123 ??", "45 ttys004"])
    r = Runner({"ps": lambda cmd: next(ps), "osa:sessions of t": "split"})
    assert t.iterm_open("echo hi", "/w", {"SHELL": "/bin/sh"}, r) == ("split the iTerm2 session on /dev/ttys004", None)
    assert r.calls[-1][0][2] == "/dev/ttys004"
    with pytest.raises(LookupError):
        t.iterm_open("x", "/w", {}, Runner({"ps": "1 ttys004", "osa:sessions of t": "none"}))
    with pytest.raises(RuntimeError):
        t.iterm_open("x", "/w", {}, Runner({"ps": ""}))


def test_terminal_app_opens_a_window_in_the_right_directory():
    r = Runner()
    assert t.terminal_open("echo hi", "/w d", {}, r) == ("opened a new Terminal window", None)
    assert r.calls[0][0][2] == "cd '/w d' && echo hi"


def test_osascript_failures_carry_the_apps_message():
    with pytest.raises(RuntimeError, match="boom"):
        t._osascript("x", runner=Runner({"osa": (1, "")}))


def test_claude_started_matches_the_part_not_its_wrapper_shells():
    out = "/bin/zsh -lic claude -n fooPart4 '/medulla:pickoff fooPart3'\nclaude -n fooPart4 /medulla:pickoff\n"
    assert t.claude_started("fooPart4", Runner({"ps": out}))() is True
    assert t.claude_started("fooPart4", Runner({"ps": out.splitlines()[0]}))() is False
    # Amygdala-wrapped form inserts --settings JSON (with spaces/quotes) before -n <next>
    wrapped = (
        "claude --settings '{\"remoteControlAtStartup\":false,\"hooks\":"
        "{\"SessionStart\":[{\"hooks\":[{\"command\":\"AMYGDALA_DIR='/a' '/b' note\"}]}]}}' "
        "-n fooPart4 '/medulla:pickoff fooPart3'"
    )
    assert t.claude_started("fooPart4", Runner({"ps": wrapped}))() is True
    assert t.claude_started("fooPart4", Runner({"ps": "/Users/dev/.local/bin/claude --settings {} -n fooPart4"}))() is True
    # Rejects near-miss names, other binaries, wrapper shells, and bare binary
    assert t.claude_started("fooPart4", Runner({"ps": "claude --settings {} -n fooPart40 /medulla:pickoff"}))() is False
    assert t.claude_started("fooPart4", Runner({"ps": "python -n fooPart4"}))() is False
    assert t.claude_started("fooPart4", Runner({"ps": f"/bin/zsh -lic {wrapped}"}))() is False
    assert t.claude_started("fooPart4", Runner({"ps": "claude\n"}))() is False


def test_open_beside_reports_running_failed_or_printed(monkeypatch):
    ok, detail = t.open_beside("echo hi", "/w", "foo", lambda: True, env={"MEDULLA_TERMINAL": "print"})
    assert ok and detail == "run in a new terminal: cd /w && echo hi"
    ok, detail = t.open_beside("echo hi", "/w", "foo", lambda: True, env={"MEDULLA_TERMINAL": "tmux"},
                               runner=Runner())
    assert ok and "split the tmux pane; running in" in detail
    ok, detail = t.open_beside("echo hi", "/w", "foo", lambda: True, env={"MEDULLA_TERMINAL": "tmux"},
                               runner=Runner({"tmux": (1, "")}))
    assert not ok and "Run it yourself: cd /w && echo hi" in detail
    clock = iter([0.0, 11.0])
    monkeypatch.setattr(t, "_clock", lambda: next(clock))
    ok, detail = t.open_beside("echo hi", "/w", "foo", lambda: False, env={"MEDULLA_TERMINAL": "tmux"},
                               runner=Runner())
    assert not ok and "did not start within 10 s" in detail


def test_a_part_that_never_starts_has_its_pane_closed_where_it_can_be(monkeypatch):
    """A pane whose claude never runs is dead weight (Ghostty's "terminal failed to initialize"); close it
    where the adapter knows exactly which pane it made, and say so either way."""
    monkeypatch.setattr(t, "_clock", iter([0.0, 11.0, 0.0, 11.0, 0.0, 11.0]).__next__)
    r = Runner({"tmux": "%7"})
    ok, detail = t.open_beside("x", "/w", "f", lambda: False, env={"MEDULLA_TERMINAL": "tmux"}, runner=r)
    assert not ok and "did not start within 10 s; closed it. Run it yourself: cd /w && x" in detail
    assert r.calls[-1][0] == ["tmux", "kill-pane", "-t", "%7"]
    r = Runner({"tmux": lambda cmd: (1, "") if cmd[1] == "kill-pane" else (0, "%7")})
    ok, detail = t.open_beside("x", "/w", "f", lambda: False, env={"MEDULLA_TERMINAL": "tmux"}, runner=r)
    assert not ok and "; could not close it: " in detail
    ok, detail = t.open_beside("x", "/w", "f", lambda: False, env={"MEDULLA_TERMINAL": "terminal"}, runner=Runner())
    assert not ok and "did not start within 10 s; it is still open. Run it yourself" in detail


def test_a_sleeping_display_is_woken_for_the_macos_apps_but_not_for_tmux(monkeypatch):
    woken = []
    monkeypatch.setattr(t, "wake_display", lambda runner: woken.append(1) or True)
    ok, detail = t.open_beside("x", "/w", "f", lambda: True, env={"MEDULLA_TERMINAL": "terminal"}, runner=Runner())
    assert ok and detail.startswith("opened a new Terminal window, display woken")
    t.open_beside("x", "/w", "f", lambda: True, env={"MEDULLA_TERMINAL": "tmux"}, runner=Runner())
    t.open_beside("x", "/w", "f", lambda: True, env={"MEDULLA_TERMINAL": "rex"},
                  runner=Runner({"rex": '{"block_ids": ["block:1234567890"]}'}))
    assert woken == [1]


def test_a_display_that_cannot_wake_says_why_and_gives_the_command(monkeypatch):
    def lid_closed(runner):
        raise RuntimeError("the display is asleep and did not wake within 5 s")
    monkeypatch.setattr(t, "wake_display", lid_closed)
    ok, detail = t.open_beside("x", "/w", "f", lambda: True, env={"MEDULLA_TERMINAL": "ghostty"}, runner=Runner())
    assert not ok and "did not wake" in detail and "Run it yourself: cd /w && x" in detail


# ── Antigravity / Gemini CLI support ──────────────────────────────────────────

def test_agy_started_matches_agy_process_not_wrapper_shells():
    out = ("/bin/zsh -lic agy -i '/pickoff introToNeon opened automatically'\n"
           "/Users/dev/.local/bin/agy -i /pickoff introToNeon opened automatically\n")
    assert t.agy_started("introToNeon", Runner({"ps": out}))() is True
    assert t.agy_started("introToNeon", Runner({"ps": out.splitlines()[0]}))() is False
    assert t.agy_started("other", Runner({"ps": out}))() is False
    # Amygdala-wrapped form inserts --settings JSON before -i
    wrapped = "agy --settings '{\"foo\":true}' -i /pickoff introToNeon opened automatically"
    assert t.agy_started("introToNeon", Runner({"ps": wrapped}))() is True
    assert t.agy_started("introToNeon", Runner({"ps": f"/bin/zsh -lic {wrapped}"}))() is False
    assert t.agy_started("introToNeon", Runner({"ps": "agy --settings {} /pickoff introToNeon"}))() is False
    assert t.agy_started("introToNeon", Runner({"ps": "python -i /pickoff introToNeon"}))() is False


def test_ghostty_find_pane_falls_back_to_agy_title_with_cwd_tiebreak():
    panes = [dict(window="w", tab="t", id="a", title="✳ claudeSession", cwd="/one"),
             dict(window="w", tab="t", id="b", title="agy", cwd="/one"),
             dict(window="w", tab="t", id="c", title="agy -c", cwd="/two"),
             dict(window="w", tab="t", id="d", title="agy-docs", cwd="/three")]
    assert t.find_pane(panes, "introToNeon", "/two", fallback_title="agy")["id"] == "c"
    # "agy-docs" does not match fallback_title="agy" (needs exact or "agy " prefix)
    two_non_agy = [panes[0], panes[3]]
    with pytest.raises(LookupError):
        t.find_pane(two_non_agy, "introToNeon", fallback_title="agy")
    with pytest.raises(LookupError):
        t.find_pane(panes, "introToNeon", fallback_title="agy")
    r = Runner({"osa:repeat with w in windows": "w1\tt1\tp2\tagy -c\t/w\n", "osa:new surface configuration": "p9"})
    detail, _ = t.ghostty_open("agy -i '/pickoff introToNeon'", "/w", {"SHELL": "/bin/sh"}, r,
                               title="introToNeon", fallback_title="agy")
    assert detail == "split right of Ghostty pane p2"


def test_ghostty_find_pane_falls_back_to_unique_cwd_or_lone_pane():
    shell_panes = [dict(window="w", tab="t", id="a", title="/Users/dev/code/a", cwd="/Users/dev/code/a"),
                   dict(window="w", tab="t", id="b", title="/Users/dev/code/b", cwd="/Users/dev/code/b")]
    # Unique cwd match when shell title overrides agy title
    assert t.find_pane(shell_panes, "introToNeon", "/Users/dev/code/b", fallback_title="agy")["id"] == "b"
    # Ambiguous cwd (two panes in same dir) or unmatched cwd with >1 pane never guesses
    same_dir = [dict(window="w", tab="t", id="a", title="/w", cwd="/w"),
                dict(window="w", tab="t", id="b", title="/w", cwd="/w")]
    with pytest.raises(LookupError):
        t.find_pane(same_dir, "introToNeon", "/w", fallback_title="agy")
    with pytest.raises(LookupError):
        t.find_pane(shell_panes, "introToNeon", "/elsewhere", fallback_title="agy")
    # Single open Ghostty pane falls back even if workspace cwd differs from shell pane cwd
    assert t.find_pane([shell_panes[0]], "introToNeon", "/Users/dev", fallback_title="agy")["id"] == "a"
    assert t.find_pane([shell_panes[0]], "introToNeon", fallback_title="agy")["id"] == "a"
    # Strict when fallback_title is None (Claude always sets its pane title)
    with pytest.raises(LookupError):
        t.find_pane([shell_panes[0]], "introToNeon", "/Users/dev/code/a")


# ── Rex terminal support ──────────────────────────────────────────────────────

def test_rex_splits_right_beside_rex_block_and_closes_on_cleanup():
    r = Runner({"rex": '{"block_ids": ["block:01a25b61-abcd"]}'})
    detail, close = t.rex_open("agy -i '/pickoff foo'", "/w",
                               {"REX_BLOCK": "block:ANCHOR", "SHELL": "/bin/zsh"}, r)
    assert detail == "split right of Rex pane block:01a25b61"
    cmd = r.calls[0][0]
    assert cmd[:9] == ["rex", "split", "--split=right", "-c", "/w", "--focus=false", "--shell=none", "--json", "-b"]
    assert cmd[9] == "block:ANCHOR"
    assert cmd[10:] == ["--", "/bin/zsh", "-lic", "agy -i '/pickoff foo'; exec /bin/zsh -l"]
    close()
    assert r.calls[-1][0] == ["rex", "block", "close", "block:01a25b61-abcd"]


def test_rex_open_handles_no_anchor_and_errors(monkeypatch):
    # Without REX_BLOCK, omits -b and falls back to /bin/zsh
    r = Runner({"rex": '{"block_ids": ["block:NOANCHOR"]}'})
    t.rex_open("echo hi", "/w", {}, r)
    assert "-b" not in r.calls[0][0]

    # Non-zero exit on split
    with pytest.raises(RuntimeError, match="boom"):
        t.rex_open("echo hi", "/w", {}, Runner({"rex": (1, "")}))

    # Malformed JSON or missing block_ids
    with pytest.raises(RuntimeError, match="unexpected rex split output"):
        t.rex_open("echo hi", "/w", {}, Runner({"rex": "{}"}))

    # Close failure surfaces cleanly through open_beside timeout
    monkeypatch.setattr(t, "_clock", iter([0.0, 11.0]).__next__)
    bad_close = Runner({"rex": lambda cmd: (1, "") if cmd[1:3] == ["block", "close"] else (0, '{"block_ids": ["block:DEAD"]}')})
    ok, detail = t.open_beside("x", "/w", "f", lambda: False, env={"MEDULLA_TERMINAL": "rex"}, runner=bad_close)
    assert not ok and "; could not close it: boom" in detail

