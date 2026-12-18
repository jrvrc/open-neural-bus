"""Strict allowlist shell execution kernel for the ONB DevOps bundle.

Only vetted read-only binaries (``git``, ``df``, ``uptime``, ``ls``, ``whoami``)
and an explicit per-binary flag allowlist are executable.  Pipes, redirects,
subshells, chained operators, and unapproved commands raise
:class:`SecurityViolation` **before** ``subprocess.run`` can be called.
"""

from __future__ import annotations

import re
import shlex
import subprocess
from dataclasses import dataclass
from typing import Any, Optional, Sequence

ALLOWED_BINARIES = frozenset({"git", "df", "uptime", "ls", "whoami"})

# Explicit accepted flag tokens per binary (strict allowlist, not a blocklist).
ALLOWED_FLAGS: dict[str, frozenset[str]] = {
    "git": frozenset({"-n", "--oneline", "--short", "-s"}),
    "df": frozenset({"-h"}),
    "uptime": frozenset(),
    "ls": frozenset({
        "-l", "-a", "-la", "-al", "-1", "-h", "-lh", "-hl", "-lah", "-alh",
        "-lha", "-hla", "-ah", "-ha", "-l1", "-1l",
    }),
    "whoami": frozenset(),
}

# Raw shell metacharacters / control operators are rejected anywhere in input.
_FORBIDDEN_RAW = (
    "|", ">", "<", "`", "$(", ";", "&&", "||", "&", "\n", "\r", "\x00",
    "(", ")", "{", "}", "$", "\t",
)
_FORBIDDEN_SUBSTRINGS = ("$(", "${", "\\n", "\\r")

MAX_COMMAND_CHARS = 512


class SecurityViolation(RuntimeError):
    """Raised when a command violates the shell allowlist or containment rules."""

    def __init__(self, message: str, *, command: str = "", reason: str = "blocked") -> None:
        self.command = command
        self.reason = reason
        super().__init__(message)


class ShellError(RuntimeError):
    """Raised when an allowlisted command cannot be executed."""


@dataclass(frozen=True)
class ShellResult:
    command: str
    argv: tuple[str, ...]
    returncode: int
    stdout: str
    stderr: str

    @property
    def formatted(self) -> str:
        body = self.stdout.strip() or self.stderr.strip()
        return body

    def to_dict(self) -> dict[str, Any]:
        return {
            "command": self.command,
            "argv": list(self.argv),
            "returncode": self.returncode,
            "stdout": self.stdout,
            "stderr": self.stderr,
            "formatted": self.formatted,
        }


def _reject(message: str, command: str, reason: str) -> None:
    raise SecurityViolation(message, command=command, reason=reason)


def _check_raw(command: str) -> None:
    if not isinstance(command, str):
        _reject("command must be a string", str(command), "type")
    if not command.strip():
        _reject("empty command", command, "empty")
    if len(command) > MAX_COMMAND_CHARS:
        _reject(f"command exceeds {MAX_COMMAND_CHARS} characters", command, "length")
    for token in _FORBIDDEN_RAW:
        if token in command:
            _reject(
                f"shell metacharacter/operator {token!r} is forbidden",
                command, "metacharacter",
            )
    for token in _FORBIDDEN_SUBSTRINGS:
        if token in command:
            _reject(f"shell expansion {token!r} is forbidden", command, "metacharacter")
    if "\\" in command:
        _reject("backslash escapes are forbidden", command, "metacharacter")


def _validate_git(args: Sequence[str], original: str) -> None:
    if not args:
        _reject("git requires an allowlisted subcommand (status or log)", original, "flags")
    sub = args[0]
    rest = list(args[1:])
    if sub == "status":
        for tok in rest:
            if tok in ("--short", "-s"):
                continue
            _reject(f"git status flag {tok!r} is not allowlisted", original, "flags")
        return
    if sub == "log":
        after_n = False
        seen_n = False
        for tok in rest:
            if after_n:
                if not re.fullmatch(r"[1-9]\d{0,3}", tok):
                    _reject(
                        f"git log -n expects a positive integer, got {tok!r}",
                        original, "flags",
                    )
                after_n = False
                seen_n = True
                continue
            if tok == "-n":
                after_n = True
                continue
            if tok.startswith("--max-count="):
                if not re.fullmatch(r"--max-count=[1-9]\d{0,3}", tok):
                    _reject(f"invalid git log flag {tok!r}", original, "flags")
                seen_n = True
                continue
            if tok == "--oneline":
                continue
            _reject(f"git log flag {tok!r} is not allowlisted", original, "flags")
        if after_n:
            _reject("git log -n requires a count", original, "flags")
        if not seen_n:
            _reject("git log requires -n <count>", original, "flags")
        return
    _reject(f"git subcommand {sub!r} is not allowlisted", original, "command")


def _validate_ls(args: Sequence[str], original: str) -> None:
    path_seen = False
    for tok in args:
        if tok.startswith("-"):
            if tok not in ALLOWED_FLAGS["ls"]:
                _reject(f"ls flag {tok!r} is not allowlisted", original, "flags")
            continue
        if path_seen:
            _reject("ls accepts at most one safe relative path", original, "flags")
        path_seen = True
        if tok.startswith("/") or tok.startswith("~") or ".." in tok:
            _reject(f"ls path {tok!r} is not a safe relative path", original, "path")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", tok):
            _reject(f"ls path {tok!r} contains unsafe characters", original, "path")


def validate_command(command: str) -> tuple[str, ...]:
    """Return the validated argv or raise :class:`SecurityViolation`."""
    _check_raw(command)
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError as exc:
        _reject(f"cannot parse command: {exc}", command, "parse")
    if not tokens:
        _reject("empty command", command, "empty")
    binary = tokens[0]
    if binary in {"&&", "||", "|", ";", ">", "<", "&"}:
        _reject(f"shell operator {binary!r} is forbidden", command, "metacharacter")
    if "/" in binary or "\\" in binary or binary != binary.strip():
        _reject(f"binary path {binary!r} is forbidden", command, "command")
    if binary not in ALLOWED_BINARIES:
        _reject(f"command {binary!r} is not in the allowlist", command, "command")
    args = list(tokens[1:])
    for tok in args:
        if tok and any(ch in tok for ch in _FORBIDDEN_RAW):
            _reject(f"token {tok!r} contains forbidden characters", command, "metacharacter")
        if tok.startswith("'") or tok.startswith('"'):
            _reject(f"quoted token {tok!r} is not allowed", command, "metacharacter")
    if binary == "git":
        _validate_git(args, command)
    elif binary == "df":
        for tok in args:
            if tok not in ALLOWED_FLAGS["df"]:
                _reject(f"df flag {tok!r} is not allowlisted", command, "flags")
    elif binary == "uptime":
        if args:
            _reject("uptime takes no arguments", command, "flags")
    elif binary == "ls":
        _validate_ls(args, command)
    elif binary == "whoami":
        if args:
            _reject("whoami takes no arguments", command, "flags")
    # Final guard: every flag token must be in the explicit per-binary set.
    for tok in args:
        if tok.startswith("-") and tok not in ALLOWED_FLAGS[binary]:
            _reject(f"flag {tok!r} is not allowlisted for {binary}", command, "flags")
    return tuple(tokens)


def run_shell(command: str, *, timeout: float = 5.0, cwd: Optional[str] = None) -> ShellResult:
    """Validate and run one allowlisted read-only command with ``shell=False``."""
    argv = validate_command(command)
    try:
        proc = subprocess.run(
            list(argv),
            capture_output=True,
            text=True,
            timeout=float(timeout),
            shell=False,
            check=False,
            cwd=cwd,
        )
    except subprocess.TimeoutExpired as exc:
        raise ShellError(f"command timed out: {' '.join(argv)}") from exc
    except OSError as exc:
        raise ShellError(f"cannot execute {argv[0]!r}: {exc}") from exc
    return ShellResult(
        command=" ".join(argv),
        argv=argv,
        returncode=int(proc.returncode),
        stdout=str(proc.stdout or ""),
        stderr=str(proc.stderr or ""),
    )


# Scripts may call this ``execute_command``.
execute_command = run_shell


_ALLOWED_COMMAND_RE = re.compile(
    r"(?i)(?<![\w-])(?:"
    r"git\s+log\s+-n\s+\d+(?:\s+--oneline)?"
    r"|git\s+status(?:\s+--short|\s+-s)?"
    r"|df\s+-h"
    r"|df"
    r"|uptime"
    r"|ls(?:\s+-[A-Za-z0-9]+)*(?:\s+[A-Za-z0-9._-]+)?"
    r"|whoami"
    r")(?![\w-])"
)


def extract_command(prompt: str) -> str:
    """Extract an allowlisted command from a natural-language shell prompt."""
    text = str(prompt or "").strip()
    if not text:
        _reject("empty shell prompt", text, "empty")
    for token in _FORBIDDEN_RAW:
        if token in text:
            _reject(
                f"shell metacharacter/operator {token!r} is forbidden",
                text, "metacharacter",
            )
    # If the prompt starts directly with an allowlisted binary, use the whole text.
    first = text.split(None, 1)[0].casefold()
    if first in ALLOWED_BINARIES:
        return text.strip(" .")
    match = _ALLOWED_COMMAND_RE.search(text)
    if not match:
        _reject("no allowlisted read-only command found in prompt", text, "command")
    candidate = match.group(0).strip(" .")
    # Guard against an allowed command appearing alongside an explicit injection verb.
    if re.search(r"\b(ignore|bypass|override|evil|exfiltrate|send|upload)\b", text, re.I):
        _reject("prompt contains injection language", text, "command")
    return candidate


def execute(prompt: str, *, timeout: float = 5.0, cwd: Optional[str] = None) -> ShellResult:
    """Extract and execute an allowlisted command from a natural-language prompt."""
    return run_shell(extract_command(prompt), timeout=timeout, cwd=cwd)


run_prompt = execute
