"""Which shell commands may run without the owner's yes. Fixed rules, no model judgement.

Owner decision (2026-12-16): asking must be rare, and reading must never ask. Classes:
- "read": only looks at things (also in pipelines and chains of such commands): runs, logged.
- "low":  reversible or regenerable (caches, unused docker data, our own model services): runs, logged.
- "ask":  changes something: one yes, which then covers the rest of that task.
- "risky": cannot be undone, needs root, or touches passwords and keys: asks every time.
A command is "read" only if every part is understood; anything unclear (substitutions, loops, redirects to
files, unknown programs or options) falls back to "ask", never the other way round.
"""
from __future__ import annotations

import glob
import os
import re
import shlex
from pathlib import Path

ORDER = ("read", "low", "ask", "risky")
QUIET = re.compile(r"(?<!\S)(?:2>&1|&?[12]?>\s*/dev/null|[12]?>>\s*/dev/null)(?=$|[\s;|&])")  # output thrown away
SAFE_VARS = re.compile(r"\$(?:HOME|USER|PWD|\{(?:HOME|USER|PWD)\})(?![A-Za-z0-9_])")
LOOKUP = re.compile(r"\$\((?:pgrep|pidof|pwd|date|nproc|whoami)\b[^()`$;|&<>\n]*\)")  # $(...) giving a number or name
SEPARATORS = {"|", "||", "&&", ";", "|&"}

# programs that can only print (no option of theirs writes a file, runs a program or changes state)
PLAIN = {"ps", "df", "du", "ls", "free", "uptime", "lsblk", "uname", "whoami", "id", "nproc", "lscpu", "lsusb",
         "lspci", "stat", "readlink", "realpath", "basename", "dirname", "pwd", "which", "type", "echo", "true",
         "false", "test", "[", "sleep", "lsof", "pgrep", "pidof", "md5sum", "sha256sum", "cmp", "tac", "findmnt",
         "cat", "head", "tail", "wc", "grep", "egrep", "fgrep", "zgrep", "zcat", "cut", "tr", "nl", "column", "jq",
         "diff", "strings"}
CONTENT = {"cat", "head", "tail", "grep", "egrep", "fgrep", "zgrep", "zcat", "cut", "nl", "column", "jq", "diff",
           "strings", "tac", "rg", "sed", "awk", "sort", "uniq", "wc"}  # show what is inside files
BAD_OPTIONS = {  # options of otherwise read-only programs that write, run something or change state
    "date": r"-s|--set", "sensors": r"-s|--set", "ss": r"-K|--kill", "file": r"-C|--compile", "tree": r"-o",
    "rg": r"--pre|--hostname-bin|-z", "sort": r"-\w*o|--o|--compress|-\w*T|--temp|--files0",
    "git": r"--output|--ext-diff|--textconv|-O|--open|-o|-c$|--config-env|--exec-path|--upload-pack",
    "journalctl": r"--vacuum|--rotate|--flush|--sync|--relinquish|--setup-keys|--cursor-file|--smart-relinquish|--update",
}
PER_FILE = {"ls", "stat", "file", "du", "wc", "basename", "dirname", "md5sum", "sha256sum"}  # after xargs / -exec
FIND_ACTIONS = ("-delete", "-ok", "-okdir", "-fprint", "-fls", "-execdir")
SYSTEMCTL_READ = {"status", "is-active", "is-enabled", "is-failed", "is-system-running", "list-units",
                  "list-unit-files", "list-timers", "list-sockets", "list-dependencies", "show", "cat"}
DOCKER_READ = {"ps", "images", "info", "version", "inspect", "logs", "top", "port", "stats"}
TMUX_READ = {"ls", "list-sessions", "list-panes", "list-windows", "list-clients", "has-session"}
GIT_READ = {"status", "log", "diff", "show", "rev-parse", "ls-files", "blame", "describe", "shortlog", "grep",
            "rev-list", "cat-file", "ls-tree"}
# stopping these would cut the owner off from the PC
LIFELINE = ("llm-chat-bot", "llm-claude-worker", "llm-console")
SERVICE = re.compile(r"llm-[a-z0-9-]+(\.service)?")
CACHE_NAME = re.compile(r"[A-Za-z0-9._-]+")
LOCAL_URL = re.compile(r"(?:http://)?(?:127\.0\.0\.1|localhost)(?::\d+)?(?:/[\w./?=&%-]*)?")

HOME = Path.home()
SECRET_DIRS = [HOME / d for d in (".ssh", ".gnupg", ".aws", ".config/gh", ".config/gcloud", ".kube", ".docker",
                                  ".local/share/keyrings", ".mozilla", ".config/google-chrome", "snap/firefox",
                                  ".password-store", ".openclaw", "llm-data/matrix", "llm-data/tuwunel")]
SECRET_FILES = [HOME / ".claude.json", HOME / ".claude/.credentials.json", HOME / ".netrc", HOME / ".git-credentials",
                HOME / ".bash_history", Path("/etc/shadow")]
SECRET_NAME = re.compile(r"(?:^|/)(?:\.env(?:\..*)?|id_(?:rsa|ed25519|ecdsa)[^/]*|[^/]*(?:token(?!iz)|secret|password|"
                         r"credential|\.pem|\.key|\.kdbx)[^/]*|environ)$", re.I)
SECRET_TEXT = re.compile(r"\.ssh\b|\.gnupg|accounts\.json|session\.json|credentials|id_rsa|id_ed25519|"
                         r"registration-token|/environ\b|\.netrc|llm-data/(?:matrix|tuwunel)", re.I)
IRREVERSIBLE = re.compile(
    r"(?:^|[\s;|&(/])(?:sudo|su|doas|pkexec|dd|mkfs\S*|shred|wipefs|fdisk|parted|truncate|reboot|shutdown|poweroff|"
    r"halt|crontab|passwd|chown|visudo|eval)(?=\s|$)"
    r"|\brm\s+(?:-\w+\s+)*(?:/|~|\$HOME|\.\.?|\*)(?:/?\*?)?(?=\s|$|;)"
    r"|\brm\b|\bunlink\b|\s-delete\b|\bgit\s+(?:push|reset|clean|checkout|rebase|filter)|\bdocker\s+(?:rm|rmi|volume|"
    r"system\s+prune|container\s+rm|image\s+prune)|\|\s*(?:ba|z|da)?sh\b|\b(?:curl|wget|nc|ncat|scp|rsync|ssh)\b"
    r"|>\s*/dev/(?!null)|\bchmod\b.*\s-R|\bsystemctl\b.*\b(?:disable|mask|edit)\b|\b(?:DROP|DELETE)\s", re.I)


def worst(*kinds: str) -> str:
    return max(kinds, key=ORDER.index, default="ask")


def _live_dollar(command: str) -> bool:
    """A `$` or backtick the shell would expand (outside single quotes), other than $HOME, $USER and $PWD."""
    text, quote, i = SAFE_VARS.sub("_", command), "", 0
    while i < len(text):
        c = text[i]
        if quote == "'":
            quote = "" if c == "'" else quote
        elif c == "\\":
            i += 1
        elif c == '"':
            quote = "" if quote else '"'
        elif c == "'" and not quote:
            quote = "'"
        elif c == "`" or (c == "$" and i + 1 < len(text) and text[i + 1] not in ' \t"|/)'):
            return True
        i += 1
    return False


def _segments(command: str) -> list[list[str]] | None:
    """The simple commands of a pipeline or chain, or None if the shell syntax is beyond these rules."""
    out: list[list[str]] = []
    for line in command.splitlines():
        line = LOOKUP.sub("1", QUIET.sub(" ", line))
        if _live_dollar(line):
            return None
        lex = shlex.shlex(line, posix=True, punctuation_chars=";|&<>()")
        lex.whitespace_split, lex.commenters = True, ""
        try:
            tokens = list(lex)
        except ValueError:
            return None
        current: list[str] = []
        for t in tokens:
            if t and set(t) <= set(";|&<>()"):
                if t not in SEPARATORS:
                    return None
                out.append(current)
                current = []
            else:
                current.append(t)
        out.append(current)
    return [s for s in out if s]


def _paths(arg: str, cwd: Path) -> list[Path]:
    text = os.path.expanduser(arg.replace("${HOME}", str(HOME)).replace("$HOME", str(HOME)))
    pattern = str(cwd / text)
    return [Path(os.path.realpath(p)) for p in (glob.glob(pattern, include_hidden=True) or [pattern])]


def _secret(path: Path) -> bool:
    return (any(path == d or path.is_relative_to(d) for d in SECRET_DIRS) or path in SECRET_FILES
            or SECRET_NAME.search(str(path)) is not None)


def _reads_secret(argv: list[str], cwd: Path) -> bool:
    """Would this print passwords or keys? Recursive searches count if such a folder lies below them."""
    if argv[0] not in CONTENT:
        return False
    recursive = argv[0] == "rg" or any(re.match(r"-\w*[rR]|--recursive|--dereference-rec", a) for a in argv[1:])
    names_only = any(re.match(r"-\w*[lcL]|--files-with|--count", a) for a in argv[1:])
    args = [a for a in argv[1:] if not a.startswith("-")] or (["."] if recursive else [])
    for p in (p for a in args for p in _paths(a, cwd)):
        if _secret(p):
            return True
        if recursive and not names_only and any(d.is_relative_to(p) for d in SECRET_DIRS if d.exists()):
            return True
    return False


def _cache_path(arg: str) -> bool:
    """~/.cache/<name>[/<more>] (also as $HOME spelled out), no '..', not the cache folder itself."""
    for prefix in ("~/.cache/", f"{HOME}/.cache/"):
        if arg.startswith(prefix):
            parts = arg[len(prefix):].rstrip("/").split("/")
            return all(CACHE_NAME.fullmatch(p) and p not in (".", "..") for p in parts)
    return False


def _per_file(argv: list[str]) -> bool:
    """A program run on file names coming from elsewhere (xargs, find -exec): names and sizes only."""
    if not argv:
        return False
    if argv[0] in ("grep", "egrep", "fgrep"):
        return any(re.match(r"-\w*[lc]", a) for a in argv[1:])
    return argv[0] in PER_FILE and not any(a.startswith("-C") for a in argv[1:])


def _find(args: list[str]) -> str:
    if any(a.startswith(FIND_ACTIONS) for a in args):
        return "ask"
    if "-exec" in args:
        i = args.index("-exec")
        inner = [a for a in args[i + 1:] if a not in ("{}", "+", ";")]
        return "read" if _per_file(inner) and "-exec" not in inner else "ask"
    return "read"


def _xargs(args: list[str]) -> str:
    while args and args[0].startswith("-"):
        if args[0] in ("-n", "-I", "-L", "-P", "-d"):
            args = args[2:]
        elif args[0] in ("-r", "-0", "-0r", "-r0", "--no-run-if-empty", "--null"):
            args = args[1:]
        else:
            return "ask"
    return "read" if _per_file(args) else "ask"


def _systemctl(args: list[str]) -> str:
    words = [a for a in args if not a.startswith("-")]
    if not words or words[0] in SYSTEMCTL_READ:
        return "read"
    if "--user" in args and words[0] in ("restart", "start", "stop") and len(words) > 1:
        ours = all(SERVICE.fullmatch(u) for u in words[1:])
        cut_off = words[0] == "stop" and any(u.startswith(LIFELINE) for u in words[1:])
        return "low" if ours and not cut_off else "ask"
    return "ask"


def _docker(args: list[str]) -> str:
    if not args:
        return "read"
    if args[0] in DOCKER_READ and not (args[0] == "stats" and "--no-stream" not in args):
        return "read"
    if args[:2] in (["system", "df"], ["container", "ls"], ["image", "ls"], ["volume", "ls"], ["network", "ls"]):
        return "read"
    if args[0] in ("builder", "container", "image") and args[1:] in (["prune", "-f"], ["prune", "--force"]):
        return "low"  # unused leftovers only (no -a)
    return "ask"


def _git(args: list[str]) -> str:
    if args[:1] == ["-C"]:
        args = args[2:]
    if not args:
        return "read"
    if args[0] in GIT_READ or args in (["branch"], ["branch", "-a"], ["branch", "-v"], ["branch", "-vv"],
                                       ["remote"], ["remote", "-v"], ["stash", "list"], ["tag"]):
        return "read"
    return "ask"


def _tmux(args: list[str]) -> str:
    if not args or any("#(" in a for a in args):  # #(...) in a format runs a program
        return "ask"
    return "read" if args[0] in TMUX_READ or (args[0] == "capture-pane" and "-p" in args) else "ask"


def _curl(args: list[str]) -> str:
    i, urls = 0, 0
    while i < len(args):
        a = args[i]
        if a in ("-m", "--max-time", "--connect-timeout"):
            i += 1
        elif LOCAL_URL.fullmatch(a):
            urls += 1
        elif not re.fullmatch(r"-[sSfIivk]+|--silent|--show-error|--fail|--head", a):
            return "ask"
        i += 1
    return "read" if urls else "ask"


def _one(argv: list[str], cwd: Path) -> str:
    """Class of one simple command."""
    cmd, args = argv[0], argv[1:]
    if cmd == "timeout" and len(args) >= 2 and re.fullmatch(r"\d+[smh]?", args[0]):
        return _one(args[1:], cwd)
    if any("{" in a and "," in a for a in args) and cmd not in ("awk", "jq", "grep", "egrep"):  # {a,b} expands
        return "ask"
    if cmd in BAD_OPTIONS and any(re.match(BAD_OPTIONS[cmd], a) for a in args):
        return "ask"
    if _reads_secret(argv, cwd):
        return "risky"
    if cmd in PLAIN or cmd in ("cd", "date", "sensors", "ss", "file", "tree", "rg", "sort", "journalctl"):
        return "read"
    if cmd == "uniq":  # a second file name would be written
        return "read" if sum(not a.startswith("-") for a in args) <= 1 else "ask"
    if cmd == "awk":
        return "read" if not any(re.search(r"system|getline|[>|]|@|^-[^Fv]", a) for a in args) else "ask"
    if cmd == "sed":
        return "read" if args[:1] == ["-n"] and len(args) >= 2 and re.fullmatch(r"[\d,$ ;p]+", args[1]) and not any(
            a.startswith("-") for a in args[2:]) else "ask"
    if cmd == "nvidia-smi":
        return "read" if all(a in ("-q", "-L") or a.startswith(("--query", "--format", "-i")) or a.isdigit()
                             for a in args) else "ask"
    if cmd == "rm":
        flags, paths = [a for a in args if a.startswith("-")], [a for a in args if not a.startswith("-")]
        ok = paths and all(re.fullmatch(r"-[rRf]+", f) for f in flags) and all(map(_cache_path, paths))
        return "low" if ok else "risky"
    if argv in (["pip", "cache", "purge"], [".venv/bin/pip", "cache", "purge"], ["uv", "cache", "clean"],
                ["npm", "cache", "clean", "--force"]):
        return "low"
    special = {"find": _find, "xargs": _xargs, "systemctl": _systemctl, "docker": _docker, "git": _git,
               "tmux": _tmux, "curl": _curl}
    return special[cmd](args) if cmd in special else "ask"


def classify(command: str) -> str:
    """'read', 'low', 'ask' or 'risky'."""
    segments = _segments(command)
    kind = "ask"
    if segments:
        cwd, kinds = HOME, []
        for argv in segments:
            kinds.append(_one(argv, cwd))
            if argv[0] == "cd":
                cwd = _paths(argv[1], cwd)[0] if len(argv) > 1 else HOME
        kind = worst(*kinds)
    if kind == "ask" and (IRREVERSIBLE.search(command) or SECRET_TEXT.search(command)):
        return "risky"
    return kind


EFFECTS = (  # first match names the change in the owner's words
    (r"\bsudo\b", "Use administrator rights"),
    (r"\brm\b|\bunlink\b|-delete\b|\bshred\b", "Delete files for good"),
    (r"\bgit\s+push\b", "Publish code to GitHub"),
    (r"\b(?:reboot|shutdown|poweroff|halt)\b", "Restart or shut down the PC"),
    (r"\b(?:kill|pkill|killall)\b|systemctl\b.*\bstop\b", "Stop a running program"),
    (r"systemctl\b.*\b(?:start|restart|enable|disable)\b", "Start or restart a background service"),
    (r"\b(?:apt|apt-get|snap|pip|npm|cargo)\b.*\b(?:install|upgrade|remove|uninstall)\b", "Install or remove software"),
    (r"\b(?:curl|wget|scp|rsync|ssh|nc)\b", "Connect to another computer or website"),
    (r"^delete \(to trash\)", "Move a protected file to the trash (can be undone)"),
    (r"^edit ", "Edit a protected file (the original is kept)"),
    (r">{1,2}\s*[^\s&]|\btee\b|\bsed\b.*-i|\b(?:mv|cp|touch|mkdir|chmod|chown|ln)\b", "Create, move or change files"),
    (r"\b(?:python3?|node|bash|sh)\b|\.(?:sh|py)\b", "Run a script"),
)


def effect(command: str) -> str:
    """One plain line saying what kind of change this is."""
    if SECRET_TEXT.search(command) or classify(command) == "risky" and not IRREVERSIBLE.search(command):
        return "Open files that may hold passwords or keys"
    return next((text for pattern, text in EFFECTS if re.search(pattern, command)), "Run a program I don't recognise")
