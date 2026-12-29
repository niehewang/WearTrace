"""Offline publication checks for the source tree and, optionally, all Git refs.

Run from a clean checkout before running programs that generate local files.
Use --history on a full clone. No network, checkout, Git writes or extra
packages are needed. Reports contain locations and categories, never excerpts.
These checks complement human review of data rights and public-facing metadata.
"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import unicodedata
from urllib.parse import unquote


ROOT = Path(__file__).resolve().parents[1]
SELF = "scripts/release_audit.py"
LIMIT = 2 * 1024 * 1024
SUFFIXES = set(".py .md .txt .cff .csv .json .toml .yaml .yml .cpp .h .sh .bib".split())
REQUIRED = {
    "README.md", "CITATION.cff", "SECURITY.md", "THIRD_PARTY.md", ".gitignore",
    ".github/workflows/checks.yml", SELF, "scripts/verify_results.py",
    "requirements.txt", "run.py", "configs/config.json", "configs/study.json",
}

# Pattern definitions begin
RULES = {
    "P0 credential": (
        r"-----BEGIN [^-\n]*PRIVATE KEY|(?:ssh-rsa|ssh-ed25519)\s+[A-Za-z0-9+/]{24,}"
        r"|\b(?:gh[pousr]_|github_pat_|hf_|glpat-|sk-(?:proj-)?|xox[bpars]-)[\w-]{12,}"
        r"|\b(?:AKIA|ASIA)[\dA-Z]{16}\b|\bAIza[\w-]{30,}|\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]+"
        r"|(?:https?|ssh|git|sftp|ftp)://[^\s/@]+@|[?&](?:access_token|token|signature|sig|"
        r"x-amz-signature|key|api_key|auth|secret|private_link)="
        r"|(?<!\w)(?:api[-_ ]?key|(?:aws[_-])?secret[_-]?access[_-]?key|password|passwd|"
        r"secret|client[_-]?secret|(?:access|session|refresh|auth|bearer|github|hf)[_-]?token|"
        r"token|(?:set-)?cookie|authorization|private[_-]?key)['\"]?\s*[:=]\s*[^\s,;]+"
        r"|\bbearer\s+[A-Za-z0-9_.+/=-]{12,}"
    ),
    "P1 host or private path": (
        r"(?<![\w.])(?:[a-z]:[\\/]|file://|\\\\[\w.-]+\\|~?/(?:home|users|mnt|volume\d*|"
        r"data|scratch|srv|root|opt|media|nas|shared|var|tmp)/)"
        r"|(?<![\w.])(?:\d{1,3}\.){3}\d{1,3}(?![\d.])"
        r"|\b(?:[a-f\d]{1,4}:){3,}[a-f\d:]{1,24}\b"
        r"|\b(?:proxyjump|tailscale|ssh_config|known_hosts|authorized_keys)\b"
        r"|\b(?:ssh|scp|sftp|hostname)\s+\S+|\b(?:hostname|ssh_host|server_ip|host|username)\s*[:=]\s*\S"
        r"|\b[\w-]+\.(?:internal|lan|localdomain|corp|ts\.net)\b"
        r"|(?:drive|docs)\.google\.com/|private[_-]?(?:url|link)\b"
    ),
    "P1 personal identifier": (
        r"[\w.+-]{1,64}@[\w.-]{1,253}\.[a-z]{2,63}\b(?!\()|(?:\bORCID\b|orcid\.org/)"
        r"|\b(?:session|patient|participant|device|account|user)[_-]?(?:id|uuid)['\"]?\s*[:=]\s*['\"]?[\w-]+"
        r"|\b(?:\d{4}-){3}\d{3}[\dx]\b"
    ),
    "P2 editorial metadata": (
        r"(?<![a-z])(?:t(?:ce|pami|dsc|ifs|sc|csvt|mm|ip)|icme|cvpr|iccv|ijcv|eccv)(?![a-z])"
        r"|transactions\s+on\s+consumer\s+electronic[s]"
        r"|submi(?:tted|ssion|tting)|under[-_ ]review|target[-_ ](?:journal|venue)"
        r"|manuscript[-_ ]for|camera[-_ ]ready|review(?:er|ers)|rebuttal|rejected[-_ ]by"
        r"|cover[-_ ]letter|投稿|审稿|返修|目标期刊|录用通知"
    ),
    "P2 process metadata": (
        r"research[-_ ]?(?:os|runs)\b|(?:current|idea)[_-]decision|next[_-]action"
        r"|latest[_-]hand[o]ff|project[_-]state|experiment[_-]execution|paper[_-]writing"
        r"|run[_-]status|manual[_-]work[_-]order"
        r"|hand[-_ ]?off|return[-_ ]to[-_ ]chat|go/no[-_ ]go|preflight"
        r"|chat[g]pt|code[x]|open[a]i|ai[-_ ]assistant|\bgpt[-_ ]?\d|内部工单|工作交接"
    ),
}
PRIVATE_NAME = re.compile(
    r"(?:^|/)(?:\.env(?:\..*)?|id_(?:rsa|ed25519|dsa)|\.ssh|\.aws|\.netrc|credentials?"
    r"|secrets?|.*\.(?:key|pem|p12|pfx|crt|der|csr|kdbx|pt|pth|ckpt|npz|npy|onnx|zip|log))"
    r"(?:[./]|$)", re.I
)
LOCAL_DIR = re.compile(
    r"(?:^|/)(?:temp|tmp|debug|internal|old_versions|server_logs|returns?|review|decision|"
    r"__pycache__|cache|checkpoints?|weights|raw|data|datasets?|logs?|runs|archive|\.git)(?:/|$)", re.I
)
IDENTIFIERS = re.compile(
    r"(?:user|device|participant|person|patient|session|subject|serial|account)(?:_?(?:id|number))?"
    r"|(?:accel(?:eration)?|gyro|axis)_?[xyz]|timestamp|gps|email|raw(?:_samples|_data)?", re.I
)
# Pattern definitions end

PATTERNS = [(name, re.compile(rule, re.I)) for name, rule in RULES.items()]


def match_text(text, location, findings, own=False):
    """Skip the pattern literals themselves, leaving all other lines in scope."""
    original = text
    if own:
        body = re.search(r"(?ms)^# Pattern definitions begin\n(.*?)^# Pattern definitions end$", text)
        if body:
            text = text[:body.start(1)] + "\n" * body[1].count("\n") + text[body.end(1):]
    text = unicodedata.normalize("NFKC", unquote(text))
    for reason, pattern in PATTERNS:
        subject = original if own and reason.startswith("P0") else text
        match = pattern.search(subject)
        if match:
            line = subject.count("\n", 0, match.start()) + 1
            findings.add((f"{location}:{line}", reason))


def path_check(name, area, findings):
    tag = hashlib.sha256(name.encode("utf8")).hexdigest()[:10]
    redacted = f"{area} path {tag}"
    if PRIVATE_NAME.search(name):
        findings.add((redacted, "P0/P1 restricted filename"))
    if LOCAL_DIR.search(name):
        findings.add((redacted, "P1 local directory"))
    if not re.fullmatch(r"[\w./-]+", name, re.ASCII) or ".." in name.split("/"):
        findings.add((redacted, "P1 nonportable path"))
    match_text(name, redacted, findings)
    if any(item[0].startswith(redacted) for item in findings):
        return redacted
    return f"{area} {name}"


def file_check(name, body, location, findings):
    suffix = PurePosixPath(name).suffix.lower()
    if name not in (".gitignore", ".gitattributes") and suffix not in SUFFIXES:
        findings.add((location, "P1 unapproved file type"))
    if body is None:
        findings.add((location, "P1 over 2 MiB"))
        return ""
    try:
        text = body.decode("utf-8-sig").replace("\r\n", "\n")
    except UnicodeError:
        findings.add((location, "P1 non-UTF-8 data"))
        return ""
    if "\0" in text or text.startswith("version https://git-lfs."):
        findings.add((location, "P1 binary or external object"))
    match_text(text, location, findings, own=name == SELF)
    if suffix in (".json", ".csv"):
        try:
            if suffix == ".json":
                fields = set()
                json.loads(text, object_hook=lambda obj: fields.update(obj) or obj)
            else:
                fields = next(csv.reader(text.splitlines()))
            if any(IDENTIFIERS.fullmatch(field.strip()) for field in fields):
                findings.add((location, "P1 individual-level fields"))
        except (ValueError, csv.Error, StopIteration):
            findings.add((location, "unreadable structured data"))
    return text


def layout(files, findings):
    for name in REQUIRED:
        if not files.get(name, "").strip():
            findings.add((name, "missing or empty required file"))
    for prefix, extensions in (("code/", [".py"]), ("tests/test_", [".py"]), ("results/", [".csv", ".json"])):
        if not any(k.startswith(prefix) and k.endswith(tuple(extensions)) and v.strip() for k, v in files.items()):
            findings.add((prefix, "missing implementation, tests or evidence"))
    readme = files.get("README.md", "")
    cff = files.get("CITATION.cff", "")
    for key in ("cff-version", "title", "message", "authors"):
        if not re.search(rf"(?m)^{key}:", cff):
            findings.add(("CITATION.cff", "missing " + key))
    if re.search(r"(?m)^licen[cs]e(?:-url)?:", cff) or not re.search(
        r"\bno\b[^\n.]{0,50}\blicen[cs]e\b|\blicen[cs]e\b[^\n.]{0,45}\b(?:not|none)\b", readme, re.I
    ):
        findings.add(("README.md", "check the software permission statement and citation"))
    if any(re.match(r"(?:licen[cs]e|copying)(?:\.|$)", k, re.I) for k in files):
        findings.add(("licensing", "review changed software terms"))
    workflow = files.get(".github/workflows/checks.yml", "")
    for check in ("release_audit.py", "--history", "verify_results.py", "compile", "test"):
        if check not in workflow:
            findings.add(("checks.yml", "missing check: " + check))
    if not re.search(r"""fetch-depth:\s*['"]?0\b""", workflow):
        findings.add(("checks.yml", "full checkout required"))


def worktree(findings):
    files = {}
    pending = [ROOT]
    while pending:
        for path in pending.pop().iterdir():
            name = path.relative_to(ROOT).as_posix()
            if name == ".git":
                continue
            location = path_check(name, "tree", findings)
            meta = path.lstat()
            if path.is_symlink() or getattr(meta, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0):
                findings.add((location, "P1 linked path"))
            elif stat.S_ISDIR(meta.st_mode):
                pending.append(path)
            elif stat.S_ISREG(meta.st_mode):
                content = path.read_bytes() if meta.st_size <= LIMIT else None
                files[name] = file_check(name, content, location, findings)
            else:
                findings.add((location, "P1 special file"))
    layout(files, findings)
    print(f"Worktree: {len(files)} files")


def git(*args):
    env = dict(os.environ, GIT_NO_LAZY_FETCH="1", GIT_OPTIONAL_LOCKS="0")
    return subprocess.run(
        ["git", "--no-replace-objects", *args], cwd=ROOT, env=env, check=True,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout


def history(findings):
    """Visit every reachable commit and every path at which a blob appeared."""
    if Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve() != ROOT:
        raise ValueError("not a standalone repository")
    if git("rev-parse", "--is-shallow-repository").strip() != b"false":
        raise ValueError("incomplete history")
    refs = git("for-each-ref", "--format=%(refname) %(objectname) %(objecttype)").decode().splitlines()
    for ref in refs:
        label, oid, kind = ref.split()
        match_text(label, "Git ref", findings)
        while kind == "tag":
            payload = git("cat-file", "tag", oid).decode()
            match_text(payload, "tag " + oid[:12], findings)
            oid = payload.splitlines()[0].split()[1]
            kind = git("cat-file", "-t", oid).decode().strip()
        if kind != "commit":
            findings.add(("Git ref", "unreviewed non-commit target"))
    commits = git("rev-list", "--all", "HEAD").decode().splitlines()
    seen = set()
    for commit in commits:
        label = "commit " + commit[:12]
        meta = git("cat-file", "commit", commit).decode()
        headers, _, message = meta.partition("\n\n")
        headers = re.sub(r"<(?:[\w.+-]+@users\.noreply\.github\.com|noreply@github\.com)>", "", headers)
        match_text(headers + "\n\n" + message, label, findings)
        for row in git("ls-tree", "-r", "-z", commit).split(b"\0"):
            if not row:
                continue
            header, raw = row.split(b"\t", 1)
            mode, kind, oid = header.decode().split()
            name = raw.decode()
            if (oid, mode, name) in seen:
                continue
            seen.add((oid, mode, name))
            location = path_check(name, label, findings)
            if kind != "blob" or mode not in {"100644", "100755"}:
                findings.add((location, "P1 link or submodule"))
                continue
            size = int(git("cat-file", "-s", oid))
            data = git("cat-file", "blob", oid) if size <= LIMIT else None
            file_check(name, data, location, findings)
    print(f"Git: {len(refs)} refs, {len(commits)} commits, {len(seen)} distinct file versions")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", action="store_true", help="also check a complete Git clone")
    args = parser.parse_args()
    findings = set()
    try:
        worktree(findings)
        if args.history:
            history(findings)
        else:
            print("Git history was not requested.")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        findings.add(("audit", "incomplete scan: " + type(exc).__name__))
    for location, reason in sorted(findings):
        print(f"{location}: {reason}", file=sys.stderr)
    print(f"Findings: {len(findings)}")
    return int(bool(findings))


if __name__ == "__main__":
    raise SystemExit(main())
