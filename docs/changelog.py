"""核对 Git 覆盖范围，或从同一份 Markdown 导出 JSON / Check history or export records."""

import argparse
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COMMITS = "https://github.com/tianshao1992/nhp/commit/"


def records(text):
    """One JSON record per commit. Preserve Markdown links in the shared reading notes."""
    seen = set()
    sections = ("\n" + text).split("\n## ")[1:]
    if not sections:
        raise ValueError("No dated entries in CHANGELOG.md")
    for section in sections:
        heading, *lines = section.splitlines()
        day, topic = heading.split(" · ", 1)
        if date.fromisoformat(day).isoformat() != day:
            raise ValueError(f"Expected YYYY-MM-DD: {day}")
        impact, checks, *items = [line.strip() for line in lines if line.strip()]
        if not (
            topic and impact.startswith("**影响** ") and checks.startswith("**复核** ") and items
        ):
            raise ValueError(f"Incomplete entry: {heading}")
        for item in items:
            match = re.fullmatch(r"- \[([0-9a-f]{7,40})\]\((\S+)\) (.+)", item)
            if not match:
                raise ValueError(f"Invalid record: {item}")
            short, url, summary = match.groups()
            sha = url.removeprefix(COMMITS)
            if (
                not url.startswith(COMMITS)
                or not re.fullmatch("[0-9a-f]{40}", sha)
                or not sha.startswith(short)
                or sha in seen
            ):
                raise ValueError(f"Invalid or duplicate commit: {url}")
            seen.add(sha)
            yield dict(
                date=day,
                topic=topic,
                commit=sha,
                url=url,
                summary=summary,
                impact=impact.split(" ", 1)[1],
                verification=checks.split(" ", 1)[1],
            )


def check(entries, root=ROOT):
    """List omitted commits as copyable Markdown. A log-only commit cannot cite itself."""

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, encoding="utf8").rstrip("\n")

    if git("rev-parse", "--is-shallow-repository") == "true":
        raise ValueError("Full history required for --check. Use --json to read offline.")
    recorded = {entry["commit"]: entry["date"] for entry in entries}
    history = git("log", "--format=%H%x09%as%x09%s", "HEAD", "--", ".", ":(exclude)CHANGELOG.md")
    issues = []
    for line in history.splitlines():
        sha, day, subject = line.split("\t", 2)
        found = recorded.pop(sha, None)
        if found is None:
            issues.append(f"{day}\n- [{sha[:7]}]({COMMITS}{sha}) {subject}")
        elif found != day:
            issues.append(f"{sha[:7]}: expected {day}, found {found}")
    issues.extend(f"Not in current history: {sha}" for sha in recorded)
    return issues


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--json", action="store_true", help="Read CHANGELOG.md without Git")
    mode.add_argument("--check", action="store_true", help="Compare entries with HEAD")
    args = parser.parse_args()
    try:
        entries = list(records((ROOT / "CHANGELOG.md").read_text(encoding="utf8")))
        if args.json:
            sys.stdout.buffer.write(
                (json.dumps(entries, ensure_ascii=False, indent=2) + "\n").encode()
            )
            return
        issues = check(entries)
    except (ValueError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    if issues:
        raise SystemExit("\n".join(issues))
    print(f"CHANGELOG.md covers {len(entries)} commits.")


if __name__ == "__main__":
    main()
