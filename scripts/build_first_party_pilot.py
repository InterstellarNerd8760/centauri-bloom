#!/usr/bin/env python3
"""Offline, rights-reviewed first-party website pilot for Bloom (see #11).

Prepare a local UTF-8 JSONL manifest with one reviewed technical document per line:
  {"url":"https://westonrosch.com/projects/centauri-bloom/",
   "revision":"<40-character source commit>",
   "project":"bloom",
   "split":"train",
   "review":{"sole_author":true,"training_permission":true,
             "public_and_safe":true},
   "text":"<the author's actual, reviewed original prose>"}

Use different projects for train and validation; the per-project split is fixed
by your manifest. Keep all versions of a project and its prose together. Include
only original main-body prose, not navigation, testimonials, quotes, exam pools,
generated text, prior benchmark prompts, résumé text, school/family details,
callsigns, or third-party contributions. Do not use this as a privacy or license
detector: the manifest records the owner's review, which the checks cannot replace.

    python scripts/build_first_party_pilot.py /private/input.jsonl
    python scripts/build_first_party_pilot.py /private/input.jsonl --private-output /private/new-pilot

No crawler, account, network request, upload, publication, or training. The default
dry run prints aggregate counts only. Output is local reviewed JSONL, not token
shards or a corpus for release; use Bloom's existing chunk/token pipeline later.
Treat this as a small continued-pretraining supplement, not the entire corpus.
Keep instruction tuning separate, and check overlap against the external corpus.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import unicodedata
from urllib.parse import urlsplit

ROUTES = (
    ("westonrosch.com", "/projects/centauri-bloom/", "bloom"),
    ("westonrosch.com", "/projects/lunar-atlas/", "lunar-atlas"),
    ("westonrosch.com", "/projects/", "portfolio"),
    ("westonrosch.com", "/vault/", "portfolio"),
    ("westonrosch.com", "/archive/", "lunar-atlas"),
    ("centauriacademy.app", "/articles/", "radio"),
    ("moon.westonrosch.com", "/", "lunar-atlas"),
)
BLOCKED = re.compile(
    r"(?:^|[-_/])(?:admin|account|analytics|applicant|assets|chat|class|contact|dashboard|"
    r"draft|exam|family|feedback|login|media|personal|poetry|privacy|private|profile|"
    r"questions|r[ée]sum[ée]|school|side-channel|staff|test|token|unlisted|user)(?:[-_/]|$)"
)
SENSITIVE = re.compile(
    r"(?i)[\w.+-]+@[\w.-]+\.[a-z]{2,}|"
    r"\b(?:\+?1[ .-]?)?\(?\d{3}\)?[ .-]\d{3}[ .-]\d{4}\b|"
    r"\b(?:password|api[_ -]?key|access[_ -]?token|client[_ -]?secret)\s*[:=]|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\b(?:gh[pousr]_|sk-)[a-z0-9_-]{12,}|"
    r"\b[a-z]{1,2}\d[a-z]{2,3}\b"
)
SPLITS = ("train", "validation")
REVIEW = {"sole_author", "training_permission", "public_and_safe"}


def clean(s):
    if not isinstance(s, str):
        raise ValueError("text is not a string")
    s = unicodedata.normalize("NFKC", s).replace("\r\n", "\n").replace("\r", "\n")
    if any(unicodedata.category(c) in {"Cf", "Cc"} and c not in "\n\t" for c in s):
        raise ValueError("hidden/control characters")
    s = "\n\n".join(" ".join(p.split()) for p in re.split(r"\n\s*\n", s))
    s = s.strip()
    if not 150 <= len(s) <= 30_000 or SENSITIVE.search(s) or re.search(r"<[/!]?[A-Za-z][^>\n]*>", s):
        raise ValueError("text size, markup or possible sensitive data")
    return s


def fingerprint(s):
    return hashlib.sha256(" ".join(s.casefold().split()).encode("utf-8")).hexdigest()


def identify(url):
    if not isinstance(url, str) or not re.fullmatch(r"https://[a-z.]+/[a-z0-9/_-]*", url):
        raise ValueError("use clean canonical HTTPS URLs with no query, fragment, or extension")
    u = urlsplit(url)
    if any(not bit for bit in u.path.strip("/").split("/")) and u.path != "/":
        raise ValueError("noncanonical path")
    if BLOCKED.search(u.path):
        raise ValueError("excluded path")
    for host, prefix, group in ROUTES:
        if u.netloc == host and u.path.startswith(prefix):
            return group
    raise ValueError("host or path not allowlisted")


def compile_manifest(lines):
    groups, url_splits, texts, paragraphs = {}, {}, {}, {}
    fingerprints = {s: [] for s in SPLITS}
    data = {s: [] for s in SPLITS}
    duplicates = 0
    for i, line in enumerate(lines, 1):
        try:
            if i > 500:
                raise ValueError("pilot limited to 500 manifest lines")
            d = json.loads(line)
            review = d["review"]
            if set(review) != REVIEW or any(review[key] is not True for key in REVIEW):
                raise ValueError("owner's review flags all required")
            url, revision, group, split = (d[k] for k in ("url", "revision", "project", "split"))
            if group != identify(url) or split not in data:
                raise ValueError("invalid project or split")
            if not isinstance(revision, str) or not re.fullmatch(r"[a-f0-9]{40}", revision):
                raise ValueError("pin a full source commit")
            previous = groups.setdefault(group, split)
            if previous != split or url_splits.setdefault(url.rstrip("/"), split) != split:
                raise ValueError("project or URL crosses the holdout")
            body = clean(d["text"])
            digest = fingerprint(body)
            if digest in texts:
                if texts[digest] != split:
                    raise ValueError("duplicate document across splits")
                duplicates += 1
                continue
            for p in body.split("\n\n"):
                if len(p) >= 150 and paragraphs.setdefault(fingerprint(p), split) != split:
                    raise ValueError("reused paragraph across splits")
            words = re.findall(r"\w+", body.casefold())
            shingles = set(zip(words, words[1:], words[2:], words[3:], words[4:]))
            other = "validation" if split == "train" else "train"
            if len(shingles) >= 15 and any(
                    len(shingles & prior) / min(len(shingles), len(prior)) >= 0.8
                    for prior in fingerprints[other] if len(prior) >= 15):
                raise ValueError("near-duplicate document across splits")
            fingerprints[split].append(shingles)
            texts[digest] = split
            data[split].append({"text": body, "url": url, "source_revision": revision,
                                "project": group, "sha256_normalized": digest})
        except (KeyError, TypeError, ValueError) as exc:
            category = str(exc) if type(exc) is ValueError else "malformed JSONL or missing field"
            raise ValueError(f"row {i}: {category}") from None
    if not all(data.values()):
        raise ValueError("need at least one distinct reviewed document in each split")
    return data, duplicates


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reviewed_manifest", type=Path)
    ap.add_argument("--private-output", type=Path, help="new private directory outside any Git checkout")
    args = ap.parse_args()
    try:
        if args.reviewed_manifest.stat().st_size > 16_000_000:
            raise ValueError("manifest exceeds 16 MB pilot limit")
        with args.reviewed_manifest.open(encoding="utf-8") as stream:
            data, duplicates = compile_manifest(stream)
        summary = {split: {"documents": len(rows),
                           "words": sum(len(r["text"].split()) for r in rows)}
                   for split, rows in data.items()}
        if args.private_output:
            dest = args.private_output.resolve()
            if any((p / ".git").exists() for p in (dest, *dest.parents)):
                raise ValueError("output must be outside every Git checkout")
            dest.mkdir(mode=0o700)
            for split, rows in data.items():
                with (dest / f"{split}.jsonl").open("x", encoding="utf-8") as f:
                    for row in rows:
                        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(json.dumps({"dry_run": not args.private_output, "duplicate_docs_removed": duplicates,
                          "splits": summary}, sort_keys=True))
    except (OSError, UnicodeError, ValueError) as exc:
        # Do not print source text, JSON contents, or local filesystem paths.
        print(f"Rejected: {exc}" if type(exc) is ValueError else "Rejected: local I/O or UTF-8 error.",
              file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
