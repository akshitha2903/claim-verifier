from __future__ import annotations

import json
import zipfile
from collections.abc import Iterator
from pathlib import Path
from urllib.request import urlretrieve

FEVER_BASE_URL = "https://fever.ai/download/fever"
CLAIMS_URL = f"{FEVER_BASE_URL}/shared_task_dev.jsonl"
WIKI_ZIP_URL = f"{FEVER_BASE_URL}/wiki-pages.zip"


def load_claims_from_jsonl(path: Path, limit: int) -> list[dict]:
    claims: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            claims.append(json.loads(line))
            if len(claims) >= limit:
                break
    return claims


def load_claims_subset(limit: int, data_dir: Path) -> list[dict]:
    data_dir.mkdir(parents=True, exist_ok=True)
    claims_path = data_dir / "shared_task_dev.jsonl"
    if not claims_path.exists():
        print(f"Downloading claims to {claims_path} ...")
        urlretrieve(CLAIMS_URL, claims_path)
    return load_claims_from_jsonl(claims_path, limit)


def collect_wiki_ids(claims: list[dict]) -> set[str]:
    wiki_ids: set[str] = set()
    for claim in claims:
        if "evidence_wiki_url" in claim:
            wiki_url = claim.get("evidence_wiki_url") or ""
            if wiki_url:
                wiki_ids.add(wiki_url)
            continue
        for evidence_group in claim.get("evidence", []):
            for evidence in evidence_group:
                if len(evidence) >= 3 and evidence[2]:
                    wiki_ids.add(str(evidence[2]))
    return wiki_ids


def ensure_wiki_pages(data_dir: Path) -> Path:
    wiki_dir = data_dir / "wiki-pages"
    if wiki_dir.exists() and any(wiki_dir.glob("wiki-*.jsonl")):
        return wiki_dir
    zip_path = data_dir / "wiki-pages.zip"
    if not zip_path.exists():
        print(f"Downloading wiki pages zip to {zip_path} (large, ~1.5 GB) ...")
        urlretrieve(WIKI_ZIP_URL, zip_path)
    print(f"Extracting {zip_path} ...")
    with zipfile.ZipFile(zip_path, "r") as archive:
        archive.extractall(data_dir)
    return wiki_dir


def iter_wiki_pages(wiki_dir: Path, needed_ids: set[str]) -> Iterator[dict]:
    found = 0
    needed = set(needed_ids)
    for path in sorted(wiki_dir.glob("wiki-*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                page = json.loads(line)
                page_id = page.get("id")
                if page_id in needed:
                    yield page
                    found += 1
                    needed.discard(page_id)
                    if not needed:
                        return
    if needed:
        missing = len(needed)
        print(f"Warning: {missing} wiki pages were not found in local files.")


def gold_evidence_keys(claim: dict) -> list[tuple[str, int]]:
    if claim.get("evidence_wiki_url"):
        wiki_url = claim.get("evidence_wiki_url") or ""
        sentence_id = claim.get("evidence_sentence_id", -1)
        if wiki_url and sentence_id >= 0:
            return [(wiki_url, int(sentence_id))]
        return []
    keys: list[tuple[str, int]] = []
    for evidence_group in claim.get("evidence", []):
        for evidence in evidence_group:
            if len(evidence) >= 4 and evidence[2] and evidence[3] >= 0:
                keys.append((str(evidence[2]), int(evidence[3])))
    return keys
