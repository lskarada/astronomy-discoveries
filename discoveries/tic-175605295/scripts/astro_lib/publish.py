"""1-command fail-closed publisher into public_repo/ (lskarada/astronomy-discoveries).

Refuses to stage or modify public_repo unless:
  1. `audit/verify_candidate.py --slug <slug>` exits 0 (Gate 2 PASS)
  2. `candidates/<slug>/gate3_verdict.json` records unanimous `GO` (Gate 3 PASS)

Never runs `git push` or posts externally — prints exact diff and push command for human review.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from . import ASTRONOMY_ROOT, CANDIDATES_DIR, PUBLIC_REPO_DIR


def compute_manifest(disc_dir: Path, card: dict, mcmc_conv: dict) -> dict:
    entries = []
    for p in sorted(disc_dir.rglob("*")):
        if p.is_file() and p.name != "verification_manifest.json":
            data = p.read_bytes()
            entries.append({"path": str(p.relative_to(disc_dir)), "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return {
        "repository": "https://github.com/lskarada/astronomy-discoveries",
        "object": card["object_title"],
        "author": "Lance Skarada (lance.skarada@gmail.com)",
        "epistemic_status": card["epistemic_status"],
        "mcmc_convergence": mcmc_conv,
        "files": entries,
    }


def upsert_catalogue(cat_path: Path, entry: dict) -> list[dict]:
    items = json.loads(cat_path.read_text()) if cat_path.exists() else []
    items = [x for x in items if x.get("slug") != entry["slug"]]
    items.append(entry)
    cat_path.write_text(json.dumps(items, indent=2) + "\n")
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Fail-closed Gate 4 publisher into public_repo/")
    ap.add_argument("--slug", required=True)
    args = ap.parse_args()
    slug = args.slug
    cand_dir = CANDIDATES_DIR / slug
    if not cand_dir.exists():
        raise SystemExit(f"Candidate directory missing: {cand_dir}")

    # 1. Fail-closed Gate 2 verification
    verifier = ASTRONOMY_ROOT / "audit/verify_candidate.py"
    rc = subprocess.run([sys.executable, str(verifier), "--slug", slug], check=False).returncode
    if rc != 0:
        raise SystemExit(f"PUBLISH BLOCKED: Gate 2 verifier failed (exit {rc}) for {slug}")

    # 2. Fail-closed Gate 3 red-team unanimous GO check
    g3_path = cand_dir / "gate3_verdict.json"
    if not g3_path.exists():
        raise SystemExit(f"PUBLISH BLOCKED: Missing Gate 3 verdict file {g3_path}")
    g3 = json.loads(g3_path.read_text())
    if g3.get("final_verdict") != "GO":
        raise SystemExit(f"PUBLISH BLOCKED: Gate 3 verdict is {g3.get('final_verdict')!r}, expected 'GO'")

    card = json.loads((cand_dir / "candidate_card.json").read_text())
    disc_dir = PUBLIC_REPO_DIR / "discoveries" / slug
    assets_dir = PUBLIC_REPO_DIR / "docs" / slug / "assets"
    disc_dir.mkdir(parents=True, exist_ok=True)
    assets_dir.mkdir(parents=True, exist_ok=True)

    # Sync verified figures & JSONs if staged under candidates/<slug>/results/
    res_dir = cand_dir / "results"
    if (res_dir / "figures").exists():
        (disc_dir / "figures").mkdir(exist_ok=True)
        for img in (res_dir / "figures").iterdir():
            if img.is_file():
                shutil.copy2(img, disc_dir / "figures" / img.name)
                shutil.copy2(img, assets_dir / img.name)

    mcmc_json = res_dir / "mcmc_results.json"
    mcmc_conv = json.loads(mcmc_json.read_text()).get("mcmc_convergence", {}) if mcmc_json.exists() else {}
    manifest = compute_manifest(disc_dir, card, mcmc_conv)
    mtxt = json.dumps(manifest, indent=2) + "\n"
    (disc_dir / "verification_manifest.json").write_text(mtxt)
    (assets_dir / "verification_manifest.json").write_text(mtxt)

    cat_items = upsert_catalogue(PUBLIC_REPO_DIR / "catalogue.json", card["catalogue_entry"])
    print(f"Gate 4 publish staging SUCCEEDED for {slug} ({len(manifest['files'])} hashed files, {len(cat_items)} catalogue entries).")
    subprocess.run(["git", "-C", str(PUBLIC_REPO_DIR), "status", "--short"], check=False)
    print("\nTo review & push (human approval required):")
    print(f"  python3 -m http.server -d {PUBLIC_REPO_DIR / 'docs'} 8000")
    print(f"  git -C {PUBLIC_REPO_DIR} add -A && git -C {PUBLIC_REPO_DIR} commit -m 'Publish {slug}' && git -C {PUBLIC_REPO_DIR} push origin main")


if __name__ == "__main__":
    main()
