from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

from eval_instrument import evaluate_files
from recommend_synthesis import analyze_file

TIER_ORDER = {"procedural": 0, "dwts": 1, "ddsp": 2}
ENGINE_BY_GROUP = {
    "struck_strings": "modal",
    "mallets_percussion": "modal",
    "plucked_strings": "waveguide",
    "winds": "noise_subtractive",
    "bowed_strings": "noise_subtractive",
}
GROUPS = tuple(ENGINE_BY_GROUP)


def choose_tier(ranking: list[dict[str, Any]], margin_points: float = 15.0) -> str:
    if not ranking:
        raise ValueError("ranking must contain at least one method")
    ordered = sorted(ranking, key=lambda row: float(row["score_normalized"]), reverse=True)
    top = float(ordered[0]["score_normalized"]) * 100.0
    close = [row for row in ordered if top - float(row["score_normalized"]) * 100.0 <= margin_points]
    return min((str(row["id"]) for row in close), key=TIER_ORDER.__getitem__)


def _instrument_id(path: Path) -> str:
    value = re.sub(r"[^A-Za-z0-9_-]+", "_", path.stem).strip("_").lower()
    return value or "sample"


def audit_folder(
    input_dir: Path,
    *,
    group: str,
    synth_dir: Path | None = None,
    skip_rejected: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if group not in GROUPS:
        raise ValueError(f"unknown group {group!r}; choose from {', '.join(GROUPS)}")
    if not input_dir.is_dir():
        raise NotADirectoryError(input_dir)
    files = sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() == ".wav")
    rows: list[dict[str, Any]] = []
    routes: list[dict[str, Any]] = []
    for path in files:
        analysis = analyze_file(path)
        quality = analysis["sample_quality"]
        quality_status = str(quality["status"])
        blocked = quality_status == "REJECT"
        if skip_rejected and blocked:
            continue
        tier = choose_tier(analysis["ranking"])
        active_tier = None if blocked else tier
        route = {
            "instrument_id": _instrument_id(path),
            "family_group": group,
            "ref_wav": path.relative_to(input_dir).as_posix(),
            "sample_quality_status": quality_status,
            "sample_quality": quality,
            "recommended_tier": tier,
            "active_tier": active_tier,
            "engine": None if blocked else (ENGINE_BY_GROUP[group] if tier == "procedural" else tier),
            "routing_status": "blocked_sample_quality" if blocked else "ready",
            "blocked": blocked,
            "fallback_stage": "none",
            "ranking": analysis["ranking"],
            "hybrid_hint": analysis["hybrid_hint"],
            "reasons": analysis["reasons"],
        }
        routes.append(route)
        synth_path = (synth_dir / path.relative_to(input_dir)) if synth_dir is not None else None
        eval_result = evaluate_files(path, synth_path, group) if synth_path is not None and synth_path.is_file() else None
        rows.append({
            "file": path.relative_to(input_dir).as_posix(),
            "group": group,
            "quality_status": quality_status,
            "warnings": ";".join(quality["warnings"]),
            "recommended_tier": tier,
            "active_tier": active_tier or "blocked",
            "engine": route["engine"] or "blocked",
            "evaluation_status": eval_result["status"] if eval_result else "not_run",
            "evaluation_score": eval_result["final_score"] if eval_result else "",
            "vetoes": ";".join(eval_result["vetoes"]) if eval_result else "",
        })
    manifest = {
        "schema_version": 1,
        "mode": "offline_first",
        "tie_breaker": "within_15_points_choose_procedural_then_dwts_then_ddsp",
        "instruments": routes,
    }
    return rows, manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit a WAV folder and optionally create a routing manifest.")
    parser.add_argument("input_dir", type=Path, help="folder recursively scanned for WAV files")
    parser.add_argument("--group", choices=GROUPS, default="struck_strings")
    parser.add_argument("--synth-dir", type=Path, help="optional candidate WAV folder with matching relative paths")
    parser.add_argument("--csv", type=Path, help="write a CSV summary to this path")
    parser.add_argument("--output", type=Path, default=Path("synthesis_routing.json"))
    parser.add_argument("--skip-rejected", action="store_true")
    parser.add_argument("--apply", action="store_true", help="write the routing JSON (default prints it)")
    args = parser.parse_args(argv)
    rows, manifest = audit_folder(args.input_dir, group=args.group, synth_dir=args.synth_dir, skip_rejected=args.skip_rejected)
    if args.csv:
        args.csv.parent.mkdir(parents=True, exist_ok=True)
        with args.csv.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["file", "group", "quality_status"])
            writer.writeheader()
            writer.writerows(rows)
    if args.apply:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"AUDIT OK: {len(rows)} WAV files -> {args.output}")
    else:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())