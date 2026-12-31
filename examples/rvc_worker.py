"""Persistent Applio RVC conversion worker using a line-based JSON protocol."""

from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any


READY_PREFIX = "RVC_READY "
RESULT_PREFIX = "RVC_RESULT "


def _emit(prefix: str, payload: dict[str, Any]) -> None:
    print(prefix + json.dumps(payload, ensure_ascii=True), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--applio-dir", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--index", required=True)
    args = parser.parse_args()

    applio_dir = Path(args.applio_dir).resolve()
    os.chdir(applio_dir)
    sys.path.insert(0, str(applio_dir))

    try:
        from core import run_infer_script
    except Exception as exc:
        _emit(READY_PREFIX, {"ok": False, "error": str(exc)})
        raise

    _emit(READY_PREFIX, {"ok": True})
    for raw_line in sys.stdin:
        try:
            request = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        if request.get("command") == "shutdown":
            break

        job_id = str(request.get("id", ""))
        try:
            run_infer_script(
                pitch=int(request.get("pitch", 0)),
                index_rate=float(request.get("index_rate", 0.70)),
                volume_envelope=0.60,
                protect=0.45,
                f0_method="rmvpe",
                input_path=str(request["input_path"]),
                output_path=str(request["output_path"]),
                pth_path=str(args.model),
                index_path=str(args.index),
                split_audio=False,
                f0_autotune=False,
                f0_autotune_strength=1.0,
                proposed_pitch=False,
                proposed_pitch_threshold=155.0,
                clean_audio=False,
                clean_strength=0.7,
                export_format="WAV",
                embedder_model="contentvec",
                sid=0,
            )
            output_path = Path(request["output_path"])
            if not output_path.exists() or output_path.stat().st_size < 4096:
                raise RuntimeError("Applio did not produce a playable audio file")
            _emit(RESULT_PREFIX, {"id": job_id, "ok": True})
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            _emit(RESULT_PREFIX, {"id": job_id, "ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
