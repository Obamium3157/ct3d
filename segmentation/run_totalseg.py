"""Entrypoint executed by the separate, locked segmentation environment."""

import argparse
import json
import os
import sys
import traceback
from pathlib import Path


def peak_memory_bytes():
    if sys.platform != "win32":
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return rss if sys.platform == "darwin" else rss * 1024

    import ctypes
    from ctypes import wintypes

    class MemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", wintypes.DWORD),
            ("page_fault_count", wintypes.DWORD),
            ("peak_working_set_size", ctypes.c_size_t),
            ("working_set_size", ctypes.c_size_t),
            ("remaining_counters", ctypes.c_size_t * 6),
        ]

    counters = MemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    get_process = ctypes.windll.kernel32.GetCurrentProcess
    get_process.restype = wintypes.HANDLE
    if not ctypes.windll.psapi.GetProcessMemoryInfo(
        wintypes.HANDLE(get_process()), ctypes.byref(counters), counters.cb
    ):
        raise ctypes.WinError()
    return counters.peak_working_set_size


def main():
    from importlib.metadata import version

    if version("TotalSegmentator") != "2.18.0":
        raise RuntimeError("Use TotalSegmentator 2.18.0 from the locked environment")

    import torch
    from totalsegmentator import python_api
    from totalsegmentator.bin.TotalSegmentator import main as totalseg_main
    from totalsegmentator.config import get_weights_dir
    from totalsegmentator.map_tasks_config import TASK_ID_WEIGHTS_CONFIGS
    from totalsegmentator.registry import get_task_classes

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--structures", nargs="+", required=True)
    options, cli_args = parser.parse_known_args()
    if set(options.structures) - set(get_task_classes("total").values()):
        raise ValueError("A requested structure is unavailable in task 'total'")
    report_path = Path(cli_args[cli_args.index("--report") + 1])

    # Keep upstream configuration and prediction counters local to this attempt.
    config_dir = Path(os.environ["TOTALSEG_HOME_DIR"])
    config_dir.mkdir()
    (config_dir / "config.json").write_text(
        json.dumps(
            {
                "send_usage_stats": False,
                "statistics_disclaimer_shown": True,
                "prediction_counter": 0,
            }
        ),
        encoding="utf-8",
    )
    weight_sets = {}

    def require_local_weights(task_id):
        info = TASK_ID_WEIGHTS_CONFIGS[task_id]
        folder = get_weights_dir() / (info.get("rel_path") or "") / info["foldername"]
        if not folder.is_dir():
            raise FileNotFoundError(
                f"Missing local weights for Dataset{task_id}. See "
                "docs/segmentation-environment.md for the download command."
            )
        weight_sets[task_id] = info["version"]

    python_api.download_pretrained_weights = require_local_weights
    device_index = cli_args.index("--device") + 1
    if cli_args[device_index] == "gpu" and not torch.cuda.is_available():
        print(
            "CUDA unavailable. Running on CPU. This may take longer.", file=sys.stderr
        )
        cli_args[device_index] = "cpu"
    sys.argv[1:] = cli_args
    try:
        totalseg_main()
    except RuntimeError as error:
        message = str(error).lower()
        if cli_args[device_index] == "gpu" and (
            isinstance(error, torch.cuda.OutOfMemoryError)
            or ("cuda" in message and "out of memory" in message)
        ):
            traceback.print_exc()
            return 75
        raise

    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["peak_memory_bytes"] = peak_memory_bytes()
    report["weights_version"] = ",".join(
        f"{task_id}:{release}" for task_id, release in sorted(weight_sets.items())
    )
    report_path.write_text(json.dumps(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
