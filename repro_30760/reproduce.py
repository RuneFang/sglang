"""
repro_30760/reproduce.py
========================

Programmatic launcher for the issue #30760 deadlock reproducer.

It does three things:
  1. Puts the directory containing `usercustomize.py` on PYTHONPATH *before*
     importing sglang, so that every spawned TP worker auto-loads the injector
     (Python imports `usercustomize` at interpreter startup).
  2. Enables the injector via SGLANG_REPRO_30760=1 (unless you already set it).
  3. Launches a TP=4 HiCache-enabled sglang server with --model-path passed on
     the command line (default: a small model for fast smoke testing).

Usage:
    python repro_30760/reproduce.py <MODEL_PATH> [extra sglang args...]

The companion run_repro.sh wraps this with a client + deadlock detection +
py-spy stack capture, so you normally do NOT need to run this directly.
"""

import os
import sys

# Ensure usercustomize is importable in THIS process and in spawned workers.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# The injector is gated on this env var. Default it on so the script is
# self-contained; you can pre-set it to "0" to run WITHOUT the divergence
# simulation (the "fixed" control path, if the source is patched).
os.environ.setdefault("SGLANG_REPRO_30760", "1")


def main():
    from sglang.srt.entrypoints.http_server import launch_server
    from sglang.srt.server_args import prepare_server_args

    if len(sys.argv) < 2:
        print(
            "usage: python repro_30760/reproduce.py <MODEL_PATH> "
            "[extra sglang args...]",
            file=sys.stderr,
        )
        sys.exit(2)

    model_path = sys.argv[1]
    extra = sys.argv[2:]

    # Build ServerArgs from model_path + extra CLI tokens (sglang accepts the
    # same flags as `python -m sglang.launch_server`).
    server_args = prepare_server_args(
        ["--model-path", model_path] + extra
    )

    print(
        "[repro #30760] launching server (TP=%d, hicache=%s, injector=%s)"
        % (
            server_args.tp_size,
            server_args.enable_hierarchical_cache,
            os.environ.get("SGLANG_REPRO_30760"),
        ),
        flush=True,
    )
    launch_server(server_args)


if __name__ == "__main__":
    main()
