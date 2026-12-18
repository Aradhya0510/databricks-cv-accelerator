"""Process launching for multi-GPU training.

HF Trainer runs real DDP only when there is one process per GPU; a single
process that sees several GPUs silently falls back to DataParallel, which is
slower and changes the effective batch size.  Something therefore has to fan
out the processes, and on AI Runtime that is one of two launchers:

* **Scripts** (``databricks air run``, ``ai_runtime_task``, SSH): AI Runtime
  runs the command once per node and populates ``NUM_NODES``, ``NODE_RANK``, ``WORLD_SIZE``,
  ``LOCAL_WORLD_SIZE``, ``MASTER_ADDR`` and ``MASTER_PORT``.  The script
  relaunches itself under ``torchrun``, built here from those variables.
* **Notebooks**: ``serverless_gpu``'s ``@distributed``, driven from
  :meth:`TrainingEngine.train`.
"""

from __future__ import annotations

import os
import subprocess
import sys
from typing import List, Mapping, Optional, Sequence

def build_torchrun_argv(
    script: str,
    script_args: Sequence[str],
    nproc_per_node: int,
    env: Optional[Mapping[str, str]] = None,
) -> List[str]:
    """Return the argv that runs *script* under ``torchrun`` on this node.

    Single node uses ``--standalone``.  Multi-node uses a static rendezvous at
    AI Runtime's ``MASTER_ADDR:MASTER_PORT`` with the ``NODE_RANK`` it sets on
    every node, so the workers' store is that same address and port.

    c10d rendezvous is deliberately not used: on AI Runtime it hangs.  c10d
    hands the workers the rank-0 node's *hostname* as their store address,
    every node's hostname is ``main.host.local``, so the workers on the other
    nodes connect to themselves and wait forever.  A missing coordination
    variable therefore fails here, with a message, instead of hanging.
    """
    env = os.environ if env is None else env
    nodes = int(env.get("NUM_NODES", "1"))

    argv = [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={nproc_per_node}"]
    if nodes > 1:
        missing = [k for k in ("NODE_RANK", "MASTER_ADDR", "MASTER_PORT") if not env.get(k)]
        if missing:
            raise RuntimeError(
                f"NUM_NODES={nodes} but {', '.join(missing)} {'is' if len(missing) == 1 else 'are'} not set; AI Runtime sets "
                f"NODE_RANK, MASTER_ADDR and MASTER_PORT on multi-node tasks."
            )
        argv += [
            f"--nnodes={nodes}",
            f"--node_rank={env['NODE_RANK']}",
            f"--master_addr={env['MASTER_ADDR']}",
            f"--master_port={env['MASTER_PORT']}",
        ]
    else:
        argv.append("--standalone")

    return argv + [script, *script_args]


def run_torchrun(script: str, script_args: Sequence[str], nproc_per_node: int) -> int:
    """Run *script* under ``torchrun`` and return its exit code."""
    argv = build_torchrun_argv(script, script_args, nproc_per_node)
    print("Launching:", " ".join(argv), flush=True)
    return subprocess.call(argv)
