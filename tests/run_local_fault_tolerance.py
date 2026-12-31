#!/usr/bin/env python3
"""End-to-end local fault-tolerance test harness for Petals.

Spawns a private localhost DHT, multiple Petals servers with overlapping block
coverage, runs a single-process Hugging Face greedy reference (released before
spawning servers to save memory on 8 GB Macs), then executes greedy decoding
while sending SIGKILL to the active target server mid-generation.

Heavy dependencies (torch, transformers, petals, hivemind) are imported lazily
so `--help` works without them installed.
"""

from __future__ import annotations

import argparse
import gc
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

PEER_MADDR_RE = re.compile(
    r"/ip4/127\.0\.0\.1/tcp/\d+/p2p/[123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz]+"
)
SERVER_PEER_ID_RE = re.compile(
    r"Running a server on .*?/p2p/([123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz]+)"
)


@dataclass
class ServerSpec:
    name: str
    start: int
    end: int


@dataclass
class RunningServer:
    spec: ServerSpec
    port: int
    log_path: Path
    log_fh: object
    proc: subprocess.Popen
    peer_id: Optional[str] = None


def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def kill_process_tree(proc: subprocess.Popen, sig: int) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except ProcessLookupError:
        return
    except Exception:
        try:
            proc.send_signal(sig)
        except ProcessLookupError:
            return


def stop_process_gracefully(proc: subprocess.Popen, timeout: float = 5.0) -> None:
    if proc.poll() is not None:
        return
    kill_process_tree(proc, signal.SIGTERM)
    try:
        proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_process_tree(proc, signal.SIGKILL)
        try:
            proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            pass


def build_scenario_specs(scenario: str, num_layers: int) -> Tuple[List[ServerSpec], Tuple[int, int]]:
    if scenario == "tail":
        if num_layers < 2:
            raise SystemExit(f"[-] Model needs >= 2 layers for 'tail' scenario (got {num_layers})")
        mid = max(1, num_layers // 2)
        specs = [
            ServerSpec("S0", 0, mid),
            ServerSpec("S1", mid, num_layers),
            ServerSpec("S1_bak", mid, num_layers),
        ]
        return specs, (mid, num_layers)

    if scenario == "mid":
        if num_layers < 3:
            raise SystemExit(f"[-] Model needs >= 3 layers for 'mid' scenario (got {num_layers})")
        a = max(1, num_layers // 3)
        b = max(a + 1, (2 * num_layers) // 3)
        specs = [
            ServerSpec("S0", 0, a),
            ServerSpec("S1", a, b),
            ServerSpec("S1_bak", a, b),
            ServerSpec("S2", b, num_layers),
        ]
        return specs, (a, b)

    if scenario == "split":
        if num_layers < 4:
            raise SystemExit(f"[-] Model needs >= 4 layers for 'split' scenario (got {num_layers})")
        a = max(1, num_layers // 4)
        b = max(a + 2, (3 * num_layers) // 4)
        m = (a + b) // 2
        specs = [
            ServerSpec("S0", 0, a),
            ServerSpec("S1", a, b),
            ServerSpec("S1a_bak", a, m),
            ServerSpec("S1b_bak", m, b),
            ServerSpec("S2", b, num_layers),
        ]
        return specs, (a, b)

    raise SystemExit(f"[-] Unknown scenario: {scenario}")


def resolve_device_and_dtype(device_arg: str, dtype_arg: str) -> Tuple[str, str]:
    import torch

    if device_arg == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = device_arg

    if dtype_arg == "auto":
        dtype_name = "float16" if device in ("cuda", "mps") else "float32"
    else:
        dtype_name = dtype_arg
        if device == "cpu" and dtype_name == "float16":
            raise SystemExit("[-] float16 is not supported on CPU by Petals servers; use float32 or bfloat16.")

    return device, dtype_name


def torch_dtype_from_name(dtype_name: str):
    import torch

    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[dtype_name]


def clear_device_cache(device: str) -> None:
    import torch

    gc.collect()
    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()
    elif device == "mps" and hasattr(torch, "mps"):
        torch.mps.empty_cache()


def run_reference_generation(
    model_name: str,
    prompt_ids,
    *,
    device: str,
    dtype_name: str,
    max_new_tokens: int,
) -> List[int]:
    import torch
    from transformers import AutoModelForCausalLM

    dtype = torch_dtype_from_name(dtype_name)
    print(f"[*] Running single-process reference generation on {device} ({dtype_name})...")
    ref_model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        low_cpu_mem_usage=True,
    )
    ref_model.eval()
    ref_model.to(device)
    with torch.inference_mode():
        prompt_dev = prompt_ids.to(device)
        attn_mask = torch.ones_like(prompt_dev)
        out = ref_model.generate(
            prompt_dev,
            attention_mask=attn_mask,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    ref_tokens = out[0, prompt_ids.shape[1] :].cpu().tolist()
    del ref_model, out
    clear_device_cache(device)
    return ref_tokens


def wait_for_regex(log_path: Path, proc: subprocess.Popen, pattern: re.Pattern, timeout: float, label: str) -> str:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"{label} exited early (code={proc.returncode}). Log tail:\n{tail}")
        if log_path.is_file():
            text = log_path.read_text(encoding="utf-8", errors="replace")
            match = pattern.search(text)
            if match:
                return match.group(0) if pattern.groups == 0 else match.group(1)
        time.sleep(0.25)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-2000:] if log_path.is_file() else ""
    raise TimeoutError(f"Timed out waiting for {label} after {timeout:.0f}s. Log tail:\n{tail}")


def wait_for_servers_online(
    bootstrap_maddr: str,
    dht_prefix: str,
    num_layers: int,
    servers: List[RunningServer],
    timeout: float,
) -> None:
    from hivemind import DHT

    from petals.data_structures import UID_DELIMITER, ServerState
    from petals.utils.dht import get_remote_module_infos

    block_uids = [f"{dht_prefix}{UID_DELIMITER}{i}" for i in range(num_layers)]
    expected_peers = {srv.peer_id for srv in servers if srv.peer_id}
    dht = DHT(initial_peers=[bootstrap_maddr], client_mode=True, start=True)
    try:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            for srv in servers:
                if srv.proc.poll() is not None:
                    tail = srv.log_path.read_text(encoding="utf-8", errors="replace")[-2000:]
                    raise RuntimeError(f"Server {srv.spec.name} exited early (code={srv.proc.returncode}):\n{tail}")
            infos = get_remote_module_infos(dht, block_uids, latest=True)
            online_by_peer: Dict[str, set[int]] = {}
            for block_idx, info in enumerate(infos):
                for peer_id, srv_info in info.servers.items():
                    if srv_info.state == ServerState.ONLINE:
                        online_by_peer.setdefault(peer_id.to_base58(), set()).add(block_idx)

            all_ready = True
            for srv in servers:
                assert srv.peer_id is not None
                hosted = online_by_peer.get(srv.peer_id, set())
                needed = set(range(srv.spec.start, srv.spec.end))
                if not needed.issubset(hosted):
                    all_ready = False
                    break
            if all_ready and expected_peers.issubset(online_by_peer.keys()):
                return
            time.sleep(1.0)

        raise TimeoutError(f"Timed out waiting for all {len(servers)} servers to report ONLINE in DHT.")
    finally:
        dht.shutdown()


def snapshot_route(sess) -> List[Tuple[str, int, int]]:
    route = []
    for ss in getattr(sess, "_server_sessions", ()):
        span = ss.span
        route.append((span.peer_id.to_base58(), int(span.start), int(span.end)))
    return route


def find_active_peer_for_span(route: List[Tuple[str, int, int]], target_span: Tuple[int, int]) -> Optional[str]:
    t_start, t_end = target_span
    for peer_id, start, end in route:
        if start <= t_start and end >= t_end:
            return peer_id
    for peer_id, start, end in route:
        if start < t_end and end > t_start:
            return peer_id
    return None


def run_scenario(
    scenario: str,
    args: argparse.Namespace,
    *,
    num_layers: int,
    tokenizer,
    prompt_ids,
    ref_tokens: Optional[List[int]],
    device: str,
    dtype_name: str,
    log_root: Path,
) -> bool:
    import torch

    from petals import AutoDistributedModelForCausalLM

    specs, target_span = build_scenario_specs(scenario, num_layers)
    scenario_dir = log_root / scenario
    scenario_dir.mkdir(parents=True, exist_ok=True)
    dht_prefix = f"{args.dht_prefix}_{scenario}"

    print(f"\n=== Scenario: {scenario} (layers={num_layers}, target_span={target_span[0]}:{target_span[1]}) ===")
    for sp in specs:
        print(f"    - {sp.name}: blocks {sp.start}:{sp.end}")

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PETALS_MAX_RETRIES"] = str(args.max_retries)
    env["no_proxy"] = "*"

    bootstrap_port = find_free_port()
    bootstrap_log = scenario_dir / "bootstrap.log"
    bootstrap_fh = open(bootstrap_log, "w", encoding="utf-8")
    bootstrap_proc: Optional[subprocess.Popen] = None
    running_servers: List[RunningServer] = []
    dist_model = None

    try:
        bootstrap_cmd = [
            sys.executable,
            "-m",
            "petals.cli.run_dht",
            "--host_maddrs",
            f"/ip4/127.0.0.1/tcp/{bootstrap_port}",
            "--announce_maddrs",
            f"/ip4/127.0.0.1/tcp/{bootstrap_port}",
        ]
        bootstrap_proc = subprocess.Popen(
            bootstrap_cmd,
            stdout=bootstrap_fh,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
        bootstrap_maddr = wait_for_regex(bootstrap_log, bootstrap_proc, PEER_MADDR_RE, 60.0, "run_dht")
        print(f"[*] DHT bootstrap ready: {bootstrap_maddr}")

        for spec in specs:
            srv_port = find_free_port()
            log_path = scenario_dir / f"{spec.name}.log"
            log_fh = open(log_path, "w", encoding="utf-8")
            srv_cmd = [
                sys.executable,
                "-m",
                "petals.cli.run_server",
                args.model,
                "--dht_prefix",
                dht_prefix,
                "--block_indices",
                f"{spec.start}:{spec.end}",
                "--initial_peers",
                bootstrap_maddr,
                "--host_maddrs",
                f"/ip4/127.0.0.1/tcp/{srv_port}",
                "--announce_maddrs",
                f"/ip4/127.0.0.1/tcp/{srv_port}",
                "--device",
                device,
                "--torch_dtype",
                dtype_name,
                "--quant_type",
                "none",
                "--throughput",
                "100",
                "--balance_quality",
                "0.0",
                "--num_handlers",
                "2",
                "--no_auto_relay",
                "--skip_reachability_check",
                "--attn_cache_tokens",
                str(args.attn_cache_tokens),
                "--update_period",
                "15",
            ]
            proc = subprocess.Popen(
                srv_cmd,
                stdout=log_fh,
                stderr=subprocess.STDOUT,
                env=env,
                start_new_session=True,
            )
            running_servers.append(RunningServer(spec=spec, port=srv_port, log_path=log_path, log_fh=log_fh, proc=proc))

        for srv in running_servers:
            srv.peer_id = wait_for_regex(srv.log_path, srv.proc, SERVER_PEER_ID_RE, args.startup_timeout, srv.spec.name)
            print(f"[*] Server {srv.spec.name} ({srv.spec.start}:{srv.spec.end}) peer_id={srv.peer_id}")

        print("[*] Waiting for all servers to advertise ONLINE in DHT...")
        wait_for_servers_online(bootstrap_maddr, dht_prefix, num_layers, running_servers, args.startup_timeout)
        print("[*] All servers ONLINE.")

        dtype = torch_dtype_from_name(dtype_name)
        dist_model = AutoDistributedModelForCausalLM.from_pretrained(
            args.model,
            initial_peers=[bootstrap_maddr],
            dht_prefix=dht_prefix,
            torch_dtype=dtype,
            max_retries=args.max_retries,
            min_backoff=0.1,
            max_backoff=2.0,
            connect_timeout=5.0,
        )
        dist_model.eval()
        dist_model.to(device)

        peer_to_server = {srv.peer_id: srv for srv in running_servers if srv.peer_id}
        max_len = int(prompt_ids.shape[1]) + args.max_new_tokens + 4
        generated_tokens: List[int] = []
        step_latencies_ms: List[float] = []
        route_before: List[Tuple[str, int, int]] = []
        route_after: List[Tuple[str, int, int]] = []
        killed_srv: Optional[RunningServer] = None
        recovery_ms: Optional[float] = None

        with torch.inference_mode():
            with dist_model.inference_session(max_length=max_len) as sess:
                cur_input = prompt_ids.to(device)
                for step_idx in range(args.max_new_tokens):
                    if step_idx == args.kill_at_token:
                        target_peer = find_active_peer_for_span(route_before, target_span)
                        if target_peer is None or target_peer not in peer_to_server:
                            raise RuntimeError(
                                f"Could not map active target span {target_span} in route {route_before}"
                            )
                        killed_srv = peer_to_server[target_peer]
                        print(
                            f"[!] Injecting SIGKILL at token {step_idx} -> "
                            f"{killed_srv.spec.name} ({killed_srv.spec.start}:{killed_srv.spec.end}, "
                            f"pid={killed_srv.proc.pid}, peer={killed_srv.peer_id})"
                        )
                        kill_process_tree(killed_srv.proc, signal.SIGKILL)
                        try:
                            killed_srv.proc.wait(timeout=5.0)
                        except subprocess.TimeoutExpired:
                            pass

                    t0 = time.perf_counter()
                    logits = dist_model(cur_input).logits
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    step_latencies_ms.append(dt_ms)
                    next_token_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
                    generated_tokens.append(next_token_id)

                    if step_idx == 0:
                        route_before = snapshot_route(sess)
                        print(f"[*] Route before fault: {route_before}")
                    if step_idx == args.kill_at_token:
                        recovery_ms = dt_ms
                        route_after = snapshot_route(sess)
                        print(f"[*] Route after fault : {route_after}")

                    cur_input = torch.tensor([[next_token_id]], dtype=torch.long, device=device)

        dead_peer_removed = killed_srv is not None and all(
            peer_id != killed_srv.peer_id for peer_id, _s, _e in route_after
        )
        split_ok = True
        if scenario == "split":
            covering = [
                entry for entry in route_after if entry[1] < target_span[1] and entry[2] > target_span[0]
            ]
            split_ok = len(covering) >= 2

        print(f"[*] Recovery step latency: {recovery_ms:.1f} ms")
        if step_latencies_ms:
            steady = [
                lat for idx, lat in enumerate(step_latencies_ms) if idx not in (0, args.kill_at_token)
            ]
            if steady:
                print(f"[*] Median steady decode : {sorted(steady)[len(steady) // 2]:.1f} ms/tok")

        gen_text = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        print(f"[*] Distributed output   : {gen_text!r}")

        exact_match = None
        if ref_tokens is not None:
            matches = sum(1 for a, b in zip(generated_tokens, ref_tokens) if a == b)
            exact_match = matches == len(ref_tokens)
            ref_text = tokenizer.decode(ref_tokens, skip_special_tokens=True)
            print(f"[*] Reference output     : {ref_text!r}")
            print(f"[*] Token match          : {matches}/{len(ref_tokens)} (exact={exact_match})")

        passed = bool(dead_peer_removed and split_ok)
        status = "PASS" if passed else "FAIL"
        print(f"[{status}] scenario={scenario} dead_peer_removed={dead_peer_removed} split_ok={split_ok}")
        return passed
    finally:
        if dist_model is not None:
            del dist_model
            clear_device_cache(device)
        for srv in running_servers:
            stop_process_gracefully(srv.proc)
            srv.log_fh.close()
        if bootstrap_proc is not None:
            stop_process_gracefully(bootstrap_proc)
        bootstrap_fh.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run end-to-end local multi-process Petals fault-tolerance tests."
    )
    parser.add_argument("--model", required=True, help="Hugging Face repo ID or local model directory")
    parser.add_argument("--device", choices=["auto", "mps", "cpu", "cuda"], default="auto")
    parser.add_argument("--torch-dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    parser.add_argument("--scenario", choices=["tail", "mid", "split", "all"], default="tail")
    parser.add_argument("--kill-at-token", type=int, default=8, help="Decode token index (1-based step) to SIGKILL")
    parser.add_argument("--max-new-tokens", type=int, default=20, help="Total greedy tokens to generate")
    parser.add_argument("--attn-cache-tokens", type=int, default=2048, help="Server KV cache tokens to preallocate")
    parser.add_argument(
        "--prompt",
        default="Explain in two sentences why distributed fault tolerance matters.",
        help="Prompt string for greedy generation",
    )
    parser.add_argument("--skip-ref", action="store_true", help="Skip single-process HF reference generation")
    parser.add_argument("--keep-logs", action="store_true", help="Keep server/DHT logs after completion")
    parser.add_argument("--log-dir", default="", help="Optional directory for logs (implies --keep-logs)")
    parser.add_argument("--startup-timeout", type=float, default=180.0, help="Timeout waiting for servers ONLINE")
    parser.add_argument("--dht-prefix", default="local_ft_test", help="DHT prefix for the private local swarm")
    parser.add_argument("--max-retries", type=int, default=5, help="Petals client max_retries")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.kill_at_token < 1 or args.kill_at_token >= args.max_new_tokens:
        raise SystemExit(
            f"[-] --kill-at-token ({args.kill_at_token}) must be >= 1 and < --max-new-tokens ({args.max_new_tokens})."
        )

    from transformers import AutoConfig, AutoTokenizer

    device, dtype_name = resolve_device_and_dtype(args.device, args.torch_dtype)
    print(f"[*] Model={args.model} | device={device} | dtype={dtype_name}")

    cfg = AutoConfig.from_pretrained(args.model)
    num_layers = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 0)))
    if num_layers <= 0:
        raise SystemExit(f"[-] Could not determine num_hidden_layers from config for {args.model}")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompt_ids = tokenizer(args.prompt, return_tensors="pt")["input_ids"]
    print(f"[*] Prompt tokens: {prompt_ids.shape[1]} | num_layers: {num_layers}")

    ref_tokens: Optional[List[int]] = None
    if not args.skip_ref:
        ref_tokens = run_reference_generation(
            args.model,
            prompt_ids,
            device=device,
            dtype_name=dtype_name,
            max_new_tokens=args.max_new_tokens,
        )

    keep_logs = args.keep_logs or bool(args.log_dir)
    if args.log_dir:
        log_root = Path(args.log_dir).expanduser().resolve()
        log_root.mkdir(parents=True, exist_ok=True)
        created_tmp = False
    else:
        log_root = Path(tempfile.mkdtemp(prefix="petals_local_ft_"))
        created_tmp = True

    scenarios = ["tail", "mid", "split"] if args.scenario == "all" else [args.scenario]
    results: Dict[str, bool] = {}
    try:
        for scenario in scenarios:
            results[scenario] = run_scenario(
                scenario,
                args,
                num_layers=num_layers,
                tokenizer=tokenizer,
                prompt_ids=prompt_ids,
                ref_tokens=ref_tokens,
                device=device,
                dtype_name=dtype_name,
                log_root=log_root,
            )
    finally:
        if created_tmp and not keep_logs:
            shutil.rmtree(log_root, ignore_errors=True)
        else:
            print(f"[*] Logs preserved at: {log_root}")

    print("\n=== Summary ===")
    for name, ok in results.items():
        print(f"  {name}: {'PASS' if ok else 'FAIL'}")
    return 0 if all(results.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
