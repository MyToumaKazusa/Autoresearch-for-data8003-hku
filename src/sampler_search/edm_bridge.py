"""Bridge to the external EDM codebase for image generation and FID evaluation."""

from __future__ import annotations

import importlib
import pickle
import re
import sys
import os
import socket
import shutil

import subprocess

from pathlib import Path

from typing import Any, Dict, Tuple, Optional

from .search_space import SamplerConfig, estimate_nfe

from .utils import ensure_dir

_GEN_MODULE_CACHE: Dict[str, Any] = {}
_NET_CACHE: Dict[tuple[str, str], Any] = {}

def _pick_free_port() -> int:
    """Request a free local port from OS to avoid distributed init conflicts."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])

def _run_command(command: list[str], cwd: Path, env: Optional[dict] = None) -> tuple[int, str, str]:
    """Execute a command in a specific working directory and return code/stdout/stderr."""
    merged_env = os.environ.copy()
    if env is not None:
        merged_env.update(env)

    merged_env["MASTER_ADDR"] = "127.0.0.1"
    merged_env["MASTER_PORT"] = str(_pick_free_port())
    merged_env["RANK"] = "0"
    merged_env["LOCAL_RANK"] = "0"
    merged_env["WORLD_SIZE"] = "1"

    result = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, env=merged_env)
    return result.returncode, result.stdout, result.stderr

def _extract_fid(text: str) -> Optional[float]:
    """Extract FID value from command output text."""
    patterns = [
        r"fid[^0-9]*([0-9]+\.[0-9]+)",
        r"FID[^0-9]*([0-9]+\.[0-9]+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            return float(match.group(1))

    numeric_matches = re.findall(r"[-+]?\d*\.\d+|\d+", text)
    if numeric_matches:
        return float(numeric_matches[-1])
    return None

def _resolve_torch_device(device: str):
    torch = importlib.import_module("torch")
    if "cuda" in (device or "").lower() and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")

def _get_edm_generate_module(edm_repo: Path):
    key = str(edm_repo.resolve())
    if key in _GEN_MODULE_CACHE:
        return _GEN_MODULE_CACHE[key]
    if key not in sys.path:
        sys.path.insert(0, key)
    module = importlib.import_module("generate")
    _GEN_MODULE_CACHE[key] = module
    return module

def _get_cached_network(edm_repo: Path, checkpoint: Path, device_obj):
    key = (str(checkpoint.resolve()), str(device_obj))
    if key in _NET_CACHE:
        return _NET_CACHE[key]
    repo_key = str(edm_repo.resolve())
    if repo_key not in sys.path:
        sys.path.insert(0, repo_key)
    dnnlib = importlib.import_module("dnnlib")
    with dnnlib.util.open_url(str(checkpoint), verbose=False) as handle:
        net = pickle.load(handle)["ema"].to(device_obj)
    _NET_CACHE[key] = net
    return net

def _generate_images_inprocess(
    edm_repo: Path,
    checkpoint: Path,
    output_dir: Path,
    sampler: SamplerConfig,
    num_images: int,
    batch_size: int,
    seed: int,
    device: str,
) -> None:
    torch = importlib.import_module("torch")
    np = importlib.import_module("numpy")
    pil_image = importlib.import_module("PIL.Image")

    module = _get_edm_generate_module(edm_repo)
    torch_device = _resolve_torch_device(device)
    net = _get_cached_network(edm_repo, checkpoint, torch_device)
    net.eval()
    if torch_device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

    ensure_dir(output_dir)
    all_seeds = list(range(int(seed), int(seed) + int(num_images)))

    sampler_kwargs: Dict[str, Any] = {
        "solver": sampler.solver,
        "num_steps": int(sampler.num_steps),
        "discretization": sampler.discretization,
        "schedule": sampler.schedule,
        "scaling": sampler.scaling,
        "S_churn": float(sampler.noise_scale) if sampler.stochastic else 0.0,
    }

    for start_idx in range(0, len(all_seeds), int(batch_size)):
        batch_seeds = all_seeds[start_idx : start_idx + int(batch_size)]
        if not batch_seeds:
            continue

        rnd = module.StackedRandomGenerator(torch_device, batch_seeds)
        latents = rnd.randn(
            [len(batch_seeds), net.img_channels, net.img_resolution, net.img_resolution],
            device=torch_device,
        )

        class_labels = None
        if getattr(net, "label_dim", 0):
            class_labels = torch.eye(net.label_dim, device=torch_device)[
                rnd.randint(net.label_dim, size=[len(batch_seeds)], device=torch_device)
            ]

        with torch.inference_mode():
            images = module.ablation_sampler(net, latents, class_labels, randn_like=rnd.randn_like, **sampler_kwargs)
        if not torch.isfinite(images).all():
            raise RuntimeError("Non-finite values detected in generated images")
        images_np = (
            (images * 127.5 + 128)
            .clip(0, 255)
            .to(torch.uint8)
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )

        for one_seed, image_np in zip(batch_seeds, images_np):
            image_path = output_dir / f"{int(one_seed):06d}.png"
            if image_np.shape[2] == 1:
                pil_image.fromarray(image_np[:, :, 0], "L").save(str(image_path))
            else:
                pil_image.fromarray(np.asarray(image_np), "RGB").save(str(image_path))

def run_trial(
    project_root: Path,
    edm_repo: Path,
    checkpoint: Path,
    output_dir: Path,
    sampler: SamplerConfig,
    num_images: int,
    batch_size: int,
    seed: int,
    device: str,
    fid_ref_stats: Optional[Path] = None,
    eval_device: str = "auto",
) -> Tuple[str, Optional[float], str]:
    """Run one sampling+evaluation trial and return status, FID, and notes."""
    if not edm_repo.exists():
        return "failed", None, "EDM repo not found. Run scripts/fetch_assets.ps1 first."

    if not checkpoint.exists():
        return "failed", None, "Checkpoint not found. Run scripts/fetch_assets.ps1 first."

    if output_dir.exists():
        shutil.rmtree(output_dir)
    ensure_dir(output_dir)

    nfe_estimate = estimate_nfe(sampler)

    try:
        _generate_images_inprocess(
            edm_repo=edm_repo,
            checkpoint=checkpoint,
            output_dir=output_dir,
            sampler=sampler,
            num_images=num_images,
            batch_size=batch_size,
            seed=seed,
            device=device,
        )
    except Exception as inproc_error:
        generate_command = [
            sys.executable,
            "generate.py",
            f"--outdir={str(output_dir)}",
            f"--network={str(checkpoint)}",
            f"--seeds={seed}-{seed + num_images - 1}",
            f"--batch={batch_size}",
            f"--solver={sampler.solver}",
            f"--steps={sampler.num_steps}",
            f"--disc={sampler.discretization}",
            f"--schedule={sampler.schedule}",
            f"--scaling={sampler.scaling}",
        ]

        if sampler.stochastic:
            generate_command.append(f"--S_churn={sampler.noise_scale}")

        gen_code, _gen_stdout, gen_stderr = _run_command(generate_command, cwd=edm_repo)
        if gen_code != 0:
            message = (
                f"Sampling failed. nfe_estimate={nfe_estimate}. "
                f"inproc_err={str(inproc_error)[:300]} stderr={gen_stderr[:500]}"
            )
            return "failed", None, message

    generated_count = len(list(output_dir.glob("*.png")))
    if generated_count < int(num_images):
        message = f"Sampling failed. nfe_estimate={nfe_estimate}. generated={generated_count}, expected={num_images}"
        return "failed", None, message

    if fid_ref_stats is None:
        ref_value = "https://nvlabs-fi-cdn.nvidia.com/edm/fid-refs/cifar10-32x32.npz"
    else:
        ref_value = str(fid_ref_stats)

    metrics_command = [
        sys.executable,
        "fid.py",
        "calc",
        f"--images={str(output_dir)}",
        f"--ref={ref_value}",
        f"--num={num_images}",
        f"--seed={seed}",
        f"--batch={batch_size}",
    ]

    def _run_metric_once(mode: str) -> tuple[int, str, str]:
        metric_env = os.environ.copy()
        if mode == "cpu":
            metric_env["EDM_FORCE_CPU"] = "1"
        else:
            metric_env.pop("EDM_FORCE_CPU", None)
        return _run_command(metrics_command, cwd=edm_repo, env=metric_env)

    metric_mode_used = None
    if eval_device == "gpu":
        met_code, met_stdout, met_stderr = _run_metric_once("gpu")
        metric_mode_used = "gpu"
    elif eval_device == "cpu":
        met_code, met_stdout, met_stderr = _run_metric_once("cpu")
        metric_mode_used = "cpu"
    else:
        first_code, first_stdout, first_stderr = _run_metric_once("gpu")
        if first_code == 0:
            met_code, met_stdout, met_stderr = first_code, first_stdout, first_stderr
            metric_mode_used = "gpu"
        else:
            second_code, second_stdout, second_stderr = _run_metric_once("cpu")
            met_code, met_stdout, met_stderr = second_code, second_stdout, second_stderr
            metric_mode_used = "cpu_fallback"
            if second_code != 0:
                merged_err = (
                    f"gpu_err={first_stderr[:300]} | cpu_err={second_stderr[:300]}"
                )
                return "failed", None, f"Metric failed. nfe_estimate={nfe_estimate}. stderr={merged_err}"

    if met_code != 0:
        message = f"Metric failed. nfe_estimate={nfe_estimate}. stderr={met_stderr[:500]}"
        return "failed", None, message

    fid_value = _extract_fid(met_stdout)

    if fid_value is None:
        message = "Metric completed but FID was not parsed from output."
        return "failed", None, message

    message = f"ok: nfe_estimate={nfe_estimate}, fid={fid_value:.4f}, seed={seed}, eval_mode={metric_mode_used}"
    return "ok", fid_value, message
