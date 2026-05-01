"""This script patches external EDM repo for compatibility and GPU-to-CPU fallback in metric stage."""

from __future__ import annotations

from pathlib import Path
import argparse

def replace_once(text: str, old: str, new: str, tag: str) -> tuple[str, bool]:
    """Perform one replacement; keep original text if pattern is absent."""
    if new in text:
        return text, False
    if old not in text:
        raise RuntimeError(f"Patch target not found: {tag}")
    return text.replace(old, new, 1), True

def patch_distributed(edm_root: Path) -> bool:
    """Patch distributed.py so CPU mode does not force CUDA device."""
    path = edm_root / "torch_utils" / "distributed.py"
    text = path.read_text(encoding="utf-8")

    old = (
        "    backend = 'gloo' if os.name == 'nt' else 'nccl'\n"
        "    torch.distributed.init_process_group(backend=backend, init_method='env://')\n"
        "    torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))\n\n"
        "    sync_device = torch.device('cuda') if get_world_size() > 1 else None\n"
        "    training_stats.init_multiprocessing(rank=get_rank(), sync_device=sync_device)\n"
    )
    new = (
        "    force_cpu = os.environ.get('EDM_FORCE_CPU', '0') == '1'\n"
        "    use_cuda = torch.cuda.is_available() and (not force_cpu)\n\n"
        "    if use_cuda and os.name != 'nt':\n"
        "        backend = 'nccl'\n"
        "    else:\n"
        "        backend = 'gloo'\n\n"
        "    torch.distributed.init_process_group(backend=backend, init_method='env://')\n\n"
        "    if use_cuda:\n"
        "        torch.cuda.set_device(int(os.environ.get('LOCAL_RANK', '0')))\n\n"
        "    sync_device = torch.device('cuda') if (get_world_size() > 1 and use_cuda) else None\n"
        "    training_stats.init_multiprocessing(rank=get_rank(), sync_device=sync_device)\n"
    )

    patched_text, changed = replace_once(text, old, new, "distributed.py core block")
    if changed:
        path.write_text(patched_text, encoding="utf-8")
    return changed

def patch_generate(edm_root: Path) -> bool:
    """Patch generate.py to support automatic CPU fallback when CUDA is unavailable."""
    path = edm_root / "generate.py"
    text = path.read_text(encoding="utf-8")

    changed_any = False

    old_sig = "def main(network_pkl, outdir, subdirs, seeds, class_idx, max_batch_size, device=torch.device('cuda'), **sampler_kwargs):"
    new_sig = "def main(network_pkl, outdir, subdirs, seeds, class_idx, max_batch_size, device=None, **sampler_kwargs):"
    text, changed = replace_once(text, old_sig, new_sig, "generate.py signature")
    changed_any = changed_any or changed

    old_init = "    dist.init()\n"
    new_init = (
        "    if device is None:\n"
        "        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')\n\n"
        "    if device.type == 'cpu':\n"
        "        os.environ['EDM_FORCE_CPU'] = '1'\n\n"
        "    dist.init()\n"
    )
    text, changed = replace_once(text, old_init, new_init, "generate.py dist.init block")
    changed_any = changed_any or changed

    if changed_any:
        path.write_text(text, encoding="utf-8")
    return changed_any

def patch_fid(edm_root: Path) -> bool:
    """Patch fid.py so FID evaluation can run in CPU mode."""
    path = edm_root / "fid.py"
    text = path.read_text(encoding="utf-8")
    changed_any = False

    old_sig = "    num_workers=3, prefetch_factor=2, device=torch.device('cuda'),\n"
    new_sig = "    num_workers=3, prefetch_factor=2, device=None,\n"
    text, changed = replace_once(text, old_sig, new_sig, "fid.py function signature")
    changed_any = changed_any or changed

    old_open = "def calculate_inception_stats(\n"
    add_block = (
        "def calculate_inception_stats(\n"
    )
    if "force_cpu = os.environ.get('EDM_FORCE_CPU', '0') == '1'" not in text:
        marker = "    # Rank 0 goes first.\n"
        insert = (
            "    if device is None:\n"
            "        force_cpu = os.environ.get('EDM_FORCE_CPU', '0') == '1'\n"
            "        if torch.cuda.is_available() and (not force_cpu):\n"
            "            device = torch.device('cuda')\n"
            "        else:\n"
            "            device = torch.device('cpu')\n\n"
        )
        if marker not in text:
            raise RuntimeError("Patch target not found: fid.py device auto-select block")
        text = text.replace(marker, insert + marker, 1)
        changed_any = True

    if "os.environ['EDM_FORCE_CPU'] = '1'" not in text:
        old_calc = (
            "def calc(image_path, ref_path, num_expected, seed, batch):\n"
            "    \"\"\"Calculate FID for a given set of images.\"\"\"\n"
            "    torch.multiprocessing.set_start_method('spawn')\n"
        )
        new_calc = (
            "def calc(image_path, ref_path, num_expected, seed, batch):\n"
            "    \"\"\"Calculate FID for a given set of images.\"\"\"\n"
            "    if not torch.cuda.is_available():\n"
            "        os.environ['EDM_FORCE_CPU'] = '1'\n\n"
            "    torch.multiprocessing.set_start_method('spawn')\n"
        )
        text, changed = replace_once(text, old_calc, new_calc, "fid.py calc CPU flag")
        changed_any = changed_any or changed

        old_ref = (
            "def ref(dataset_path, dest_path, batch):\n"
            "    \"\"\"Calculate dataset reference statistics needed by 'calc'.\"\"\"\n"
            "    torch.multiprocessing.set_start_method('spawn')\n"
        )
        new_ref = (
            "def ref(dataset_path, dest_path, batch):\n"
            "    \"\"\"Calculate dataset reference statistics needed by 'calc'.\"\"\"\n"
            "    if not torch.cuda.is_available():\n"
            "        os.environ['EDM_FORCE_CPU'] = '1'\n\n"
            "    torch.multiprocessing.set_start_method('spawn')\n"
        )
        text, changed = replace_once(text, old_ref, new_ref, "fid.py ref CPU flag")
        changed_any = changed_any or changed

    if changed_any:
        path.write_text(text, encoding="utf-8")
    return changed_any

def main() -> None:
    """Main entrypoint that applies all EDM compatibility patches."""
    parser = argparse.ArgumentParser(description="Patch external EDM for compatibility")
    parser.add_argument("--edm-path", type=str, required=True, help="Path to external EDM repo")
    args = parser.parse_args()

    edm_root = Path(args.edm_path).resolve()
    if not edm_root.exists():
        raise FileNotFoundError(f"EDM path not found: {edm_root}")

    changed = False
    changed = patch_distributed(edm_root) or changed
    changed = patch_generate(edm_root) or changed
    changed = patch_fid(edm_root) or changed

    if changed:
        print("[OK] EDM compatibility patch applied.")
    else:
        print("[Skip] EDM compatibility patch already applied.")

if __name__ == "__main__":
    main()
