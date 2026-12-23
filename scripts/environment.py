import platform
import shutil
import subprocess
import sys

import torch

from src.common import METRICS, ROOT, write_json


def command(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def main():
    report = {
        "platform": platform.platform(),
        "cpu": platform.processor(),
        "ram_bytes": command("powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"),
        "disk_free_bytes": shutil.disk_usage(ROOT).free,
        "python": sys.version.split()[0],
        "torch": str(torch.__version__),
        "cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "nvidia": command("nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"),
    }
    if report["cuda_available"]:
        values = torch.arange(4, dtype=torch.float32, device="cuda").reshape(2, 2)
        result = (values @ values).tolist()
        assert result == [[2., 3.], [6., 11.]]
        report["cuda_matrix_product"] = result
    write_json(METRICS / "environment.json", report)
    print(report)


if __name__ == "__main__":
    main()
