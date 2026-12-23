"""Đóng gói demo nghiên cứu cục bộ với checksum và không kèm dữ liệu ảnh."""

import hashlib
from zipfile import ZIP_DEFLATED, ZipFile

from src.common import METRICS, ROOT, read_json, sha256
from src.fusion_inference import LOCK, locked_selection


GUIDE = """# Demo MRI trên máy cục bộ

Giải nén gói vào một thư mục mới. Thực hiện các lệnh bên dưới trong thư mục vừa giải nén trên Windows. Cần Python 3.13 và `uv`. Gói dùng CPU.

```powershell
uv venv --python 3.13 .venv
uv pip install --python .venv/Scripts/python.exe torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv/Scripts/python.exe -r requirements.txt
.venv/Scripts/python.exe -m streamlit run app/fusion.py
```

Mở `http://127.0.0.1:8501`. Có thể tải một ảnh MRI JPEG hoặc PNG do người dùng cung cấp. Gói chứa checkpoint, cấu hình và báo cáo tổng hợp. Ảnh Validation và manifest ảnh thuộc dữ liệu cục bộ riêng. Demo xử lý ảnh tải lên trong bộ nhớ.

So sánh ResNet18 và Fusion dùng cùng một ảnh đầu vào. Các bảng theo bệnh nhân đọc kết quả đã khóa. Phạm vi sử dụng là học tập và nghiên cứu.

`SHA256SUMS.txt` ghi mã băm từng tệp. So sánh SHA-256 bằng `Get-FileHash` tại PowerShell. Demo xác minh mã băm checkpoint khi nạp.
"""


def package():
    selection = locked_selection()
    patient = ROOT / "experiments/PATIENT-BENCHMARK-V1"
    study_lock = patient / "lock.json"
    study = read_json(study_lock)
    keys = [study["selected"][name]["model"] for name in ("EXP-02", "FF-RESNET", "FF-COMPACT")]
    patient_artifacts = {patient / path: study["sha256"][path] for path in (*keys, "validation/compact_encoder.pt")}
    legacy = {selection.encoder_path: selection.encoder_sha256, selection.svm_path: selection.svm_sha256,
              **{branch.path: branch.sha256 for branch in selection.comparisons}}
    for path, expected in (patient_artifacts | legacy).items():
        if sha256(path) != expected:
            raise ValueError(f"Checkpoint khác khóa: {path.name}")
    paths = [*ROOT.glob("app/*.py"), *ROOT.glob("src/*.py"), LOCK, study_lock, *patient_artifacts, *legacy,
             ROOT / "requirements.txt", ROOT / ".streamlit/config.toml", ROOT / read_json(LOCK)["validation_report"],
             patient / "test/summary.json", ROOT / "experiments/FEATURE-FUSION-72-TEST/test_metrics.json"]
    for name in ("EXTERNAL-MRI-V1", "EXTERNAL-MRI-V2"):
        directory = ROOT / "experiments" / name
        paths.extend((directory / "input_lock.json", directory / "test/summary.json"))
    fusion_matrix = ROOT / "experiments/FEATURE-FUSION-72-TEST/confusion_matrix.png"
    if fusion_matrix.is_file():
        paths.append(fusion_matrix)
    pilot = ROOT / "experiments/RESEARCH-GENERALIZATION-V1/external-v3"
    if (pilot / "evaluation/results.json").exists():
        paths.extend((pilot / "lock.json", pilot / "evaluation/results.json"))
    destination = METRICS / "research_demo" / "BrainTumor-demo.zip"
    destination.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(destination.with_suffix(".tmp"), "w", compression=ZIP_DEFLATED, compresslevel=4) as archive:
        hashes = []
        for path in sorted(set(paths)):
            name = path.relative_to(ROOT).as_posix()
            archive.write(path, name)
            hashes.append(f"{sha256(path)}  {name}")
        payload = GUIDE.encode("utf-8")
        archive.writestr("HUONG_DAN.md", payload)
        hashes.append(f"{hashlib.sha256(payload).hexdigest()}  HUONG_DAN.md")
        archive.writestr("SHA256SUMS.txt", "\n".join(hashes) + "\n")
    destination.with_suffix(".tmp").replace(destination)
    print(f"{destination} | {destination.stat().st_size} byte | SHA-256 {sha256(destination)}")


if __name__ == "__main__":
    package()
