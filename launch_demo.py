"""Set up dependencies, prepare a missing checkpoint, and open the local demo."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.error import URLError
from urllib.request import urlopen
import webbrowser

ROOT = Path(__file__).resolve().parent
LOG = ROOT/'run-demo.log'
SOURCES = {
    'masoud': 'https://www.kaggle.com/api/v1/datasets/download/masoudnickparvar/brain-tumor-mri-dataset',
    'sartaj': 'https://www.kaggle.com/api/v1/datasets/download/sartajbhuvaji/brain-tumor-classification-mri',
}


def run(*args):
    command = [str(arg) for arg in args]
    print('Running:', ' '.join(command), flush=True)
    with LOG.open('a', encoding='utf8') as log:
        process = subprocess.Popen(command, cwd=ROOT, stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, encoding='utf8', errors='replace')
        try:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
            code = process.wait()
        except KeyboardInterrupt:
            process.terminate()
            process.wait()
            raise
        if code:
            raise RuntimeError(f'Command failed with exit code {code}. See {LOG}')


def checksum(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def install_dependencies():
    requirements = ROOT/'requirements.txt'
    signature = hashlib.sha256(requirements.read_bytes()+sys.version.encode()+b'torch==2.15.0-cpu').hexdigest()
    marker = Path(sys.prefix)/'mri-demo-ready.txt'
    if marker.exists() and marker.read_text() == signature:
        print('Environment already prepared.', flush=True)
        return
    run(sys.executable, '-m', 'pip', 'install', '-r', requirements)
    run(sys.executable, '-m', 'pip', 'install', 'torch==2.15.0', '--index-url', 'https://download.pytorch.org/whl/cpu')
    run(sys.executable, '-m', 'pip', 'check')
    marker.write_text(signature)


def download(source, expected):
    archive = ROOT/f'kaggle-{source}.zip'
    if archive.exists() and checksum(archive) == expected:
        print(f'{source}: archive checksum verified.', flush=True)
        return
    partial = archive.with_suffix('.zip.part')
    for attempt in range(1, 4):
        print(f'Downloading {source}, attempt {attempt}/3...', flush=True)
        try:
            with urlopen(SOURCES[source], timeout=60) as response, partial.open('wb') as output:
                while chunk := response.read(1024*1024):
                    output.write(chunk)
            if checksum(partial) != expected:
                raise ValueError('Archive checksum differs from the recorded version. Check Kaggle version.')
            partial.replace(archive)
            return
        except (OSError, ValueError) as error:
            if attempt == 3:
                raise RuntimeError(f'{source}: download failed: {error}') from error
            print(str(error), flush=True)


def prepare_model():
    model = ROOT/'artifacts/demo.joblib'
    if model.exists():
        print('Using existing local checkpoint:', model, flush=True)
        return
    print('Checkpoint missing. Downloading and preparing data, then fitting fold 0.', flush=True)
    expected = json.loads((ROOT/'results/data-audit.json').read_text())['archives']
    for source, digest in expected.items():
        download(source, digest)
    data = ROOT/'kaggle-clean'
    marker = data/'.prepared-by-launcher'
    if not marker.exists():
        if data.exists():
            backup = ROOT/f'kaggle-clean-backup-{time.time_ns()}'
            data.rename(backup)
            print('Preserved previous data directory at', backup, flush=True)
        run(sys.executable, ROOT/'prepare_data.py')
        marker.write_text('Complete import with verified source archives.\n')
    run(sys.executable, ROOT/'demo_model.py', data/'manifest.csv')


def serve():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    process = subprocess.Popen([sys.executable, str(ROOT/'app.py'), '--port', str(port)], cwd=ROOT)
    url = f'http://127.0.0.1:{port}'
    try:
        for _ in range(120):
            if process.poll() is not None:
                raise RuntimeError('Demo backend stopped during startup.')
            try:
                with urlopen(url+'/api/status', timeout=1) as response:
                    if response.status == 200:
                        break
            except (URLError, TimeoutError):
                time.sleep(.5)
        else:
            raise RuntimeError('Demo backend did not become ready within 60 seconds.')
        print('Opening demo:', url, flush=True)
        webbrowser.open(url)
        print('Keep this window open. Press Ctrl+C to stop.', flush=True)
        process.wait()
        if process.returncode:
            raise RuntimeError(f'Demo backend exited with code {process.returncode}')
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=10)


if __name__ == '__main__':
    try:
        if sys.version_info[:2] != (3, 12):
            raise RuntimeError('Use Python 3.12 x64.')
        if sys.prefix == sys.base_prefix:
            raise RuntimeError('Run run_demo.bat to create the isolated virtual environment.')
        os.chdir(ROOT)
        install_dependencies()
        prepare_model()
        serve()
    except KeyboardInterrupt:
        print('\nDemo stopped.')
    except Exception as error:
        print(f'ERROR: {error}', file=sys.stderr)
        sys.exit(1)
