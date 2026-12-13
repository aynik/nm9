"""Interrupt the CLI and its FFmpeg child as a terminal would on Ctrl+C."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

exe, checkpoint = sys.argv[1:]
with tempfile.TemporaryDirectory() as folder:
    work = Path(folder)
    source, dest = work / "input.wav", work / "out.mka"
    subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
                    "sine=duration=45", str(source)], check=True)
    dest.write_bytes(b"keep me")
    with subprocess.Popen(
        [exe, "--model", checkpoint, "--cpu", "-e", "-f", str(source), str(dest)],
        start_new_session=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE
    ) as process:
        assert b" NM9 " in process.stdout.readline()
        time.sleep(0.2)
        os.killpg(process.pid, signal.SIGINT)
        _, errors = process.communicate(timeout=30)
        assert process.returncode == 130, (process.returncode, errors)
        assert not errors, errors
    assert dest.read_bytes() == b"keep me"
    assert not list(work.glob(".nm9-*"))
