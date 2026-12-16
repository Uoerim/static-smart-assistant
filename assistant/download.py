from __future__ import annotations

import sys
import time
import urllib.error
import urllib.request
from pathlib import Path


def fetch_resumable(url: str, target: Path, retries: int = 20, timeout: float = 60.0) -> None:
    """Downloads to target.part, resuming with an HTTP Range request whenever the connection drops."""
    partial = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, retries + 1):
        done = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(url, headers={"Range": f"bytes={done}-"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response, partial.open("ab") as out:
                if response.status != 206:
                    out.truncate(0)
                    done = 0
                total = done + int(response.headers.get("Content-Length", 0))
                last_print = 0.0
                while chunk := response.read(1 << 20):
                    out.write(chunk)
                    done += len(chunk)
                    if time.monotonic() - last_print > 2:
                        last_print = time.monotonic()
                        print(f"\r  downloaded {done / 1e6:6.0f} / {total / 1e6:.0f} MB ({100 * done / total:4.1f}%)",
                              end="", flush=True, file=sys.stderr)
            if done >= total:
                print(file=sys.stderr)
                partial.rename(target)
                return
        except urllib.error.HTTPError as error:
            if error.code == 416 and done > 0:
                partial.rename(target)
                return
            print(f"\n  server error {error.code}, retrying (attempt {attempt}/{retries})...", file=sys.stderr)
            time.sleep(min(30, 2 * attempt))
        except OSError as error:
            print(f"\n  connection problem ({error}), resuming (attempt {attempt}/{retries})...", file=sys.stderr)
            time.sleep(min(30, 2 * attempt))
    raise RuntimeError(f"Download failed after {retries} attempts; run again to resume from {partial}")
