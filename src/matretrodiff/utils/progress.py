from __future__ import annotations

try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional.
    tqdm = None


def progress_iter(iterable, enabled: bool, desc: str):
    if not enabled or tqdm is None:
        return iterable
    return tqdm(iterable, desc=desc, leave=False)
