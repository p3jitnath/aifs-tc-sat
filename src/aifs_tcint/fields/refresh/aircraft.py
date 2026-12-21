"""Read transmitted operational aircraft fixes from NHC vortex data messages."""

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from ...paths import confine
from .bulletins import _read
from .cases import update_cases
from .reference import OUT

ROOT = OUT / "vortex"
ARCHIVE = "https://www.nhc.noaa.gov/archive/recon/"
DELIVERY = timedelta(minutes=5)


def _download(job):
    """Retain the WMO header and the report with its archive timestamp."""
    released, url = job
    text = _read(url).decode("latin-1").upper().strip()
    time.sleep(0.35)
    return dict(source=url, stamp=released.isoformat(), text=text)


def prepare(workers=4):
    """Collect storm reports for the years and hours covered by the fixed runs.

    Parameters
    ----------
    workers : int, optional
        Concurrent readers for the NHC archive.
    """
    confine(ROOT).mkdir(parents=True, exist_ok=True)
    frames = [update_cases(period) for period in ("development", "test")]
    start = pd.concat(frames).initial.unique()
    hours = {t + timedelta(hours=k) for t in start for k in range(19)}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for year in sorted({t.year for t in hours}):
            for basin in ("NT", "PN"):
                path = confine(ROOT / f"{basin}-{year}.json")
                if path.exists():
                    continue
                root = f"{ARCHIVE}{year}/REP{basin}2/"
                index = _read(root).decode("latin-1")
                links = re.findall(r'href="(REP[A-Z]{2}2-[A-Z]{4}\.(\d{12})\.txt)"', index)
                jobs = []
                for key, iso in links:
                    stamp = datetime.strptime(iso, "%Y%m%d%H%M").replace(tzinfo=UTC)
                    if stamp.replace(minute=0) in hours:
                        jobs.append((stamp, root + key))
                rows = list(pool.map(_download, jobs))
                temp = path.with_suffix(".pending")
                temp.write_text(json.dumps(rows, indent=1) + "\n")
                temp.replace(path)


def parse(message):
    """Check bulletin identity and decode pre-2018 and modern centre positions.

    Parameters
    ----------
    message : dict
        WMO text and UTC stamp from an archived NHC filename.

    Returns
    -------
    dict or None
        Verified report time, fix time, storm, location and pressure if
        present. Reject conflicting dates and corrections of uncertain age.
    """
    text = message["text"]
    released = datetime.fromisoformat(message["stamp"])
    header = re.search(r"UR(?:NT|PN)12 [A-Z]{4} (\d{6})", text)
    sid = re.search(r"VORTEX DATA MESSAGE\s+((?:AL|EP|CP)\d{6})", text)
    fix = re.search(r"\bA\.\s*(\d\d)/(\d\d):(\d\d):(\d\d)Z", text)
    old = re.search(r"\bB\.\s*(\d+) DEG (\d+) MIN N\s+(\d+) DEG (\d+) MIN W", text)
    new = re.search(r"\bB\.\s*(\d+\.\d+) DEG N\s+(\d+\.\d+) DEG W", text)
    if not (sid and fix and (old or new) and header):
        return None
    if header.group(1) != released.strftime("%d%H%M") or re.search(
        r"\b(?:CC[A-Z]|CORRECTED|CORRECTION|RETRANSMIT)\b", text
    ):
        return None
    day, hour, minute, second = map(int, fix.groups())
    obs = released - timedelta(days=day != released.day)
    if obs.day != day or hour >= 24 or minute >= 60 or second >= 60:
        return None
    obs = obs.replace(hour=hour, minute=minute, second=second)
    if not 0 <= (released - obs).total_seconds() <= 7200:
        return None
    if old:
        y, dy, x, dx = map(int, old.groups())
        lat, lon = y + dy / 60, -x - dx / 60
    else:
        y, x = map(float, new.groups())
        lat, lon = y, -x
    if not (0 < lat < 70 and -180 < lon < 0):
        return None
    reading = re.search(r"\b[DH]\.\s*(?:EXTRAP\s+)?(\d{3,4}) MB", text)
    pressure = float(reading.group(1)) if reading else np.nan
    if not 800 <= pressure <= 1050:
        pressure = np.nan
    return dict(
        storm_id=sid.group(1), measured=obs, ready=released, lon=lon, lat=lat, mslp=pressure
    )


def incorporate(frame, current, hours, delay=DELIVERY):
    """Use a newer transmitted fix while retaining the last advisory wind.

    Parameters
    ----------
    frame : pandas.DataFrame
        One issue per forecast, with the original storm identity.
    current : numpy.ndarray
        Latest eligible operational vector per forecast before aircraft data.
    hours : numpy.ndarray
        Nominal observation times in hours after the AIFS initialization.
    delay : datetime.timedelta, optional
        Additional dissemination margin beyond the WMO transmission stamp.

    Returns
    -------
    tuple
        Updated fix vectors, their measurement times, and a Boolean indicator
        for the use of a fresh aircraft centre.
    """
    if delay < timedelta(0):
        raise ValueError("Negative transmission lag")
    files = sorted(confine(ROOT, must_exist=True).glob("*.json"))
    entries = (parse(m) for path in files for m in json.loads(confine(path).read_text()))
    reports = pd.DataFrame([item for item in entries if item is not None])
    updated = current.copy()
    times = hours.copy()
    use = np.zeros(len(frame), bool)
    if reports.empty:
        return updated, times, use
    reports = reports.sort_values(["measured", "ready"])
    for storm, indices in frame.groupby("storm_id").indices.items():
        start = frame.initial.iloc[indices]
        cutoff = frame.issued.iloc[indices]
        for r in reports[reports.storm_id == storm].itertuples():
            elapsed = (r.measured - start).dt.total_seconds().to_numpy() / 3600
            valid = (elapsed > times[indices]) & (r.ready + delay <= cutoff).to_numpy()
            selected = indices[valid]
            updated[selected, :2] = r.lon, r.lat
            if np.isfinite(r.mslp):
                updated[selected, 3] = r.mslp
            times[selected] = elapsed[valid]
            use[selected] = True
    return updated, times, use


if __name__ == "__main__":
    prepare()
