"""Current NHC fixes from marine advisories available between AIFS cycles."""

import argparse
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from urllib.error import HTTPError
from urllib.request import urlopen

import numpy as np
import pandas as pd

from ...paths import confine
from ..field_archive import ROOT
from .reference import OUT

BASE = "https://www.nhc.noaa.gov/archive/"
DELAY = timedelta(minutes=30)
HEADER = re.compile(r"(\d{4}) UTC [A-Z]{3} ([A-Z]{3})\s+(\d{1,2})\s+(\d{4})")
CENTER = re.compile(
    r"CENTER LOCATED NEAR\s+([\d.]+)([NS])\s+([\d.]+)([EW]) AT (\d\d)/(\d{4})Z"
)


def _clock(section):
    """Read the UTC issue time from the advisory, independently of the web index."""
    match = HEADER.search(section)
    if not match:
        return None
    stamp = datetime.strptime(" ".join(match.groups()), "%H%M %b %d %Y")
    return stamp.replace(tzinfo=UTC)


def _read(url):
    """Fetch a single NHC document with bounded retries."""
    for attempt in range(3):
        try:
            with urlopen(url, timeout=25) as response:
                return response.read()
        except OSError as exc:
            if attempt == 2 or isinstance(exc, HTTPError) and exc.code == 404:
                raise
            time.sleep(1 + attempt)


def _links(storm):
    """Handle both the historical index and the 2025 directory listing."""
    path = f"{storm[-4:]}/{storm[:4].lower()}/"
    try:
        index = _read(BASE + path).decode("latin-1")
    except HTTPError as exc:
        if exc.code == 404:
            return []
        raise
    links = re.findall(
        r'<!--\s*(\d{8} \d{4})\s*-->\s*<a href="/archive/([^"?]*\.fstadv\.\d+\.shtml)',
        index,
        re.I,
    )
    if links:
        return [
            (datetime.strptime(stamp, "%Y%m%d %H%M").replace(tzinfo=UTC), BASE + url)
            for stamp, url in links
            if url.lower().startswith(path + storm.lower() + ".")
        ]
    names = re.findall(r'<a href="([a-z]{2}\d{6}\.fstadv\.\d+\.shtml)"', index, re.I)
    return [
        (None, BASE + path + s) for s in names if s.lower().startswith(storm.lower() + ".")
    ]


def _collect(job):
    """Store only the current-condition section, source link and document hash."""
    storm, starts = job
    path = confine(OUT / "nhc" / f"{storm}.json")
    if path.exists():
        return

    def required(stamp):
        """Select advisories in the eighteen hours following any archived cycle."""
        return any(0 < (stamp - initial).total_seconds() <= 64800 for initial in starts)

    rows = []
    for stamp, url in _links(storm):
        if stamp and not required(stamp):
            continue
        document = _read(url)
        time.sleep(0.45)
        match = re.search(r"<pre>(.*?)</pre>", document.decode("latin-1"), re.S | re.I)
        if not match:
            raise ValueError(f"Missing advisory text in {url}")
        section = re.split(
            r"\b(?:REPEAT|FORECAST VALID|OUTLOOK VALID)\b", match.group(1).upper()
        )[0].strip()
        stamp = stamp or _clock(section)
        if stamp and required(stamp):
            rows.append(
                dict(
                    storm_id=storm,
                    stamp=stamp.strftime("%Y%m%d %H%M"),
                    source=url,
                    sha256=hashlib.sha256(document).hexdigest(),
                    current=section,
                )
            )
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(rows, indent=2) + "\n")
    tmp.replace(path)


def prepare(workers=3):
    """Cache operational bulletin text for the archived storm schedules.

    Parameters
    ----------
    workers : int, optional
        Maximum concurrent requests. Each worker pauses between bulletins.
    """
    confine(OUT / "nhc").mkdir(parents=True, exist_ok=True)
    columns = [
        "task_id",
        "as_of_time",
        "storm_id",
        "anchor_lead_hours",
        "lead_from_as_of_hours",
    ]
    frame = pd.concat(
        [
            pd.read_csv(confine(ROOT / p / "queries.csv"), usecols=columns)
            for p in ("development", "test")
        ]
    )
    base = frame[frame.anchor_lead_hours == frame.lead_from_as_of_hours].drop_duplicates(
        "task_id"
    )
    jobs = [
        (storm, [datetime.fromisoformat(h) for h in rows.as_of_time])
        for storm, rows in base.groupby("storm_id")
    ]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(_collect, jobs))


def parse(item, storm):
    """Check the fix time, location and storm against the nominal bulletin.

    Parameters
    ----------
    item : dict
        Archived current conditions and index metadata for one marine advisory.
    storm : str
        ATCF identifier, including basin and year.

    Returns
    -------
    tuple or None
        Nominal UTC release and an array of signed longitude, latitude, wind
        in knots, pressure in hPa, east and north motion in knots, and wind
        radii in nautical miles for 34, 50 and 64 kt in NE, SE, SW, NW order.
        Reject ambiguous times and corrections with unknown release times.
    """
    section = item["current"]
    stamp = _clock(section)
    if (
        not stamp
        or stamp.strftime("%Y%m%d %H%M") != item["stamp"]
        or storm != item["storm_id"]
        or storm not in section
        or re.search(r"\b(?:CC[A-Z]|CORRECTED|CORRECTION)\b", section)
    ):
        return None
    position = CENTER.search(section)
    pressure = re.search(r"MINIMUM CENTRAL PRESSURE\s+(\d+) MB", section)
    speed = re.search(r"MAX SUSTAINED WINDS\s+(\d+) KT", section)
    if not (position and speed and pressure):
        return None
    lat, ns, lon, ew, day, clock = position.groups()
    if day + clock != stamp.strftime("%d%H%M"):
        return None
    lon = float(lon) * (-1 if ew == "W" else 1)
    lat = float(lat) * (-1 if ns == "S" else 1)
    movement = re.search(r"(\d+) DEGREES AT\s+(\d+) KT", section)
    if movement:
        angle = np.deg2rad(float(movement.group(1)))
        motion = float(movement.group(2)) * np.array([np.sin(angle), np.cos(angle)])
    else:
        motion = np.zeros(2)
    radii = []
    for strength in (34, 50, 64):
        match = re.search(
            rf"\b{strength} KT\.+\s*(\d+)NE\s+(\d+)SE\s+(\d+)SW\s+(\d+)NW", section
        )
        radii.extend(map(float, match.groups()) if match else [0] * 4)
    values = [lon, lat, float(speed.group(1)), float(pressure.group(1)), *motion, *radii]
    return stamp, np.array(values)


def updates(frame, delay=DELAY):
    """Find the last new operational advisory available at each reissue.

    Parameters
    ----------
    frame : pandas.DataFrame
        Forecast schedules with storm, initial and issued times in UTC.
    delay : datetime.timedelta, optional
        Assumed dissemination delay after the nominal stamp. The historical
        archive does not establish when users first received these products.

    Returns
    -------
    numpy.ndarray
        Fix vectors. Rows with no eligible advisory contain zeros.
    numpy.ndarray
        Hours since the original run for each observation, zero if absent.
    """
    if delay < timedelta(0):
        raise ValueError("Negative publication lag")
    vectors = np.zeros((len(frame), 18))
    hours = np.zeros(len(frame))
    for storm, rows in frame.groupby("storm_id").indices.items():
        path = confine(OUT / "nhc" / f"{storm}.json", must_exist=True)
        records = [parse(item, storm) for item in json.loads(path.read_text())]
        initial = frame.initial.iloc[rows]
        issued = frame.issued.iloc[rows]
        for stamp, vector in sorted(filter(None, records), key=lambda x: x[0]):
            valid = (stamp > initial) & (stamp + delay <= issued)
            selected = rows[valid.to_numpy()]
            vectors[selected] = vector
            hours[selected] = (stamp - initial[valid]).dt.total_seconds() / 3600
    return vectors, hours


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    prepare(parser.parse_args().workers)
