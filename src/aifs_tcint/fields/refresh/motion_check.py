"""Verify fixed six-hour forecast winds against later GOES motion estimates.

This supplemental diagnostic uses only archived NOAA GOES-R ABI-L2-DMWF
products for verification. It does not change reissues or model selection.
See https://goes-r.noaa.gov/products/baseline-derived-motion-winds.html.
"""

import json
from datetime import UTC, datetime, timedelta

import netCDF4 as nc
import numpy as np
import pandas as pd

from ...paths import confine
from ..field_archive import digest
from ..field_data import OUTPUTS
from .experiment import write_record
from .reference import OUT
from .scenes import platform
from .scores import ARMS, paired
from .winds import _profile


def _observations(lon, lat, valid, issued):
    """Read only a complete forecast crop from products acquired after issue."""
    satellite = platform(valid, lon)
    path = confine(OUT / "winds" / f"g{satellite}-{valid:%Y%m%d%H}.npz")
    if not path.is_file():
        return None
    with np.load(path) as archive:
        # Each cached region spans eight degrees either side of its centre.
        offset = archive["loc"].astype(float) - [lon, lat]
        offset[:, 0] = (offset[:, 0] + 180) % 360 - 180
        if not (abs(offset) <= 4).all(1).any():
            return None
        if not len(archive["source"]):
            return None
        if len(archive["source"]) != len(archive["endpoints"]) or (
            archive["endpoints"][-1] != len(archive["vectors"])
        ):
            raise ValueError("Incomplete motion-wind archive")
        times = zip(archive["source"], archive["acquired"], archive["created"], strict=True)
        for source, acquired, created in times:
            stamp = source.split("_")[-3][1:]
            start = datetime.strptime(stamp, "%Y%j%H%M%S%f").replace(tzinfo=UTC)
            stop = datetime.fromisoformat(acquired)
            ready = datetime.fromisoformat(created)
            if not (issued < valid - timedelta(hours=1) <= start <= stop <= ready <= valid):
                raise ValueError("Motion winds outside the verification window")
        return archive["vectors"].astype(float)


def wind_errors(maps, observations, lon, lat):
    """Compare gridded forecasts with upper-air motion winds at their own locations.

    Parameters
    ----------
    maps : sequence of numpy.ndarray
        Three forecast patches in AIFS channel order on a 0.25 degree grid.
    observations : numpy.ndarray
        Longitude, latitude, retrieval pressure in hPa, two wind components
        in m/s and band number for each quality-controlled motion vector.
    lon, lat : float
        Centre of the original forecast grid in degrees east and north.

    Returns
    -------
    tuple
        Number of matched retrievals and mean squared vector errors by arm.
        Bilinear interpolation in space and linear interpolation in log
        pressure use the 200, 500, 700 and 850 hPa forecast levels only.
        No extrapolation or displacement to the scan time is applied.
    """
    x = ((observations[:, 0] - lon + 180) % 360 - 180) * 4 + 15.5
    y = (observations[:, 1] - lat) * 4 + 15.5
    p = observations[:, 2]
    ok = (x >= 0) & (x < 31) & (y >= 0) & (y < 31) & (p >= 200) & (p <= 850)
    if not ok.any():
        return 0, np.full(len(maps), np.nan)
    actual = observations[ok, 3:5].T
    values = []
    for grid in maps:
        estimate = _profile(x[ok], y[ok], p[ok], grid)
        values.append(np.square(estimate - actual).sum(0).mean())
    return int(ok.sum()), np.array(values)


def _forecasts(root, manifest, arm, ids):
    """Read upper-level wind components from a verified physical forecast file."""
    name = "raw.nc" if arm == "raw" else f"scheduled/{arm}.nc"
    path = confine(root / name, must_exist=True)
    if digest(path) != manifest["exports"][name]:
        raise ValueError("Changed forecast export")
    with nc.Dataset(path) as file:
        file.set_auto_mask(False)
        np.testing.assert_array_equal(file["sample_id"][:], ids)
        if file.freeze_sha256 != manifest["freeze_sha256"] or file.forecast_arm != arm:
            raise ValueError("Wrong reissue archive")
        grids = np.zeros((len(ids), 22, 32, 32), np.float32)
        for level in (0, 5, 10, 15):
            for channel in (level, level + 1):
                grids[:, channel] = file[OUTPUTS[channel]][:]
        return grids


def verify():
    """Score future motion winds on the original and expanded forecast populations.

    Returns
    -------
    dict
        Paired vector RMSE, coverage and cyclone bootstrap intervals. A
        retrieval may verify multiple runs. Each forecast has equal weight
        within a cyclone, regardless of how many vectors it contains.
    """
    root = confine(OUT / "replay/test", must_exist=True)
    record = json.loads((root / "scores.json").read_text())
    path = root / "scheduled/errors.npz"
    if digest(path) != record["clocks"]["scheduled"]["audit_sha256"]:
        raise ValueError("Inconsistent reissue identifiers")
    with np.load(path) as audit:
        ids = audit["sample_id"]
        matched = np.isfinite(audit["raw"][:, 0])
        ri = audit["ri"] == 1
        issued = pd.to_datetime(audit["issued"], format="mixed", utc=True)
        frame = pd.DataFrame(dict(storm_id=audit["storm_id"]))
    maps = [_forecasts(root, record, key, ids) for key in ARMS]
    with nc.Dataset(root / "scheduled/fresh.nc") as file:
        np.testing.assert_array_equal(file["storm_id"][:], frame.storm_id)
        np.testing.assert_array_equal(pd.to_datetime(file["as_of_time"][:], utc=True), issued)
        lon = file["longitude"][:, 15].astype(float) + 0.125
        lat = file["latitude"][:, 15].astype(float) + 0.125
        validity = pd.to_datetime(file["valid_time"][:], utc=True)
    np.testing.assert_array_equal((validity - issued).total_seconds(), 21600)
    errors = np.full((len(frame), len(ARMS)), np.nan)
    counts = np.zeros(len(frame), int)
    for i, valid in enumerate(validity):
        vectors = _observations(lon[i], lat[i], valid, issued[i])
        if vectors is not None:
            counts[i], errors[i] = wind_errors([x[i] for x in maps], vectors, lon[i], lat[i])
    if not np.any(counts):
        raise ValueError("No eligible motion winds")
    values = pd.DataFrame(errors, columns=ARMS)
    times = (
        values.groupby([frame.storm_id, validity.rename("valid_time")])
        .mean()
        .dropna()
        .reset_index()
    )
    unique = paired(times, times[list(ARMS)].to_numpy(), root=True)
    unique["valid_times"] = unique.pop("forecasts")
    return dict(
        freeze_sha256=record["freeze_sha256"],
        protocol="Post hoc verification of 200–850 hPa winds against GOES motion "
        "estimates from the final hour before validity. Observations may be shared "
        "across forecasts. Vector RMSE in m/s with equal cyclone weights.",
        candidates=len(frame),
        median_vectors_per_forecast=float(np.median(counts[counts > 0])),
        all_with_winds=paired(frame, errors, root=True),
        equal_valid_times=unique,
        matched_analysis_and_winds=paired(frame, errors, matched, root=True),
        ri_with_winds=paired(frame, errors, ri, root=True),
    )


if __name__ == "__main__":
    summary = verify()
    write_record(OUT / "replay/test/motion-winds.json", summary)
    print(summary)
