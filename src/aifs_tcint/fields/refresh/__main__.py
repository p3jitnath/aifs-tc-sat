"""Refine the original AIFS run with time-matched observations after the spatial replay."""

import argparse

from . import experiment, reference, replay


def prepare():
    """Collect public observations and align them on both forecast schedules.

    Notes
    -----
    This stage requires the optional NOAA readers h5py and urllib3. It reads
    archived schedules for both periods. Only development references are
    prepared here. Test targets enter verification after the model freeze.
    """
    from . import aircraft, bulletins, clouds, noaa, winds

    bulletins.prepare()
    aircraft.prepare()
    for sensor in ("winds", "infrared"):
        noaa.prepare(sensor)
    for period in ("development", "test"):
        for scheduled in (False, True):
            winds.prepare(period, scheduled)
            clouds.prepare(period, scheduled)
    reference.reference("development")


def main():
    """Run one stage of the observed versus held field comparison."""
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="task", required=True)
    tasks.add_parser("prepare", help="download and align public observations")
    tasks.add_parser("fit", help="train on 2016–22 cyclones")
    tasks.add_parser("freeze", help="fix weights and adjust response on 2023")
    apply = tasks.add_parser("replay", help="verify fixed forecasts on all issue clocks")
    apply.add_argument("period", choices=("development", "test"))
    apply.add_argument(
        "--export", action="store_true", help="also save and read back all 28 fields as NetCDF"
    )
    tasks.add_parser("losses", help="compare losses across three seeds on 2023 only")
    args = parser.parse_args()
    if args.task == "prepare":
        prepare()
    elif args.task == "fit":
        experiment.fit()
    elif args.task == "freeze":
        experiment.freeze()
    elif args.task == "losses":
        from .loss_study import study

        experiment.write_record(reference.OUT / "losses.json", study())
    else:
        if args.period == "test":
            experiment.frozen("test")
            reference.reference("test")
        replay.replay(args.period, args.export)


if __name__ == "__main__":
    main()
