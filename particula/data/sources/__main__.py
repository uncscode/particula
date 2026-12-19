"""Manage archive credentials and download science files."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from particula.data import sources
from particula.data.sources.auth import PROVIDERS


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="particula-data", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    login = commands.add_parser(
        "login",
        help="save or replace a provider token in the system credential store",
    )
    login.add_argument("provider", choices=PROVIDERS)
    login.add_argument(
        "--offline",
        action="store_true",
        help="save a 90-day ESA MAAP offline token for EarthCARE",
    )
    for name, help_text in (
        ("status", "show where credentials will be read"),
        ("logout", "remove a token from the system credential store"),
    ):
        commands.add_parser(name, help=help_text).add_argument(
            "provider", choices=PROVIDERS
        )
    arm = commands.add_parser(
        "arm-list", help="list ARM files for a datastream and UTC interval"
    )
    for field in ("datastream", "start", "end"):
        arm.add_argument(field)
    for name, source in (
        ("arm-download", "filename"),
        ("earthdata-download", "url_or_granule_id"),
        ("copernicus-download", "job_id"),
    ):
        cmd = commands.add_parser(
            name, help=f"download to a local path by {source}"
        )
        cmd.add_argument(source)
        cmd.add_argument("target", type=Path)
    for action in ("preview", "download"):
        cmd = commands.add_parser(
            f"aeronet-{action}", help=f"{action} an AERONET V3 query"
        )
        location = cmd.add_mutually_exclusive_group(required=True)
        location.add_argument("--site")
        location.add_argument(
            "--bbox",
            nargs=4,
            type=float,
            metavar=("WEST", "SOUTH", "EAST", "NORTH"),
        )
        cmd.add_argument("--start", required=True)
        cmd.add_argument("--end", required=True)
        cmd.add_argument("--product", choices=("AOD", "SDA"), default="AOD")
        cmd.add_argument("--level", choices=("1.5", "2.0"), default="2.0")
        cmd.add_argument("--averaging", choices=("all", "daily"), default="all")
        cmd.add_argument(
            "--illumination", choices=("solar", "lunar"), default="solar"
        )
        if action == "download":
            cmd.add_argument("target", type=Path)
            cmd.add_argument("--sha256")
        cmd.set_defaults(handler=_aeronet)
    for action in ("preview", "download"):
        cmd = commands.add_parser(
            f"pangaea-{action}", help=f"{action} an explicit PANGAEA DOI"
        )
        cmd.add_argument("doi")
        cmd.add_argument("--filename", help="exact archive filename")
        if action == "download":
            cmd.add_argument("directory", type=Path)
            cmd.add_argument("--sha256")
        cmd.set_defaults(handler=_pangaea)
    for action in ("list", "download", "verify"):
        cmd = commands.add_parser(
            f"e3sm-{action}",
            help=f"{action} the pinned E3SM CASS and SPA inputs",
        )
        if action != "list":
            cmd.add_argument("directory", type=Path, help="E3SM inputdata root")
        cmd.set_defaults(handler=_e3sm)
    preview = commands.add_parser(
        "zenodo-preview", help="list a record's files"
    )
    preview.add_argument("identifier", help="Zenodo record ID or DOI")
    preview.set_defaults(handler=_zenodo)
    zenodo = commands.add_parser("zenodo-download", help="retrieve named files")
    zenodo.add_argument("identifier", help="pinned version DOI or record ID")
    zenodo.add_argument("directory", type=Path)
    zenodo.add_argument("filenames", nargs="+")
    zenodo.set_defaults(handler=_zenodo)
    profiles = commands.add_parser(
        "earthcare-search", help="list paired ESA ATLID frames"
    )
    profiles.add_argument("start")
    profiles.add_argument("end")
    profiles.add_argument(
        "--bbox",
        type=float,
        nargs=4,
        required=True,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
    )
    profiles.set_defaults(handler=_earthcare)
    download = commands.add_parser(
        "earthcare-download", help="retrieve one saved ATLID pair"
    )
    download.add_argument("selection", type=Path, help="earthcare-search JSON")
    download.add_argument("extinction_id", help="full A-EBD product ID")
    download.add_argument("directory", type=Path)
    download.set_defaults(handler=_earthcare)
    sizes = commands.add_parser(
        "ebas-search", help="list archived mobility spectra"
    )
    sizes.add_argument("start")
    sizes.add_argument("end")
    sizes.add_argument("--facility", default="9cxe")
    sizes.add_argument("--instrument", default="NILU_DMPSmodel2_BIR")
    sizes.set_defaults(handler=_ebas)
    fetch_sizes = commands.add_parser(
        "ebas-download", help="retrieve one selected EBAS DOI"
    )
    fetch_sizes.add_argument(
        "selection", type=Path, help="saved ebas-search JSON"
    )
    fetch_sizes.add_argument("doi")
    fetch_sizes.add_argument("directory", type=Path)
    fetch_sizes.add_argument("--sha256")
    fetch_sizes.set_defaults(handler=_ebas)
    weather = commands.add_parser(
        "hrrr-preview", help="select an hourly HRRR field"
    )
    weather.add_argument("cycle")
    weather.add_argument("lead", type=int)
    weather.add_argument("variable")
    weather.add_argument("level")
    weather.add_argument("--domain", default="conus")
    weather.add_argument("--product", default="wrfsfc")
    weather.set_defaults(handler=_hrrr)
    weather_fetch = commands.add_parser(
        "hrrr-download", help="fetch a saved HRRR field"
    )
    weather_fetch.add_argument("selection", type=Path)
    weather_fetch.add_argument("directory", type=Path)
    weather_fetch.add_argument("--sha256")
    weather_fetch.set_defaults(handler=_hrrr)
    radar = commands.add_parser(
        "nexrad-search", help="list Level II volume starts"
    )
    radar.add_argument("station")
    radar.add_argument("start", help="inclusive ISO timestamp with UTC offset")
    radar.add_argument("end", help="exclusive ISO timestamp with UTC offset")
    radar.set_defaults(handler=_nexrad)
    radar_fetch = commands.add_parser(
        "nexrad-download", help="download selected radar volumes"
    )
    radar_fetch.add_argument(
        "selection", type=Path, help="saved nexrad-search JSON"
    )
    radar_fetch.add_argument("directory", type=Path)
    radar_fetch.set_defaults(handler=_nexrad)
    cover = commands.add_parser(
        "worldcover-search", help="list ESA WorldCover Map tiles"
    )
    cover.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        required=True,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
    )
    cover.add_argument("--year", type=int, default=2021)
    cover.add_argument("--version", default="v200")
    cover.set_defaults(handler=_worldcover)
    fetch_cover = commands.add_parser(
        "worldcover-download", help="retrieve selected Map tiles"
    )
    fetch_cover.add_argument(
        "selection", type=Path, help="saved worldcover-search JSON"
    )
    fetch_cover.add_argument("directory", type=Path)
    fetch_cover.set_defaults(handler=_worldcover)
    usgs = commands.add_parser(
        "usgs-3dep-search", help="preview current terrain editions"
    )
    usgs.set_defaults(handler=_usgs)
    usgs.add_argument(
        "--bbox",
        required=True,
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
    )
    usgs.add_argument(
        "--save", type=Path, help="save the dated selection as JSON"
    )
    terrain = commands.add_parser(
        "usgs-3dep-download", help="retrieve dated terrain originals"
    )
    terrain.set_defaults(handler=_usgs)
    terrain.add_argument("source_id", nargs="?")
    terrain.add_argument("target", type=Path, nargs="?")
    terrain.add_argument(
        "--selection", type=Path, help="saved selection or acquisition manifest"
    )
    terrain.add_argument("--directory", type=Path)
    search = commands.add_parser(
        "earthdata-search", help="print NASA science files as JSON lines"
    )
    collection = search.add_mutually_exclusive_group(required=True)
    collection.add_argument("--collection-id")
    collection.add_argument("--short-name")
    search.add_argument("--version")
    search.add_argument("--start", required=True)
    search.add_argument("--end", required=True)
    search.add_argument(
        "--bbox",
        nargs=4,
        type=float,
        metavar=("WEST", "SOUTH", "EAST", "NORTH"),
    )
    commands.add_parser(
        "verify", help="verify a local file and print its receipt"
    ).add_argument("target", type=Path)
    submit = commands.add_parser(
        "copernicus-submit", help="submit an ADS job and print its ID"
    )
    submit.add_argument("collection")
    submit.add_argument(
        "inputs",
        type=Path,
        help="JSON file containing dataset selection fields",
    )
    return parser


def _submit(collection: str, path: Path) -> str:
    selection = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(selection, dict):
        raise ValueError("Supply a JSON object of ADS selection fields.")
    return sources.submit_copernicus(collection, selection)


def _manage_credential(args: argparse.Namespace) -> None:
    match args.command:
        case "login":
            sources.login(args.provider, offline=args.offline)
            print(f"Saved {args.provider} credential.")
        case "status":
            print(sources.credential_status(args.provider))
        case "logout":
            sources.logout(args.provider)
            print(f"Cleared stored {args.provider} credential.")


def _print_search(args: argparse.Namespace) -> None:
    for asset in sources.search_earthdata(
        collection_id=args.collection_id,
        short_name=args.short_name,
        version=args.version,
        start=args.start,
        end=args.end,
        bounding_box=args.bbox,
    ):
        print(json.dumps(asdict(asset)))


def _aeronet(args):
    query = sources.AeronetQuery(
        start=args.start,
        end=args.end,
        site=args.site,
        bbox=tuple(args.bbox) if args.bbox else None,
        product=args.product,
        level=args.level,
        averaging=args.averaging,
        illumination=args.illumination,
    )
    if args.command == "aeronet-preview":
        print(json.dumps({**asdict(query), "url": query.url}, indent=2))
    else:
        print(
            sources.download_aeronet(
                query, args.target, expected_sha256=args.sha256
            )
        )


def _e3sm(args):
    if args.command == "e3sm-list":
        print(json.dumps(sources.list_e3sm_inputs(), indent=2))
        return
    operation = (
        sources.download_e3sm_inputs
        if args.command == "e3sm-download"
        else sources.verify_e3sm_inputs
    )
    for path in operation(args.directory):
        print(path)


def _pangaea(args):
    if args.command == "pangaea-preview":
        record = sources.preview_pangaea(args.doi, filename=args.filename)
        print(json.dumps(asdict(record), indent=2))
    else:
        print(
            sources.download_pangaea(
                args.doi,
                args.directory,
                filename=args.filename,
                expected_sha256=args.sha256,
            )
        )


def _zenodo(args):
    if args.command == "zenodo-preview":
        print(
            json.dumps(
                asdict(sources.preview_zenodo(args.identifier)), indent=2
            )
        )
    else:
        for path in sources.download_zenodo_files(
            args.identifier, args.filenames, args.directory
        ):
            print(path)


def _earthcare(args):
    if args.command == "earthcare-search":
        pairs = sources.search_earthcare(args.start, args.end, bbox=args.bbox)
        print(json.dumps([asdict(pair) for pair in pairs], indent=2))
        return
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if not isinstance(selection, list):
        raise ValueError("Expected a list of EarthCARE pairs.")
    pairs = [sources.EarthcarePair.from_dict(item) for item in selection]
    matches = [
        p for p in pairs if p.extinction.product_id == args.extinction_id
    ]
    if len(matches) != 1:
        raise ValueError("Select one EarthCARE extinction ID from the search.")
    for path in sources.download_earthcare(matches[0], args.directory):
        print(path)


def _ebas(args):
    if args.command == "ebas-search":
        records = sources.search_ebas(
            args.start,
            args.end,
            facility=args.facility,
            instrument=args.instrument,
        )
        print(json.dumps([asdict(record) for record in records], indent=2))
        return
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if not isinstance(selection, list):
        raise ValueError("Expected a list of EBAS records.")
    try:
        records = [sources.EbasRecord(**item) for item in selection]
    except TypeError as exc:
        raise ValueError("Invalid saved EBAS record.") from exc
    matches = [record for record in records if record.doi == args.doi]
    if len(matches) != 1:
        raise ValueError(
            "Expected one matching DOI in the saved EBAS selection."
        )
    print(
        sources.download_ebas(
            matches[0], args.directory, expected_sha256=args.sha256
        )
    )


def _hrrr(args):
    if args.command == "hrrr-preview":
        result = sources.preview_hrrr(
            args.cycle,
            args.lead,
            args.variable,
            args.level,
            domain=args.domain,
            product=args.product,
        )
        print(json.dumps(asdict(result), indent=2))
        return
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    try:
        field = sources.HrrrMessage(**selection)
    except TypeError as exc:
        raise ValueError("Invalid saved HRRR selection.") from exc
    print(
        sources.download_hrrr(
            field, args.directory, expected_sha256=args.sha256
        )
    )


def _nexrad(args):
    if args.command == "nexrad-search":
        volumes = sources.search_nexrad(args.station, args.start, args.end)
        print(json.dumps([asdict(volume) for volume in volumes], indent=2))
        return
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if not isinstance(selection, list):
        raise ValueError("Expected a list of NEXRAD volumes.")
    try:
        volumes = [sources.NexradVolume(**entry) for entry in selection]
    except TypeError as exc:
        raise ValueError("Invalid NEXRAD selection entry.") from exc
    if not volumes:
        raise ValueError("No NEXRAD volumes in the saved selection.")
    for volume in volumes:
        print(sources.download_nexrad(volume, args.directory))


def _worldcover(args):
    if args.command == "worldcover-search":
        tiles = sources.search_worldcover(
            args.bbox, year=args.year, version=args.version
        )
        print(json.dumps([asdict(tile) for tile in tiles], indent=2))
        return
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    if not isinstance(selection, list):
        raise ValueError("Expected a list of WorldCover tiles.")
    try:
        tiles = [sources.WorldCoverTile(**entry) for entry in selection]
    except TypeError as exc:
        raise ValueError("Invalid WorldCover selection entry.") from exc
    for tile in tiles:
        print(sources.download_worldcover(tile, args.directory))


def _usgs(args):
    from particula.data.sources._usgs_collection import (
        _save_new,
        selection_for,
    )

    if args.command == "usgs-3dep-search":
        selection = selection_for(
            args.bbox, sources.search_usgs_3dep(bbox=args.bbox)
        )
        if args.save:
            _save_new(selection, args.save)
        print(json.dumps(selection, indent=2))
    elif (
        args.selection
        and args.directory
        and not (args.source_id or args.target)
    ):
        print(
            sources.download_usgs_3dep_selection(args.selection, args.directory)
        )
    elif (
        args.source_id
        and args.target
        and not (args.selection or args.directory)
    ):
        print(sources.download_usgs_3dep(args.source_id, args.target))
    else:
        raise ValueError(
            "Supply SOURCE_ID TARGET or --selection FILE --directory DIR."
        )


def _run(args: argparse.Namespace) -> None:
    match args.command:
        case "login" | "status" | "logout":
            _manage_credential(args)
        case "arm-list":
            names = sources.list_arm_files(
                args.datastream, args.start, args.end
            )
            for name in names:
                print(name)
        case "arm-download":
            print(sources.download_arm(args.filename, args.target))
        case "earthdata-search":
            _print_search(args)
        case "verify":
            print(json.dumps(sources.verify_download(args.target), indent=2))
        case "earthdata-download":
            print(
                sources.download_earthdata(args.url_or_granule_id, args.target)
            )
        case "copernicus-submit":
            print(_submit(args.collection, args.inputs))
        case "copernicus-download":
            print(sources.download_copernicus(args.job_id, args.target))


def main(argv: list[str] | None = None) -> None:
    """Run the Particula data-source CLI."""
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        getattr(args, "handler", _run)(args)
    except (
        sources.CredentialError,
        sources.DownloadError,
        OSError,
        ValueError,
        EOFError,
    ) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
