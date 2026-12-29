"""Measurement products with unit definitions, grids and source-scoped IDs."""

import hashlib
from collections.abc import Iterable, Iterator
from typing import Self

import numpy as np
import polars as pl

from particula.data._binding import Binding
from particula.data.profile import digest


def _instrument_schema(manifest: dict) -> dict:
    """Validate stored instrument grids and derive the scan schema."""
    profile = manifest["profile"]
    schema = {
        "scan_id": pl.UInt64,
        "time_utc": pl.Datetime("ns", "UTC"),
        "source_line_start": pl.UInt64,
        "source_line_end": pl.UInt64,
        "repaired": pl.Boolean,
    }
    if digest(profile) != manifest["profile_sha256"]:
        raise ValueError("Measurement profile digest mismatch")
    for field in profile["fields"]:
        schema[field["name"]] = pl.Float64
        if qc := field.get("qc_variable"):
            schema[qc] = pl.Int64
    for name, context in manifest.get("context_variables", {}).items():
        schema[name] = pl.Float64
        if isinstance(context, dict) and (qc := context.get("qc_variable")):
            schema[qc] = pl.Int64
    if spec := profile.get("spectrum"):
        schema.update(_instrument_grid_schema(manifest, spec))
    elif manifest["grids"]:
        raise ValueError("Unexpected grid for scalar measurements")
    return schema


def _instrument_grid_schema(manifest: dict, spec: dict) -> dict:
    """Validate the instrument size grid and its fixed-width columns."""
    grids = manifest["grids"]
    if len(grids) != 1:
        raise ValueError("Expected one static size grid per file")
    grid_id, grid = next(iter(grids.items()))
    if digest(grid) != grid_id or grid["axes"] != [spec["axis"]]:
        raise ValueError("Invalid measured grid or bounds")
    if spec["quantity"] == "number_per_bin" and spec["axis"]["name"] == "bin":
        width = _size_bin_count(grid)
    else:
        width = _diameter_count(grid, manifest["source_format"])
    schema = {
        "grid_id": pl.String,
        spec["name"]: pl.Array(pl.Float64, width),
    }
    if qc := spec.get("qc_variable"):
        schema[qc] = (
            pl.Array(pl.Int64, width) if spec["qc_per_bin"] else pl.Int64
        )
    return schema


def _size_bin_count(grid: dict) -> int:
    """Validate reported size limits with or without source bin medians."""
    bounds = np.asarray(grid["bounds_m"])
    if (
        bounds.ndim != 2
        or bounds.shape[1] != 2
        or not bounds.size
        or not np.all(np.isfinite(bounds))
        or not np.all((0 <= bounds[:, 0]) & (bounds[:, 0] < bounds[:, 1]))
        or not np.all(bounds[1:, 0] >= bounds[:-1, 1])
    ):
        raise ValueError("Invalid size bin bounds")
    if grid["source_coordinate"] is not None:
        centers = np.asarray(grid["coordinates"]["bin"])
        if (
            centers.shape != (len(bounds),)
            or not np.all((bounds[:, 0] <= centers) & (centers <= bounds[:, 1]))
            or not np.all(np.diff(centers) > 0)
        ):
            raise ValueError("Invalid size bin medians")
    return len(bounds)


def _diameter_count(grid: dict, source_format: str) -> int:
    """Validate a measured diameter grid and its bounds or log widths."""
    centers = np.asarray(grid["coordinates"]["diameter"])
    if (
        centers.ndim != 1
        or not centers.size
        or not np.all(np.isfinite(centers) & (centers > 0))
        or not np.all(np.diff(centers) > 0)
    ):
        raise ValueError("Invalid measured diameter grid or bounds")
    if source_format == "icartt" and "bounds_m" not in grid:
        width = np.asarray(grid["log10_bin_width"])
        if width.shape not in ((), centers.shape) or not np.all(
            np.isfinite(width) & (width > 0)
        ):
            raise ValueError("Invalid reported log10 bin width")
    else:
        bounds = np.asarray(grid["bounds_m"])
        if (
            bounds.shape != (centers.size, 2)
            or not np.all(np.isfinite(bounds))
            or not np.all(
                (0 < bounds[:, 0])
                & (bounds[:, 0] <= centers)
                & (centers <= bounds[:, 1])
                & (bounds[:, 0] < bounds[:, 1])
            )
            or not np.all(bounds[1:, 0] >= bounds[:-1, 1])
        ):
            raise ValueError("Invalid measured diameter grid or bounds")
    return centers.size


class Measurement:
    """Measurements from one source, with a row per accepted scan.

    Attributes:
        lazy_frame: Scan columns in profile output units, with UTC timestamps.
            The source digest and first physical line identify each scan.
        lazy_issues: Parse diagnostics with inclusive physical line spans.
        manifest: Import provenance, including the profile and source layouts.
        grids: Coordinate definitions keyed by the grid ID stored on each scan
            that contains spectral or array data.
    """

    def __init__(
        self, scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict
    ) -> None:
        """Validate scan columns and coordinates against the source layouts.

        Args:
            scans: Lazy scan table with columns defined by the profile.
            issues: Lazy diagnostic table for the original source.
            manifest: Import manifest containing the profile, segment headers,
                grids and source digest.

        Raises:
            ValueError: Scan column types or grids disagree with the layouts.
        """
        self.lazy_frame = scans.with_columns(
            pl.lit(manifest["source_sha256"]).alias("source_sha256")
        )
        self.lazy_issues = issues
        self.manifest = manifest
        self.grids = manifest["grids"]
        fields = scans.collect_schema()
        if manifest.get("source_format") in {"netcdf", "icartt"}:
            expected = _instrument_schema(manifest)
        else:
            expected = self._delimited_schema(manifest)
        for name, dtype in expected.items():
            if fields.get(name) != dtype:
                raise ValueError(
                    f"Expected measurement column {name} with dtype {dtype}"
                )

    def _delimited_schema(self, manifest):
        """Derive the combined scan schema from the recorded file segments."""
        layouts = [
            Binding(manifest["profile"], s["header"], s["preamble"])
            for s in manifest["segments"]
        ]
        expected = pl.concat(
            [pl.DataFrame(schema=b.schema).lazy() for b in layouts],
            how="vertical_relaxed",
        ).collect_schema()
        if self.grids != {k: v for b in layouts for k, v in b.grids.items()}:
            raise ValueError("Grid definitions disagree with the source layout")
        return expected

    @property
    def product_id(self) -> str:
        """Identify the source interpretation, deployment and selected scans."""
        return digest(
            {
                key: self.manifest.get(key)
                for key in (
                    "source_sha256",
                    "profile_sha256",
                    "parser_version",
                    "deployment",
                    "selection",
                    "clock_corrections",
                )
            }
        )

    @property
    def frame(self) -> pl.DataFrame:
        """Collect the selected scans in memory, including their source IDs."""
        return self.lazy_frame.collect()

    @property
    def issues(self) -> pl.DataFrame:
        """Collect source-located diagnostics."""
        return self.lazy_issues.collect()

    def filter(
        self,
        predicate: pl.Expr
        | pl.Series
        | str
        | Iterable[pl.Expr | pl.Series | str]
        | bool
        | list[bool]
        | np.ndarray,
    ) -> Self:
        """Select scans while retaining the original source diagnostics.

        Args:
            predicate: Boolean expression, column, mask, or predicates
                accepted by Polars LazyFrame.filter.

        Returns:
            Measurement of the same type with a lazily filtered scan table.
            The manifest and diagnostics still describe the full source.
        """
        if isinstance(predicate, Iterator):
            predicate = list(predicate)
        if isinstance(predicate, bool):
            # Bare True and False serialize to the same plan on an empty frame.
            predicate = pl.lit(predicate)
        selected = self.lazy_frame.filter(predicate)
        # Stamp the actual Polars predicate so filtered products can be
        # persisted or used as distinct parents without collecting their scans.
        expression = pl.LazyFrame().filter(predicate).serialize()

        manifest = {
            **self.manifest,
            "selection": [
                *self.manifest.get("selection", []),
                hashlib.sha256(expression).hexdigest(),
            ],
        }
        return type(self)(selected, self.lazy_issues, manifest)

    def quality_summary(
        self,
        field: str,
        *,
        exclude_flags: str | Iterable[str] = (),
        exclude_repaired: bool = False,
    ) -> pl.LazyFrame:
        """Summarize a scalar field after explicit source-quality exclusions.

        Args:
            field: Name of a scalar field declared in the profile.
            exclude_flags: Exclude scans carrying these vendor or derived flags.
            exclude_repaired: Omit scans reconstructed from logger fragments.

        Returns:
            One lazy row with the source, exclusion policy, scan and sample
            counts, and UTC bounds of excluded scans. The mean weights each
            retained, non-null sample equally and uses the field's output unit.

        Raises:
            ValueError: The field is undeclared or the requested flag
                exclusions require a missing vendor status field.
        """
        fields = {f["name"] for f in self.manifest["profile"].get("fields", [])}
        if field not in fields:
            raise ValueError(f"Expected a declared scalar field: {field}")
        flags = (
            [exclude_flags]
            if isinstance(exclude_flags, str)
            else sorted(set(exclude_flags))
        )
        keep = ~pl.col("repaired") if exclude_repaired else pl.lit(True)
        if flags:
            flag_column = self._flag_column()
            if flag_column is None:
                raise ValueError("This source has no vendor status field")
            keep = keep & ~pl.any_horizontal(
                [pl.col(flag_column).list.contains(flag) for flag in flags]
            )
        value = pl.col(field).filter(pl.col("_keep"))
        excluded = pl.col("time_utc").filter(~pl.col("_keep"))
        return self.lazy_frame.with_columns(keep.alias("_keep")).select(
            pl.lit(self.manifest["source_sha256"]).alias("source_sha256"),
            pl.lit(flags, dtype=pl.List(pl.String)).alias("excluded_flags"),
            pl.lit(exclude_repaired).alias("exclude_repaired"),
            pl.len().alias("scans"),
            pl.col("_keep").sum().alias("retained"),
            value.count().alias("valid_samples"),
            value.mean().alias("mean"),
            excluded.min().alias("first_excluded"),
            excluded.max().alias("last_excluded"),
        )

    def _flag_column(self) -> str | None:
        """Return the name of the scan-level flag column, if present."""
        if "lineage" in self.manifest:
            return "quality_flags"
        return (
            "vendor_flags"
            if "vendor_flags" in self.manifest["profile"]
            else None
        )

    def flag_summary(self) -> pl.LazyFrame:
        """Count each quality condition once per scan.

        Returns:
            Lazy table of flag labels, affected and total scan counts, and
            the first and last UTC time at which each flag appeared.

        Raises:
            ValueError: The measurement has no declared quality flags.
        """
        flags = self._flag_column()
        if flags is None:
            raise ValueError("This source has no vendor status field")
        return (
            self.lazy_frame.select("time_utc", pl.col(flags).list.unique())
            .with_columns(pl.len().alias("total_scans"))
            .explode(flags)
            .drop_nulls(flags)
            .group_by(flags)
            .agg(
                pl.len().alias("scans"),
                pl.first("total_scans"),
                pl.col("time_utc").min().alias("first_seen"),
                pl.col("time_utc").max().alias("last_seen"),
            )
            .sort(flags)
        )

    def available_operations(self) -> dict[str, tuple[str, ...]]:
        """Map compatible operation names to their required input names."""
        profile = self.manifest["profile"]
        operations: dict[str, tuple[str, ...]] = {"filter": ()}
        if profile.get("fields"):
            operations["quality_summary"] = ("field",)
        if self._flag_column():
            operations["flag_summary"] = ()
        return operations


class ParticleCountRate(Measurement):
    """A measurement containing detector count rate in declared units."""

    def __init__(
        self, scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict
    ) -> None:
        """Require a profile that declares a detector count-rate field."""
        super().__init__(scans, issues, manifest)
        if not any(
            f["quantity"] == "count_rate"
            for f in manifest["profile"].get("fields", [])
        ):
            raise ValueError(
                "ParticleCountRate requires a detector count-rate field"
            )

    def available_operations(self) -> dict[str, tuple[str, ...]]:
        """Include sample flow as a prerequisite for number concentration."""
        return {
            **super().available_operations(),
            "number_concentration": ("sample_flow",),
        }


class NumberSizeSpectrum(Measurement):
    """Number per log10 diameter on an explicit physical diameter basis."""

    diameter_basis: str | None = None

    def __init__(
        self, scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict
    ) -> None:
        """Require a number-per-decade spectrum on a compatible grid."""
        super().__init__(scans, issues, manifest)
        spec = manifest["profile"].get("spectrum", {})
        if (
            spec.get("quantity") != "number_per_log10_diameter"
            or (
                self.diameter_basis is not None
                and spec["axis"]["basis"] != self.diameter_basis
            )
            or not self.grids
        ):
            raise ValueError(
                f"Expected a number-per-decade {self.diameter_basis} spectrum"
            )

    def integrated_number(self) -> pl.LazyFrame:
        """Integrate number concentration over the reported diameter bins.

        Instrument bounds supply each bin’s log10 width. Uniform AIM grids
        use the reciprocal of the reported channels per decade.

        Returns:
            Lazy table of scan IDs, UTC times and integrated number in the
            profile's concentration unit. A missing channel yields a null
            total for that scan.
        """
        bins = self._per_bin()
        total = pl.when(
            bins.list.drop_nulls().list.len() == bins.list.len()
        ).then(bins.list.sum())
        return self.lazy_frame.select(
            "scan_id", "time_utc", total.alias("integrated_number")
        )

    def _per_bin(self) -> pl.Expr:
        """Integrate dN/dlog10(D) over each bin using its grid width."""
        profile = self.manifest["profile"]
        spectrum = pl.col(profile["spectrum"]["name"]).cast(pl.List(pl.Float64))
        if self.manifest.get("source_format") in {"netcdf", "icartt"}:
            grid = next(iter(self.grids.values()))
            if "bounds_m" in grid:
                bounds = np.asarray(grid["bounds_m"])
                widths = np.log10(bounds[:, 1] / bounds[:, 0]).tolist()
            else:
                widths = grid["log10_bin_width"]
            return spectrum * pl.lit(widths)
        uniform = {k: v["log10_bin_width"] for k, v in self.grids.items()}
        return spectrum * pl.col("grid_id").replace_strict(
            uniform, return_dtype=pl.Float64
        )

    def bin_number_concentration(self) -> pl.LazyFrame:
        """Return number concentration per measured bin, retaining nulls."""
        return self.lazy_frame.select(
            "scan_id",
            "time_utc",
            "grid_id",
            self._per_bin().alias("bin_number_concentration"),
        )

    def available_operations(self) -> dict[str, tuple[str, ...]]:
        """Report the spectrum integral."""
        return {
            **super().available_operations(),
            "integrated_number": (),
            "bin_number_concentration": (),
        }


class MobilityNumberSpectrum(NumberSizeSpectrum):
    """Number per log10 electrical-mobility diameter."""

    diameter_basis = "electrical_mobility"


class AerodynamicNumberSpectrum(NumberSizeSpectrum):
    """Number per log10 aerodynamic diameter."""

    diameter_basis = "aerodynamic"


class OpticalNumberSpectrum(NumberSizeSpectrum):
    """Number per log10 optical-equivalent diameter."""

    diameter_basis = "optical"


def measurement(
    scans: pl.LazyFrame, issues: pl.LazyFrame, manifest: dict
) -> Measurement:
    """Select the product by measured quantities and coordinate basis."""
    profile = manifest["profile"]
    spectrum = profile.get("spectrum", {})
    if spectrum.get("quantity") == "number_per_log10_diameter":
        classes = (
            MobilityNumberSpectrum,
            AerodynamicNumberSpectrum,
            OpticalNumberSpectrum,
        )
        for cls in classes:
            if spectrum["axis"]["basis"] == cls.diameter_basis:
                return cls(scans, issues, manifest)
    if any(f["quantity"] == "count_rate" for f in profile.get("fields", [])):
        return ParticleCountRate(scans, issues, manifest)
    return Measurement(scans, issues, manifest)
