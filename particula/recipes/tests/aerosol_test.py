"""Bounded numeric inputs are neither analysis nor restart records."""

import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest

from particula.execution.analysis_io import load_analysis
from particula.execution.archive import read_archive, write_archive
from particula.recipes import load_aerosol, resolve_simulation, save_aerosol


def test_input_roundtrip(state, binding):
    """Preserve ordered gas lanes, counts and all raw values."""
    restored = load_aerosol(binding)
    for owner in ("particles", "gas", "environment"):
        for name, value in vars(getattr(state, owner)).items():
            np.testing.assert_equal(
                getattr(getattr(restored, owner), name), value
            )
    with pytest.raises(ValueError, match="kind"):
        load_analysis(binding)
    with pytest.raises(ValueError, match="kind"):
        read_archive(binding, kind="restart")


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("population", -1.0),
        ("charge", np.nan),
        ("pressure", 0.0),
        ("temperature", -1.0),
        ("volume", 0.0),
        ("molar_mass", np.inf),
        ("saturation_ratio", -1.0),
        ("masses", 1.0),
        ("density", -1.0),
        ("concentration", -1.0),
    ],
)
def test_untrusted_values(binding, key, value):
    """Revalidate payloads even with matching transport hashes."""
    metadata, arrays, _ = read_archive(binding, kind="aerosol")
    arrays[key].fill(value)
    write_archive(binding, kind="aerosol", metadata=metadata, arrays=arrays)
    with pytest.raises(ValueError, match=key):
        load_aerosol(binding)


def test_reject_size_varying_composition(state, binding):
    """Do not collapse two different donor compositions to one material."""
    p = state.particles
    p.masses = np.concatenate((p.masses, p.masses[:, ::-1]), axis=2)
    p.density = np.array([1000.0, 1100.0])
    with pytest.raises(ValueError, match="masses"):
        save_aerosol(state, binding)
    assert load_aerosol(binding).particles.n_species == 1


@pytest.mark.parametrize(
    ("field", "key", "value"),
    [
        ("metadata", "schema_version", "2"),
        ("metadata", "gas_names", ["air", "air"]),
        ("metadata", "radius_grid", [1.0, 2.0, 3.0, 4.0]),
        ("dimensions", "box", True),
        ("dimensions", "slot", 2**60),
        ("dimensions", "material", 2),
        ("dimensions", "gas", 1),
        ("axes", "population", ["slot", "box"]),
        ("units", "masses", "g"),
        ("units", "temperature", "K * 1"),
        ("units", "partitioning", "1"),
        ("units", "saturation_ratio", "1"),
        ("masses", "shape", [1, 4, 2]),
        ("molar_mass", "shape", [1]),
        ("partitioning", "dtype", "<f8"),
        ("population", "dtype", "|O"),
        ("pressure", "dtype", "<f4"),
        ("population", "shape", [1, 2**62]),
    ],
)
def test_manifest_before_array_load(binding, monkeypatch, field, key, value):
    """Check all dimensions, axes and dtypes before decoding even one array."""
    with zipfile.ZipFile(binding) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    manifest = json.loads(contents["manifest.json"])
    sections = {**manifest, **manifest["metadata"], **manifest["arrays"]}
    sections[field][key] = value
    contents["manifest.json"] = json.dumps(manifest)
    with zipfile.ZipFile(binding, "w") as archive:
        for name, payload in contents.items():
            archive.writestr(name, payload)
    monkeypatch.setattr(
        np, "load", lambda *a, **kw: pytest.fail("decoded payload")
    )
    with pytest.raises(ValueError, match="aerosol"):
        load_aerosol(binding)


@pytest.mark.parametrize("length", [1, 1024 * 1024])
def test_extra_member_or_expansion(binding, monkeypatch, length):
    """Reject even a highly compressible extra member before decoding."""
    with zipfile.ZipFile(
        binding, "a", compression=zipfile.ZIP_DEFLATED
    ) as archive:
        archive.writestr("extra", bytes(length))
    monkeypatch.setattr(
        np, "load", lambda *a, **kw: pytest.fail("decoded payload")
    )
    with pytest.raises(ValueError, match="members|budget"):
        load_aerosol(binding)


@pytest.mark.parametrize("member", ["manifest.json", "arrays/0.npy"])
def test_corrupt_deflate_block(binding, member):
    """Reject a reserved DEFLATE block type in either part of the input."""
    with zipfile.ZipFile(binding) as archive:
        info = archive.getinfo(member)
    assert info.compress_type == zipfile.ZIP_DEFLATED
    # Writer uses ASCII names and no local extra data for these small files.
    offset = info.header_offset + 30 + len(member)
    data = bytearray(binding.read_bytes())
    data[offset] |= 0b110
    binding.write_bytes(data)
    with pytest.raises(ValueError, match="compressed aerosol"):
        load_aerosol(binding)


def test_missing_input_keeps_filesystem_error(tmp_path):
    """A missing file is distinct from corrupt archive contents."""
    with pytest.raises(FileNotFoundError):
        load_aerosol(tmp_path / "absent")


@pytest.mark.parametrize("member", ["manifest.json", "arrays/0.npy"])
@pytest.mark.parametrize("header", ["local", "central", "both"])
@pytest.mark.parametrize(
    ("offset", "value"),
    [
        pytest.param(0, 255, id="unsupported-version"),
        pytest.param(2, 1, id="encrypted"),
        pytest.param(2, 1 << 5, id="patched"),
        pytest.param(2, 1 << 6, id="strong-encryption"),
        pytest.param(4, 255, id="unknown-method"),
        pytest.param(4, zipfile.ZIP_BZIP2, id="non-profile-method"),
    ],
)
def test_unsupported_zip_encoding(binding, member, header, offset, value):
    """Reject unsupported fields in either header or both together."""
    _change_encoding(binding, member, header, offset, value)
    with pytest.raises(ValueError, match="aerosol ZIP"):
        load_aerosol(binding)


def _change_encoding(binding, member, header, offset, value):
    with zipfile.ZipFile(binding) as archive:
        local = archive.getinfo(member).header_offset
    data = bytearray(binding.read_bytes())
    # The writer uses a 46-byte central header followed by the ASCII name.
    central = data.rindex(member.encode()) - 46
    assert data[central : central + 4] == b"PK\x01\x02"
    # Version needed, flags and compression are consecutive 16-bit fields.
    for name, start in (("local", local + 4), ("central", central + 6)):
        if header in (name, "both"):
            pos = start + offset
            data[pos : pos + 2] = value.to_bytes(2, "little")
    binding.write_bytes(data)


@pytest.mark.parametrize("member", ["manifest.json", "arrays/0.npy"])
@pytest.mark.parametrize("header", ["local", "central"])
@pytest.mark.parametrize(
    ("offset", "value"),
    [(0, 45), (2, 0x0800), (4, zipfile.ZIP_STORED)],
    ids=["version", "utf8", "stored-vs-deflate"],
)
def test_inconsistent_allowed_encoding(
    binding, member, header, offset, value, monkeypatch
):
    """Individually valid fields must agree before even the manifest loads."""
    _change_encoding(binding, member, header, offset, value)
    monkeypatch.setattr(
        zipfile.ZipFile, "read", lambda *a, **kw: pytest.fail("read member")
    )
    with pytest.raises(ValueError, match="aerosol ZIP"):
        load_aerosol(binding)


def test_local_header_out_of_bounds(binding):
    """Reject a local header that would extend past the end of the file."""
    data = bytearray(binding.read_bytes())
    # The last four bytes before the central filename hold the local offset.
    name = data.rindex(b"arrays/0.npy")
    data[name - 4 : name] = (len(data) - 1).to_bytes(4, "little")
    binding.write_bytes(data)
    with pytest.raises(ValueError, match="aerosol ZIP local header offset"):
        load_aerosol(binding)


@pytest.mark.parametrize("method", [zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED])
def test_data_descriptors(binding, state, method):
    """Allow streamed members with sizes and CRC in trailing descriptors."""

    class Stream(io.BytesIO):
        def seek(self, *args):
            raise io.UnsupportedOperation("non-seekable")

    stream = Stream()
    with (
        zipfile.ZipFile(binding) as source,
        zipfile.ZipFile(stream, "w", compression=method) as target,
    ):
        for name in source.namelist():
            target.writestr(name, source.read(name))
    binding.write_bytes(stream.getvalue())
    with zipfile.ZipFile(binding) as archive:
        assert all(entry.flag_bits & 8 for entry in archive.infolist())
    np.testing.assert_array_equal(
        load_aerosol(binding).particles.population, state.particles.population
    )


def test_stored_input(binding):
    """Changing ZIP compression preserves values and scientific identity."""
    recipe = Path(__file__).with_name("simulation.json").read_bytes()
    compressed = resolve_simulation(recipe, aerosol=binding)
    metadata, arrays, _ = read_archive(binding, kind="aerosol")
    write_archive(
        binding,
        kind="aerosol",
        metadata=metadata,
        arrays=arrays,
        compressed=False,
    )
    np.testing.assert_array_equal(
        load_aerosol(binding).particles.population, arrays["population"]
    )
    stored = resolve_simulation(recipe, aerosol=binding)
    assert stored.canonical_json == compressed.canonical_json
    assert stored.sha256 == compressed.sha256
