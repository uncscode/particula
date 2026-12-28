"""Shared fixtures for repository script tests."""

import shutil
from copy import deepcopy

import pytest


@pytest.fixture(scope="session")
def offline_catalog(tmp_path_factory):
    """Build the pinned release once per worker and return isolated copies."""
    from particula.dynamics.chemistry.catalog import ChemistryCatalog
    from scripts import audit_chemistry_catalog as audit

    root = tmp_path_factory.mktemp("catalog-template")
    template = ChemistryCatalog(root / "db")
    snapshots = audit._install(template, root / "assets")

    def copy_catalog():
        # Installation has closed every connection. Keep both the writable
        # database and all nested manifest data private to each consumer.
        path = tmp_path_factory.mktemp("catalog") / "db"
        shutil.copyfile(template.path, path)
        return ChemistryCatalog(path), deepcopy(snapshots)

    return copy_catalog
