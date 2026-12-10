"""Let archived anima-2b-v2 RAWs load after unrelated source edits.

A RAW binds the hashes of the product and core sources that wrote it, so any later edit
to one of those files refuses it, even an edit that leaves the anima-2b-v2 load path alone.
Each entry below lists the hashes that changed since an earlier main revision; a RAW from
that revision loads only if every other field still matches the running code. CI reloads
a RAW written by that revision and checks the samples are identical.
"""

import copy

from .cycle28 import CYCLE28_PROFILE

ARCHIVED = (
    # main e1f889a (Dec 9). Since then the joint2 port added a profile to cycle28.py and
    # reference.py and bumped core to 0.17.0, and train.py changed as noted below; the
    # anima-2b-v2 bank and game are unchanged.
    {
        ("shared_api", "package_version"): "0.16.0",
        ("shared_api", "sources", "particle_sliders.reference"): (
            "2a091603c531c9a13066aad7ca9754f5412e68babb112d35c0686fa4b06780a5"
        ),
        ("product_sources", "cycle28.py"): "9ee33c92f88d0b230ea5bf7d44ffdc17e9c0067482482b662eef19e1a6f40ac1",
        ("product_sources", "train.py"): "65fb179f21b9c38214ff3886f7db0a094b0f852bd96fc2d1f2fdc8145aede369",
    },
    # main f6624c0 (Dec 10). Since then train.py takes its default preset from the core
    # (unified_v17) instead of ParticleGAN 0.17.0's unified_v19; the cycle28 path is unchanged.
    {
        ("product_sources", "train.py"): "65fb179f21b9c38214ff3886f7db0a094b0f852bd96fc2d1f2fdc8145aede369",
    },
)


def expected_for(expected, stored):
    """Return the metadata an archived RAW should carry, or ``expected`` when none applies."""
    if expected.get("profile") != CYCLE28_PROFILE or stored.get("profile") != CYCLE28_PROFILE:
        return expected
    for changed in ARCHIVED:
        archived = copy.deepcopy(expected)
        for (*parents, leaf), value in changed.items():
            node = archived
            for key in parents:
                node = node[key]
            node[leaf] = value
        if all(archived[key] == stored.get(key) for key in ("shared_api", "product_sources")):
            return archived
    return expected
