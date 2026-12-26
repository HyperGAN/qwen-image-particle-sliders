"""Replay earlier paired RAWs with the current engine.

The stored API and product hashes identify the writer. Only RAW inference uses
these deltas. The regular loader still checks every field and tensor, and FULL
resume always requires the original training contract.
"""

import copy

from .cycle28 import CYCLE28_PROFILE, JOINT2_PROFILE

# Unified v20 RAWs exported by 6ae55c3 with core 9700a8ef.
_V180 = {
    ("shared_api", "package_version"): "0.18.0",
    ("shared_api", "particlegan_version"): "0.18.0",
    (
        "shared_api",
        "sources",
        "particle_sliders.engine",
    ): "35f04aba98aca9bfa2a4fdf2f66b40f778d4b2223cb55b1db6681b58a9320458",
    (
        "shared_api",
        "sources",
        "particle_sliders.initialization",
    ): "9d6e47ec05787c2a23f287698257a7e713c8484b3534b371e8837a21bd87dfd7",
    ("product_sources", "cycle28.py"): "a0269630362b84d040393e6f14d48550bac98821d45db23492968424908fb8de",
    ("product_sources", "train.py"): "d73324ed3de234eedac2a35b4000c74f44060db570cb536e1ad0725126c807f7",
}
_V180_CYCLE28 = {
    **_V180,
    (
        "shared_api",
        "sources",
        "particle_sliders.anima_v2",
    ): "f191d94f357b6487f086268df3b79d144e1edcfa90a924627f972a3e8c71f825",
    (
        "shared_api",
        "sources",
        "particle_sliders.anima_v2_game",
    ): "a03dac1b293a1a5d79ddc90af73eae90de61d8a952838f243c84ea6c694f527e",
}
_V180_JOINT2 = {
    **_V180,
    (
        "shared_api",
        "sources",
        "particle_sliders.joint2",
    ): "dec278a1a330ec123e9f3695cc9a517d681cfb030f0b2acb4738cc7f0ece7dd7",
    (
        "shared_api",
        "sources",
        "particle_sliders.joint2_game",
    ): "e92e6eb382c6b0a83b1703513e900781f0bb0cdc5be1d36e3a7831b4b20e4b19",
}

# Writer on main at 1ffe694. Both profiles use the same v17 engine and host.
_V17 = {
    ("shared_api", "package_version"): "0.17.0",
    ("shared_api", "particlegan_version"): "0.17.0",
    ("formulation", "preset"): "unified_v17",
    (
        "shared_api",
        "sources",
        "particle_sliders.engine",
    ): "83d92c417028d0eeaf9a5e4d648861429c97e174cdae1208da03ab054d91eac3",
    (
        "shared_api",
        "sources",
        "particle_sliders.reference",
    ): "76bc660d83b1083b65b6968587d7a63ecef1b552a623a70e45f7625346d6c027",
    (
        "shared_api",
        "sources",
        "particle_sliders.initialization",
    ): "a6a4d793cfa7433c95830351740e3a0b2e1bf3d1eae2bc927a39b0a7d859f5c5",
    ("product_sources", "cycle28.py"): "45c417a6474e0b9efb4c1b5e7b63900535400fae81eaf4ee827f58966e7dede6",
    ("product_sources", "train.py"): "ca67c4034618a4098e48334a44cb9b108b7f3123a1229eb7b6298e73d1452b76",
}
_CYCLE28 = {
    **_V17,
    (
        "shared_api",
        "sources",
        "particle_sliders.anima_v2",
    ): "c3bc8b34fbde0dfdb72606acc14ac9eba3101d6d20d258c3c1ad67e81dc00f31",
    (
        "shared_api",
        "sources",
        "particle_sliders.anima_v2_game",
    ): "deba39239544c1d27697e7af0e5eec2b92aa24d5b507d38a6042cdf03ffa89c5",
}
_JOINT2 = {
    **_V17,
    (
        "shared_api",
        "sources",
        "particle_sliders.joint2",
    ): "ee8de260250d4595eaccf8b5457f6022cefbea310c42eb20b63411a96ed5ef75",
    (
        "shared_api",
        "sources",
        "particle_sliders.joint2_game",
    ): "5b064a07a9ea4622bd412b8b63fcc57979dfa7a4788886b1f2d8552451709cff",
}

# f6624c0 predates the default preset change in the legacy training script.
_PREVIOUS_TRAIN = "65fb179f21b9c38214ff3886f7db0a094b0f852bd96fc2d1f2fdc8145aede369"
ARCHIVED = (
    _V180_CYCLE28,
    # e1f889a was cycle28 only and used the earlier shared reference module.
    {
        **_CYCLE28,
        ("shared_api", "package_version"): "0.16.0",
        (
            "shared_api",
            "sources",
            "particle_sliders.reference",
        ): "2a091603c531c9a13066aad7ca9754f5412e68babb112d35c0686fa4b06780a5",
        ("product_sources", "cycle28.py"): "9ee33c92f88d0b230ea5bf7d44ffdc17e9c0067482482b662eef19e1a6f40ac1",
        ("product_sources", "train.py"): _PREVIOUS_TRAIN,
    },
    {**_CYCLE28, ("product_sources", "train.py"): _PREVIOUS_TRAIN},
    _CYCLE28,
    # 92e5c59 is the last 0.16.2 cycle28 writer, with core 8b5bdc5f.
    {
        ("shared_api", "package_version"): "0.16.0",
        ("shared_api", "particlegan_version"): "0.16.2",
        ("formulation", "preset"): "unified_v17",
        (
            "shared_api",
            "sources",
            "particle_sliders.anima_v2",
        ): "250c0476d66b81bb43192e2487105c5d2f64f10f67b8e3c8d73bc7d043d5fa7e",
        (
            "shared_api",
            "sources",
            "particle_sliders.anima_v2_game",
        ): "7a2d3ada900b544b40bb3cf7706b24a622933fe2b273fb13fa520e76dae78f4c",
        (
            "shared_api",
            "sources",
            "particle_sliders.engine",
        ): "448ccf9080c830ac8f8f1aa01a472740d83d74d531d8d132dc0b7b225cc2a257",
        (
            "shared_api",
            "sources",
            "particle_sliders.initialization",
        ): "8a46884f141e8b4b2f84aa6abba1fd2c8a3f6e5ddaffa5df32350a4e762c5d56",
        (
            "shared_api",
            "sources",
            "particle_sliders.reference",
        ): "2c5809edd3818fab9efdd0c5234ea6b5027de5fc0130155e537950471018a371",
        ("product_sources", "cycle28.py"): "c5efd8b3c18400809c407b0526d99981a3817db0e8f14df56de999cb6ff29d2a",
        ("product_sources", "train.py"): _PREVIOUS_TRAIN,
    },
)
_JOINT2_ARCHIVED = (
    _V180_JOINT2,
    {**_JOINT2, ("product_sources", "train.py"): _PREVIOUS_TRAIN},
    _JOINT2,
)


def expected_for(expected, stored):
    """Choose an exact known writer, leaving all runtime-specific fields intact."""
    profile = expected.get("profile")
    if profile != stored.get("profile"):
        return expected
    candidates = {CYCLE28_PROFILE: ARCHIVED, JOINT2_PROFILE: _JOINT2_ARCHIVED}
    for changed in candidates.get(profile, ()):
        archived = copy.deepcopy(expected)
        for (*parents, leaf), value in changed.items():
            node = archived
            for key in parents:
                node = node[key]
            node[leaf] = value
        if all(archived[key] == stored.get(key) for key in ("shared_api", "product_sources", "formulation")):
            return archived
    return expected
