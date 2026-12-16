# Copyright (c) 2026 Keysight Technologies, Inc.

"""
Fold each checkpoint save's ``total_bytes`` marker into its region.

A save is captured as two ``checkpoint|...`` records: the region bracketing the save
(``checkpoint_region``, carrying ``op_id``) and a zero-duration marker emitted after it
returns (``emit_checkpoint``, carrying ``total_bytes``). Two records are forced at
capture time -- a record_function name is fixed at region entry and ``total_bytes`` is
known only after the save -- but the trace contract is ONE node per save: the region
with ``uri``/``func``/``checkpoint_id``/``op_id``/``total_bytes``. The two records join
on ``checkpoint_id``.

A save in progress when the profiler started has a marker and no region. A save in
progress when the profiler stopped can have a region and no marker.
"""

from __future__ import annotations

import warnings

from ._patterns import KIND_CHECKPOINT, encode, parse


def fold_checkpoint_totals(nodes: list[dict]) -> int:
    """
    Fold each ``total_bytes`` marker into its checkpoint region, in place.

    Append each marker's ``total_bytes`` to its region's name and delete the marker.
    Returns the number of saves folded.

    A marker with no region is deleted, and a region with no marker keeps no
    ``total_bytes``. One warning names their checkpoint ids. A ``checkpoint|`` node without
    ``checkpoint_id`` is a ``record_function`` of the workload, not of the capture: it stays as it is.

    Raises ValueError on a checkpoint node that is neither a region nor a marker, two
    regions or two markers sharing a checkpoint_id, a marker whose other fields disagree
    with its region's, or a marker that other nodes reference as their ctrl parent.
    """
    region_by_cid: dict[str, tuple[dict, dict[str, str]]] = {}
    marker_by_cid: dict[str, tuple[dict, dict[str, str]]] = {}
    for node in nodes:
        parsed = parse(node.get("name", ""))
        if parsed is None or parsed[0] != KIND_CHECKPOINT or "checkpoint_id" not in parsed[1]:
            continue
        fields = parsed[1]
        is_region = "op_id" in fields
        is_marker = "total_bytes" in fields
        if is_region == is_marker:
            raise ValueError(
                f"checkpoint node {node['id']} is neither a region (op_id, no total_bytes) nor "
                f"a total_bytes marker: {node['name']!r}"
            )
        by_cid = region_by_cid if is_region else marker_by_cid
        cid = fields["checkpoint_id"]
        if cid in by_cid:
            kind = "regions" if is_region else "total_bytes markers"
            raise ValueError(f"checkpoint_id {cid!r} has two {kind}: nodes {by_cid[cid][0]['id']} and {node['id']}")
        by_cid[cid] = (node, fields)

    if region_by_cid.keys() != marker_by_cid.keys():
        warnings.warn(
            f"checkpoint regions and total_bytes markers do not pair up by checkpoint_id: "
            f"regions without a marker {sorted(region_by_cid.keys() - marker_by_cid.keys())}, "
            f"markers without a region {sorted(marker_by_cid.keys() - region_by_cid.keys())}. "
            "A save in progress when the profiler started or stopped leaves one of the two. "
            "A region without a marker keeps no total_bytes, and a marker without a region is dropped.",
            stacklevel=2,
        )

    marker_ids = {marker["id"] for marker, _ in marker_by_cid.values()}
    for node in nodes:
        if node.get("ctrl_deps") in marker_ids:
            raise ValueError(f"node {node['id']} is a ctrl child of total_bytes marker {node['ctrl_deps']}")

    paired = sorted(region_by_cid.keys() & marker_by_cid.keys())
    for cid in paired:
        region, region_fields = region_by_cid[cid]
        marker, marker_fields = marker_by_cid[cid]
        total_bytes = marker_fields.pop("total_bytes")
        mismatched = {key for key, value in marker_fields.items() if region_fields.get(key) != value}
        if mismatched:
            raise ValueError(
                f"total_bytes marker {marker['id']} disagrees with its region {region['id']} on "
                f"{sorted(mismatched)}: {marker['name']!r} vs {region['name']!r}"
            )
        region["name"] = encode(KIND_CHECKPOINT, **region_fields, total_bytes=total_bytes)

    nodes[:] = [node for node in nodes if node["id"] not in marker_ids]
    return len(paired)
