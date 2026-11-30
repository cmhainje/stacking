"""Stage II: delta J for groups ("labels") of tracers, with jackknife errors.

Everything here is linear until the very end, so the plan is:
  1. sum the fine per-galaxy rows into (region, label) cells        [stream, once]
  2. sum the per-partition random rows into (region, z-slice) cells  [stream, once]
  3. rebin both to coarse (r, wl)                                    [cheap, small]
  4. delta J from the totals, and again leaving out each region      [cheap, small]
After steps 1-2, nothing is bigger than ~(n_region, n_label, n_r, n_wl).
"""

import json
import sys
import time
from argparse import ArgumentParser, Namespace
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import healpy as hp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from numpy.typing import NDArray
from talltable.partition import part_to_level_index
from tqdm import tqdm

from stacking import analysis
from stacking.catalog import Catalog, load_catalog
from stacking.estimator import Sums, combine
from stacking.paths import data_paths
from stacking.tables import Header, check_headers, inflate, read_header

BATCH = 4096  # rows read at once; ~0.2 GB of float64 galaxy sums on the LRG-Hα grid


def parse_args() -> Namespace:
    ap = ArgumentParser()
    ap.add_argument("table_dir", type=Path, help="has galaxies.parquet, randoms.parquet")
    ap.add_argument("-o", "--out", type=Path, required=True, help=".npz")
    ap.add_argument(
        "--z-edges", type=float, nargs="+",
        help="z bin edges for labeling tracers; defaults to tables' random slices",
    )
    ap.add_argument(
        "--jk-region-level", type=int, default=3,
        help="jackknife regions are healpix indices at this level",
    )
    return ap.parse_args()


# ---- labels and regions ---------------------------------------------------------------


def label_by_z(cat: Catalog, z_edges: NDArray) -> NDArray:
    """given z bins, assign labels to each tracer. returns ints in [0, n_labels)"""
    label = np.searchsorted(z_edges, cat.z, side="right") - 1
    assert ((0 <= label) & (label < len(z_edges) - 1)).all()
    return label


def galaxy_region(cat: Catalog, level: int) -> NDArray:
    """healpix index (nside = 2^level) for each tracer in the catalog"""
    return hp.vec2pix(2**level, *cat.vec.T, nest=True)


def partition_region(part: int, level: int) -> int:
    """healpix index (nside = 2^level) for the given partition (if `level` is coarser)"""
    lvl, idx = part_to_level_index(part)
    assert lvl >= level, f"partition {part} is coarser than the regions"
    return idx >> (2 * (lvl - level))


# ---- stage 1 tables -> per-(region, label) sums -----------------------------------------


def stack_shape(header: Header) -> tuple[int, int]:
    return len(header.r_edges) - 1, len(header.wl_edges) - 1


def reshape(sums: Sums, *lead: int) -> Sums:
    """split the first axis of `sums` (normally N_tracer) into `lead` (tuple of ints)."""
    return Sums(*(getattr(sums, k).reshape(*lead, *getattr(sums, k).shape[1:]) for k in "SZVN"))


def sum_galaxies(path: Path, cat: Catalog, cell: NDArray, n_cells: int) -> Sums:
    """Weighted sums of the galaxies' rows within each cell: (n_cells, n_r, n_wl).

    path: path to table
    cat:  catalog
    cell: cell index for each tracer in `cat`
    tracers missing from the table (no pixels at all) add nothing."""
    header = read_header(path)
    order = np.argsort(cat.id)
    total = Sums(*(np.zeros((n_cells, *stack_shape(header))) for _ in range(4)))

    file = pq.ParquetFile(path)
    n_batches = -(-file.metadata.num_rows // BATCH)
    for batch in tqdm(file.iter_batches(batch_size=BATCH), total=n_batches, desc="galaxies"):
        table = pa.Table.from_batches([batch])
        id = table["id"].to_numpy()
        rows = order[np.searchsorted(cat.id, id, sorter=order)]
        assert np.array_equal(cat.id[rows], id), "table has ids that aren't in the catalog"
        total = total + combine(inflate(table, header), cat[rows], cell[rows], n_cells)

    return total


def sum_randoms(
    path: Path, header: Header, level: int, jk_regions: NDArray
) -> tuple[Sums, NDArray]:
    """Random sums (n_region, n_slice, n_r, n_wl) and summed weights (n_region, n_slice).

    path: randoms.parquet, one row per (partition, slice)
    jk_regions: the sorted healpix indices that are jackknife regions."""
    check_headers(header, read_header(path))
    n_slice = len(header.z_edges) - 1
    shape = (len(jk_regions), n_slice, *stack_shape(header))
    total = Sums(*(np.zeros(shape) for _ in range(4)))
    W = np.zeros((len(jk_regions), n_slice))

    file = pq.ParquetFile(path)
    n_batches = -(-file.metadata.num_rows // BATCH)
    for batch in tqdm(file.iter_batches(batch_size=BATCH), total=n_batches, desc="randoms"):
        table = pa.Table.from_batches([batch])
        pix = [partition_region(p, level) for p in table["part"].to_numpy().tolist()]
        region = np.searchsorted(jk_regions, pix)
        assert np.array_equal(jk_regions[region], pix)
        cell = (region, table["slice"].to_numpy())

        sums = inflate(table, header)
        for k in "SZVN":
            np.add.at(getattr(total, k), cell, getattr(sums, k))
        np.add.at(W, cell, table["W"].to_numpy())

    return total, W


@contextmanager
def timed(what: str) -> Iterator[None]:
    """Print how long the block took."""
    start = time.perf_counter()
    yield
    print(f"{what}: {time.perf_counter() - start:.1f} s")


# ---- main -------------------------------------------------------------------------------


def main(table_dir: Path, out: Path, z_edges: list[float] | None, jk_region_level: int) -> None:
    sys.stdout.reconfigure(line_buffering=True)  # print promptly, even to a pipe or file
    galaxies, randoms = table_dir / "galaxies.parquet", table_dir / "randoms.parquet"
    header = read_header(galaxies)
    prov = header.provenance

    # the same tracers make_tables used, from the config stored in the table
    with timed("catalog"):
        tracer, caps = json.loads(prov["config.tracer"]), json.loads(prov["config.caps"])
        cat = load_catalog(data_paths(tracer, caps))
        cat = cat[(cat.z >= header.z_edges[0]) & (cat.z < header.z_edges[-1])]

    # labels, regions, and random z-slices for every tracer
    label_edges = header.z_edges if z_edges is None else np.array(z_edges)
    label = label_by_z(cat, label_edges)
    n_label = len(label_edges) - 1
    n_slice = len(header.z_edges) - 1
    z_slice = np.searchsorted(header.z_edges, cat.z, side="right") - 1

    parts = np.unique(pq.read_table(randoms, columns=["part"])["part"].to_numpy()).tolist()
    pix = galaxy_region(cat, jk_region_level)
    regions = np.unique(np.concatenate([pix, [partition_region(p, jk_region_level) for p in parts]]))
    region = np.searchsorted(regions, pix)
    n_region = len(regions)
    print(f"{len(cat)} tracers, {n_label} labels, {n_region} regions, {len(parts)} partitions")

    # data: weighted sums in every (region, label) cell
    with timed("galaxies"):
        data = sum_galaxies(galaxies, cat, region * n_label + label, n_region * n_label)
        data = reshape(data, n_region, n_label)

    # data weight in each (region, label, slice), counted from the catalog, by
    # where the tracer lives, so it follows the same rule as the randoms' W
    W_data = np.zeros((n_region, n_label, n_slice))
    np.add.at(W_data, (region, label, z_slice), cat.weight)

    # randoms: sums and weights in every (region, slice) cell
    with timed("randoms"):
        rand, W_rand = sum_randoms(randoms, header, jk_region_level, regions)

    # coarse bins; every coarse edge must be a fine edge. hard-wired for the LRG-Hα run:
    #   r: 0, .05, .1, .2, .3, .53, .95, 1.7, 3 cMpc
    #   wl: groups of 4 fine bins, Δlnλ = 0.024 ~ SPHEREx's R ≈ 41 here
    r_coarse = header.r_edges[[0, 2, 4, 8, 12, 19, 26, 33, 40]]
    wl_coarse = header.wl_edges[::4]
    r_groups = analysis.bin_groups(header.r_edges, r_coarse)
    wl_groups = analysis.bin_groups(header.wl_edges, wl_coarse)
    data = analysis.rebin(data, r_groups, len(r_coarse) - 1, wl_groups, len(wl_coarse) - 1)  # (n_region, n_label, n_R, n_WL)
    rand = analysis.rebin(rand, r_groups, len(r_coarse) - 1, wl_groups, len(wl_coarse) - 1)  # (n_region, n_slice, n_R, n_WL)

    # the measurement: sum over regions, then estimate
    total = lambda s: Sums(*(getattr(s, k).sum(axis=0) for k in "SZVN"))
    dJ = analysis.estimate(total(data), W_data.sum(0), total(rand), W_rand.sum(0))

    # errors: the same, leaving out one region at a time
    with timed("jackknife"):
        samples = analysis.jackknife(data, W_data, rand, W_rand)  # (n_region, n_label, n_R, n_WL)
    cov = analysis.jackknife_cov(samples)  # (n_label * n_R * n_WL,) squared

    # H-alpha line excess, and its errors from the same jackknife samples
    line = analysis.line_excess(dJ, wl_coarse)  # (n_label, n_R)
    line_samples = analysis.line_excess(samples, wl_coarse)  # (n_region, n_label, n_R)
    line_err = np.sqrt(np.diag(analysis.jackknife_cov(line_samples))).reshape(line.shape)

    np.savez(
        out,
        label_edges=label_edges, r_edges=r_coarse, wl_edges=wl_coarse,
        delta_J=dJ, jackknife=samples, cov=cov,
        line=line, line_jackknife=line_samples,
        n_tracer=np.bincount(label, minlength=n_label),
        header=json.dumps(prov),
    )

    for i in range(n_label):
        print(f"label {i}: z {label_edges[i]:.3f}-{label_edges[i + 1]:.3f}")
        for j in range(len(r_coarse) - 1):
            r0, r1 = r_coarse[j], r_coarse[j + 1]
            print(f"  r {r0:5.3f}-{r1:5.3f}  line {line[i, j]: .3e} ± {line_err[i, j]:.3e}")


if __name__ == "__main__":
    main(**vars(parse_args()))
