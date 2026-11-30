from argparse import ArgumentParser, Namespace
from pathlib import Path

import pyarrow.parquet as pq

from stacking.tables import merge_galaxies, merge_randoms, read_header


def parse_args() -> Namespace:
    ap = ArgumentParser()
    ap.add_argument("table_dir", type=Path, help="make_tables's out_dir")
    ap.add_argument(
        "--delete-parts", action="store_true",
        help="after merging, delete the per-partition tables",
    )
    return ap.parse_args()


def find_parts(table_dir: Path, kind: str) -> dict[int, Path]:
    """Paths to the tables, by partition number."""
    start, end = "part", f"-{kind}.parquet"
    paths = table_dir.glob(f"{start}*{end}")
    return {int(p.name.removeprefix(start).removesuffix(end)): p for p in paths}


def delete_parts(table_dir: Path, data: dict[int, Path], rand: dict[int, Path]) -> None:
    """Delete the per-partition tables, once the merged ones have been checked."""
    if not data and not rand:
        print("no partition tables to delete")
        return

    galaxies, randoms = table_dir / "galaxies.parquet", table_dir / "randoms.parquet"
    header = read_header(galaxies)

    # every partition made it into randoms.parquet, with one row per slice
    parts = pq.read_table(randoms, columns=["part"])["part"].to_numpy()
    n_slice = len(header.z_edges) - 1
    if set(parts.tolist()) != set(rand) or len(parts) != n_slice * len(rand):
        raise RuntimeError("randoms.parquet doesn't match the partition tables")

    for path in [*data.values(), *rand.values()]:
        path.unlink()
    print(f"deleted {len(data)} data and {len(rand)} random partition tables")


def main(table_dir: Path, delete_parts_after: bool) -> None:
    """Merge the per-partition tables into galaxies.parquet (one row per galaxy) and
    randoms.parquet (one row per partition and redshift slice).

    A merged table that already exists is complete (they're written under a temporary
    name, then renamed), so it's skipped."""
    data, rand = find_parts(table_dir, "data"), find_parts(table_dir, "rand")
    galaxies, randoms = table_dir / "galaxies.parquet", table_dir / "randoms.parquet"

    # make_tables writes data then rand
    unfinished = sorted(data.keys() ^ rand.keys())
    if unfinished:
        raise RuntimeError(f"partitions with only one of data and rand: {unfinished}")

    if galaxies.exists():
        print(f"{galaxies} exists; skipping")
    elif not data:
        raise RuntimeError(f"no tables in {table_dir}")
    else:
        # in order of partition number, neighbors are close enough together that only
        # ~12k split LRGs are ever waiting on the rest of their rows
        merge_galaxies([data[p] for p in sorted(data)], galaxies)

    if randoms.exists():
        print(f"{randoms} exists; skipping")
    else:
        merge_randoms([rand[p] for p in sorted(rand)], randoms, read_header(galaxies))

    if delete_parts_after:
        delete_parts(table_dir, data, rand)


if __name__ == "__main__":
    args = parse_args()
    main(args.table_dir, args.delete_parts)
