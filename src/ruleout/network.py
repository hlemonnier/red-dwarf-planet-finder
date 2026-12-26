"""Build the network evidence used by the follow-up checks, one file per star."""

import sys

import paths
import numpy as np, pandas as pd, pipeline as pl, search_star


def large_evidence(tic, rows):
    """Read the FGK input files directly. The rule-out cache is the output of this step."""
    # The survey scripts use top-level imports (notably net9 inside stages).
    sys.path.append(str(paths.ROOT / "src" / "large"))
    import lcfast, requests, stages

    pieces = []
    for row in rows.sort_values("sector").itertuples():
        response = requests.get(stages.B + row.key, timeout=120)
        response.raise_for_status()
        # As in large/long_sectors.py, read both halves of the long TESS sectors.
        for segment in (0, 1) if row.sector in (97, 98) else (0,):
            grid = lcfast.grid(response.content, segment)
            if grid is not None:
                flux, aux = lcfast.split(grid[0])
                pieces.append((flux, aux, grid[1], row.sector))
    if not pieces:
        raise SystemExit(f"TIC {tic} has no usable FGK observations in {paths.READ}.")
    pieces.sort(key=lambda item: item[2]["t0"])
    fluxes, aux, metadata, sectors = zip(*pieces)
    f = np.stack(fluxes)
    # Use the same on-disk input types and padded batches as the survey.
    mean = f[:, 0].astype(np.float32)
    offsets = (f[:, 1:] - f[:, :1]).astype(np.float16)
    x = np.stack(aux).astype(np.float16)
    model = stages.network(f"data/models/large_{1 - tic % 2}.pt")
    batches = []
    for n, F, X, a, b, scale in stages.inference_batches(model, mean, offsets, x, "cpu"):
        # Restore physical units as in large/star_data.py, excluding the padding.
        scale = scale[:n].numpy().astype(float)[:, None, None]
        batches.append(
            (
                (a[:n].numpy() / scale).astype(np.float32),
                (b[:n].numpy() / scale**2).astype(np.float32),
                F[:n].numpy(),
                X[:n].float().numpy(),
            )
        )
    A, B, flux, channels = (np.concatenate(parts) for parts in zip(*batches))
    clock = np.array(
        [np.polyval([m["c3"], m["c2"], m["c1"], m["t0"]], np.arange(lcfast.NB)) for m in metadata]
    )
    return dict(
        A=A,
        B=B,
        F=flux,
        X=channels,
        t0=clock[:, 0],
        sec=np.array(sectors),
        clock=clock,
    )


def main():
    signals = pd.read_parquet(paths.SIGNALS)
    if paths.stars.LARGE:
        todo = pd.read_parquet(paths.READ)
    for tic in signals.tic.unique():
        if paths.stars.LARGE:
            evidence = large_evidence(tic, todo[todo.tic == tic])
        else:
            F, X, t0, sec = search_star.download(int(tic))
            model = pl.load_net(f"data/models/final_{1 - int(tic % 2)}.pt")
            A, B = pl.clean(*pl.ab_net(model, F, X), F)
            evidence = dict(A=A, B=B, F=F, X=X, t0=t0, sec=sec)
        np.savez(f"{paths.WORK}out/ab_{tic}.npz", **evidence)


if __name__ == "__main__":
    main()
