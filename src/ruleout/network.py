"""Build the network evidence used by the follow-up checks, one file per star."""

import sys

import paths
import numpy as np, pandas as pd, pipeline as pl, search_star


def large_evidence(tic, rows):
    """Read the FGK input files directly. The rule-out cache is the output of this step."""
    # The survey scripts use top-level imports (notably net9 inside stages).
    sys.path.append(str(paths.ROOT / "src" / "large"))
    import lcfast, requests, stages, torch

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
    f = torch.tensor(np.stack(fluxes))
    # Match the survey's stored mean and half-precision offsets and auxiliary channels.
    F = stages.full(f[:, 0], (f[:, 1:] - f[:, :1]).half())
    X = torch.tensor(np.stack(aux)).half()
    model = stages.network(f"data/models/large_{1 - tic % 2}.pt")
    a, b, scale = stages.ab(model, F, X, False)
    # stages.infer stores the network outputs as float16. star_data then
    # restores physical units in float64 before exporting float32 evidence.
    scale = scale.numpy().astype(float)[:, None, None]
    clock = np.array(
        [np.polyval([m["c3"], m["c2"], m["c1"], m["t0"]], np.arange(lcfast.NB)) for m in metadata]
    )
    return dict(
        A=(a.half().numpy() / scale).astype(np.float32),
        B=(b.half().numpy() / scale**2).astype(np.float32),
        F=F.numpy(),
        X=X.float().numpy(),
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
