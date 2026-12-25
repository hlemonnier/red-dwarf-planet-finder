"""Final sorting of the signals without an official number. The reasons in EYE were given on the one-page dossiers."""

import numpy as np, pandas as pd

EYE = {
    205998850: "irregular deep dips",
    95112238: "eclipsing pair, 1.35 d",
    356641568: "eclipsing pair",
    360912453: "follows the rotation of the star",
    77838231: "jumps in the light curve, bright neighbour",
    95436655: "eclipsing pair, 0.13 d",
    264615805: "eclipsing pair, short period",
    179413673: "follows the rotation of the star",
    363516247: "residue of the rotation of the star",
    442647820: "residue of the rotation of the star",
    435255286: "period of the TESS orbit, dips at the start of the orbits",
    266958963: "eclipsing pair",
    344769778: "eclipsing pair",
    433977629: "eclipsing pair",
    124199788: "eclipsing pair",
    303682623: "V-shaped, 2.4% deep",
    51736040: "V-shaped, 7% deep",
    147757433: "V-shaped, 5% deep",
    350021134: "V-shaped, 4% deep",
    161687211: "3% deep: brown dwarf, giant planet or star",
}


def table():
    f = pd.read_parquet("data/fin.parquet")
    f = f[f.grp.isin(["new", "new+nasa"])]
    c = pd.read_parquet("data/conf_new.parquet")
    f = f.merge(c.drop_duplicates(["tic", "P"]), on=["tic", "P"], how="left")
    f["eye"] = f.tic.map(EYE).fillna("")
    r = f.new_dep / f.in_dep
    ok = (f.new_p < 0.05) & (f.new_S > 2.5) & r.between(0.35, 2.8)
    no = ~ok & (f.exp_S > 4) & (f.new_sec > 0)
    f["tier"] = np.where(
        f.eye != "",
        "rejected by eye",
        np.where(
            ok,
            "A: seen again in new data",
            np.where(
                no,
                "C: not seen again",
                np.where(f.score >= 8, "B: strong, no useful new data", "C: weak, no useful new data"),
            ),
        ),
    )
    return f


if __name__ == "__main__":
    f = table()
    print(pd.crosstab(f.tier, f.grp))
    f.to_parquet("data/tiers.parquet")
    k = f[f.tier.str[:1].isin(["A", "B"])].copy()
    k["use"] = k.tier.str.startswith("A")
    k.to_parquet("data/tofit.parquet")
    print(
        k[["tic", "P", "grp", "tier", "score", "new_S", "exp_S", "new_p", "rpn", "T14", "Tmax"]]
        .sort_values(["tier", "grp", "score"])
        .round(3)
        .to_string(index=False)
    )
