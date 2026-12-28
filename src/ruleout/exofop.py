"""The file that ExoFOP's bulk upload asks for, with the survivors that nobody else has posted.

ExoFOP only takes candidates that a peer-reviewed journal has published, so the paper's address, the user name in the tag and
the final date stay to be filled in. This script writes a file and sends nothing."""

import pandas as pd

COLUMNS = (
    "target flag disp discovery candname period period_unc epoch epoch_unc depth depth_unc duration duration_unc inc inc_unc "
    "imp imp_unc r_planet r_planet_err ar_star ar_star_err radius radius_unc mass mass_unc temp temp_unc insol insol_unc "
    "dens dens_unc sma sma_unc ecc ecc_unc arg_peri arg_peri_err time_peri time_peri_unc vsa vsa_unc tag group prop_period "
    "paper notes"
).split()
SEARCHES = [("results/ruleout/", "reddwarfs"), ("results/ruleout_large/", "fgkstars")]
OUT = "paper/exofop/params_planet_YYYYMMDD_001.txt"


def rows(folder, group):
    v = pd.read_csv(folder + "verdicts.csv").assign(day=lambda d: d.period_d.round(2))
    f = pd.read_csv(folder + "parameters.csv").assign(day=lambda d: d.period_d.round(2))
    ours = v[(v.verdict == "survivor") & ~v.posted_as_candidate].set_index("tic")
    v, f = ours, f.set_index(["tic", "day"])
    for t in v.index:
        x = f.loc[(t, v.day[t])]
        r = dict.fromkeys(COLUMNS, "")
        r |= dict(target=f"TIC{t}.01", flag="newctoi", disp="PC", discovery="TESS", prop_period="0")
        r |= dict(period=f"{x.period_d:.6f}", period_unc=f"{x.period_err_d:.6f}")
        r |= dict(epoch=f"{x.transit_BJD:.4f}", epoch_unc=f"{x.transit_err_d:.4f}")
        r |= dict(depth=f"{x.depth_ppm:.0f}", depth_unc=f"{x.depth_err_ppm:.0f}")
        r |= dict(duration=f"{x.duration_h:.2f}", duration_unc=f"{x.duration_err_h:.2f}")
        r |= dict(inc=f"{x.inclination_deg:.2f}", inc_unc=f"{x.inclination_err_deg:.2f}")
        r |= dict(imp=f"{x.impact:.2f}", imp_unc=f"{x.impact_err:.2f}")
        r |= dict(r_planet=f"{x.planet_star_radius_ratio:.4f}", r_planet_err=f"{x.ratio_err:.4f}")
        r |= dict(ar_star=f"{x.a_over_star_radius:.2f}")
        r |= dict(
            radius=f"{x.radius_earth:.2f}", radius_unc=f"{(x.radius_err_minus + x.radius_err_plus) / 2:.2f}"
        )
        r |= dict(
            temp=f"{x.temperature_K:.0f}",
            insol=f"{x.insolation_earth:.1f}",
            sma=f"{x.semi_major_axis_au:.4f}",
        )
        r |= dict(tag=f"YYYYMMDD_USERNAME_{group}_00001", paper="PAPER_URL")
        r["notes"] = (
            f"Neural net search of 2-min data, S/N {x.combined_snr:.1f}. FPP {v.fpp_after[t]:.2f} without neighbours "
            f"excluded on the pixels, {v.fpp[t]:.2f} with all"
        )
        assert len(r["notes"]) <= 120
        yield r


if __name__ == "__main__":
    lines = ["|".join(COLUMNS)] + ["|".join(r[c] for c in COLUMNS) for s in SEARCHES for r in rows(*s)]
    open(OUT, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
