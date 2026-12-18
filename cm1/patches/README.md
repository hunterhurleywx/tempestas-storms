# CM1 source patches

`cm1/build.sh` fetches NCAR CM1 at commit `38ea3449b33e9e8547419ef6959f2df8d1a75c63` (cm1r21.1, MIT licence, see `../LICENSE-CM1`), applies every `NN-*.patch` in this folder in name order with `git apply`, and stops if one does not apply. Each patch file starts with a comment header that says what it changes and why.

The patches add options only. A `namelist.input` that does not use them (every current template) runs exactly as stock CM1 does.

To build with fewer compile jobs: `MAKE_JOBS=2 bash cm1/build.sh build`.

## 01: tunable updraft nudging (`iinit = 12`)

Stock CM1 hard-codes the nudging parameters in `src/init3d.F`. This patch reads them from a new optional namelist group. Leave the group out to get the stock values.

| Variable | Sets (init3d.F) | Default (stock) | Meaning |
|---|---|---|---|
| `wnudge_xoff` | `xc_wnudge = centerx + wnudge_xoff` | 0.0 m | x offset of the centre from the domain centre |
| `wnudge_yoff` | `yc_wnudge = centery + wnudge_yoff` | 0.0 m | y offset of the centre from the domain centre |
| `wnudge_xrad` | `xr_wnudge` | 10000.0 m | x radius |
| `wnudge_yrad` | `yr_wnudge` | 10000.0 m | y radius |
| `wnudge_zc` | `zc_wnudge` | 1500.0 m | height of the centre |
| `wnudge_zrad` | `zr_wnudge` | 1500.0 m | vertical radius |
| `wnudge_alpha` | `alpha_wnudge` | 0.5 1/s | nudging rate (1 / e-folding time) |
| `wnudge_wmax` | `wmax_wnudge` | 10.0 m/s | w nudged towards at the centre (cos² fall-off to the edge) |
| `wnudge_t1` | `t1_wnudge` | 900.0 s | linear ramp-down starts |
| `wnudge_t2` | `t2_wnudge` | 1200.0 s | nudging off |

Example (Coffer & Parker style: 15 km x 2.5 km, centred at 2.5 km, 15 m/s, off at 1200 s):

```
 &tempestas_nudge
 wnudge_xrad = 15000.0,
 wnudge_yrad = 15000.0,
 wnudge_zc   =  2500.0,
 wnudge_zrad =  2500.0,
 wnudge_wmax =    15.0,
 wnudge_t1   =   900.0,
 wnudge_t2   =  1200.0,
 /
```

- Only used when `iinit = 12`. The model stops if a radius is ≤ 0, `alpha` < 0, or not 0 ≤ t1 ≤ t2.
- Offsets are in the coordinates of the model domain. With `imove = 1` the domain is moving.
- CM1 sets `iinit = 0` on every restart, so nudging never resumes after one.
- The values in use are printed in the run log ("iinit=12 updraft nudging (&tempestas_nudge)").

## 02: re-aim the moving domain on a restart

New `&param16` flag `restart_use_nml_move` (default `.false.`).

- `.false.`: stock behaviour. The restart file's `umove`/`vmove` replace the namelist values.
- `.true.`: after the restart is read, the domain moves at the namelist's `umove`/`vmove`. With `imove = 1`, CM1 stores winds relative to the moving domain. Every stored domain-relative velocity is therefore shifted by `du = umove(file) - umove(namelist)` (and `dv` for v), so the ground-relative wind field is unchanged. These are shifted:
  - `ua`, `va` (prognostic winds);
  - `u0`, `v0` only when they came from the restart file (`do_lsnudge`); otherwise `base.F` already built them from the sounding with the namelist speed;
  - `ug`, `vg` (geostrophic profiles);
  - `u1b`, `v1b` (two-part SGS model only);
  - `radbcw/e/s/n` open-boundary phase speeds (`irbc = 4` only), clipped to the same ranges as `bc.F`;
  - time-averaged u/v (eddy recycling only).
- Then `umove`, `umovem1`, `umovem2` (and the v values) are set to the namelist values, so later restart files store the new speed.
- Not changed: w, θ, pressure, moisture, TKE, tendencies, the ground-relative surface fields (`u1`, `v1`, `u10`, `v10`, `ust`, swaths), `domainlocx/y` and parcel positions.
- This is the same conversion CM1 uses internally for `do_adapt_move` (`change_uvmove` in `azimavg.F`). Combining the flag with `do_adapt_move` stops the model.
- The first step after the restart uses the dt stored in the restart file, and `adapt_dt` corrects it from the next step. For a change of a few m/s the Courant number changes very little.
- Caution, stock CM1 (flag off): changing `umove`/`vmove` on a restart gives an inconsistent state. `u0` is built with the namelist value, but `umove` is taken from the file. Keep the values equal unless the flag is on.

Usage: in the restart job's namelist set `irst = 1`, `rstnum = N`, the new `umove`/`vmove` in `&param3`, and add `restart_use_nml_move = .true.,` to `&param16`. The run log prints the old and new speeds and the shift applied.

## Extra output for rendering (no patch needed)

Stock `&param9` flags already cover these:

- **Pressure perturbation:**
  - `output_prspert = 1` writes `prspert` (`prs - prs0`, Pa, scalar points);
  - `output_pipert = 1` writes the Exner-function perturbation `pipert`;
  - `output_prs = 1` writes full pressure `prs`.
- **Horizontal vorticity:** `output_vort = 1` (already on in our templates) writes `xvort`, `yvort` and `zvort` at scalar points. They are computed from ground-relative winds, including surface drag when `bbc = 3`.
  - `scripts/run_storm.sh` currently drops `xvort` and `yvort` in its trim list (`KEEP`). Add `xvort,yvort` there, and `prspert` after turning `output_prspert` on in the template, to keep them.
  - For near-surface only, crop levels when trimming, e.g. `ncks -d zh,0,9`. Each extra 3-D float field adds roughly as much as `zvort` does per frame.
