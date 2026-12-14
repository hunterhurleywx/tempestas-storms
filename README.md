# tempestas-storms

Batch CM1 storm simulations for **Tempestas** (a Minecraft severe-weather mod), run on GitHub Actions.

Each storm is an idealized [CM1](https://github.com/NCAR/CM1) run (NCAR, MIT license). It is started from a
real-case RAP sounding taken from the Chase Archive at the case location and hour, and triggered by updraft
nudging (Naylor & Gilmore 2012).

The grid is 1 km horizontal and 500 m vertical, 120 × 120 × 18 km, with Morrison microphysics. Each run covers
3 h with output every 60 s, in a domain that moves with the storm.

- `cases/`: CM1 `input_sounding` files, exported by the Tempestas atmosphere core.
- `queues/`: batch lists, one line per storm: `name umove vmove nx ny template irandp`.
- `cm1/`: build script, the patched CM1 Makefile, and namelist templates.
- `scripts/run_storm.sh`: runs one storm. It stops early if no storm has formed 30 min in (max w < 10 m/s),
  renders a preview, and trims the output to the fields the mod uses.

Run: **Actions → storms → Run workflow**. Each storm's results arrive as an artifact `storm-<name>`, kept for 14 days.
