# The browser demo

A static page that replays plays the pipeline tracked, from above: positions in yards, the
play's read (formation, personnel, coverage, pass rush), the value of the best throw over
time, and the throw's options. Viewing it needs no install, and building it needs no Mac.

**No film is in it.** The page and its data hold only where each player stood, in yards,
and what the play log says. No frames, crops, pixels or video, here or in `public/`.

## Run it

```
cd demo
npm install
npm run dev          # http://localhost:5173
npm test             # the position and pile helpers
npm run build        # typecheck, then a static site in demo/dist
```

The committed data is one made-up sample play (`public/export/plays/sample.json`), so the
page works from a fresh clone. Real plays are exported from a run on the Mac:

```
uv run python scripts/export_demo.py --sample --runs outputs/v14 --plays demo/plays.txt
```

`demo/plays.txt` lists the plays to export. Real exports are gitignored until it is decided
which plays are public; `export_demo.py --sample` alone rewrites the index with the sample
only. When `docs/results/models.json` exists, the exporter copies it in and the page shows
the models' held-out scores.

## Where it can live

`vite.config.ts` builds with relative paths, so `demo/dist` works from any folder:
GitHub Pages, Vercel, or a plain file server. Nothing is hosted yet.

## Files

| File | What it does |
|---|---|
| `src/play.ts` | Pure helpers: positions between exported moments, the stretch of field to draw, piles, the value at a moment |
| `src/field.ts` | Draws the field and the players on a canvas, with names placed so they don't overlap |
| `src/chart.ts` | The play value over time as SVG; click to jump |
| `src/main.ts` | Loads the plays, runs the clock, fills in the read and the results |
| `../scripts/export_demo.py` | Writes `public/export/` from a run's CSV and play log, or the synthetic sample |
