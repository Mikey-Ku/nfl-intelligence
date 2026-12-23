<h1 align="center">NFL Intelligence</h1>

<p align="center">
  <strong>All-22 film in, player tracking in yards out: where every player is, how the play moves, and the moment it is won or lost.</strong>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12">
  <img src="https://img.shields.io/badge/built%20on-Apple%20silicon-000000?logo=apple&logoColor=white" alt="Built on Apple silicon">
  <a href="https://github.com/Mikey-Ku/nfl-intelligence/actions/workflows/tests.yml"><img src="https://github.com/Mikey-Ku/nfl-intelligence/actions/workflows/tests.yml/badge.svg?branch=main" alt="tests"></a>
  <img src="https://img.shields.io/badge/license-MIT-blue" alt="MIT">
</p>

<p align="center">
  <img src="docs/media/film.gif" width="960" alt="The film with a ring under each player and his name, beside the same moment drawn top-down in yards with the best throw">
</p>

The NFL tracks every player with chips in their shoulder pads, and that data stays with the
league. This project rebuilds the same picture from the one thing anyone can watch: the
film. It finds the 22 players, maps the painted field to real yards, reads which play it is
off the screen, and redraws the play from above as it happens. On saved screen captures the
full pipeline runs at 13 to 14.5 frames a second on a laptop.

## What you see

<p align="center">
  <img src="docs/media/play.gif" width="820" alt="A pass play top-down with the live panel: the best throw, its expected yards, and the biggest swings">
</p>

Each side wears its team's colours. A number on a dot is a jersey number the film read;
a name came from that number or the on-screen roster. The green line is the best throw right
now, with its expected yards. The panel keeps a running **play value** (the expected yards of
the best throw available), compares it with a typical play from the same spot, and lists the
moments it swung and why.

## Highlights

<table>
  <tr>
    <td align="center"><h3>78 / 78</h3>runs and passes on three games (27 minutes of film) read off the screen and matched to the play-by-play</td>
    <td align="center"><h3>66 / 66</h3>quarterbacks picked out at the snap on every charted play, checked against FTN charting</td>
    <td align="center"><h3>0.89 yd</h3>mean error between a tracked player and the same player clicked by hand: 1,531 positions, five plays, two games (0.78 to 1.02 by play; target: about 1 yd)</td>
  </tr>
  <tr>
    <td align="center"><h3>90%</h3>of those 1,531 hand-labelled positions found (the stock detector, same code: 66% of 1,223 on four of the plays)</td>
    <td align="center"><h3>AUC 0.76</h3>catch model on the league's own tracking data, 3,246 held-out plays (chance: 0.5)</td>
    <td align="center"><h3>13-14.5 fps</h3>full pipeline on saved 3024x1654 captures, three clips of game play (33,927 frames), Apple M5</td>
  </tr>
</table>

Where each number comes from: [docs/SHOWCASE.md](docs/SHOWCASE.md). The tracking, speed and
detector numbers are written by `scripts/tracking_results.py` and `scripts/detector_results.py`
to [docs/results/](docs/results); the models' by `scripts/model_results.py`. The 78 / 78 count of
plays identified and the plays-worked-out row below are in docs/STATUS.md but not yet in a results file.

## How it works

<p align="center">
  <img src="docs/media/pipeline.svg" width="1000" alt="The pipeline: from the film, four lanes (see the players, map the field, read the play, name the players) feed the snap, roles, names and pass value, which go out to the overlay, the top-down view and the tables">
</p>

1. **See the players.** A YOLO detector, fine-tuned on 275 hand-corrected frames of this film, finds them; BoT-SORT follows them through the camera's pans.
2. **Map the field.** A pan/tilt/zoom camera is fitted to the painted yard lines, hash marks and sidelines, so every foot on screen has a position in yards.
3. **Read the play.** On-device OCR reads the play header and roster, which finds the play in the public play-by-play; the painted numbers tie the yards to the real field.
4. **Snap and roles.** The snap is a still formation starting to move. Each player gets a role from where he lines up, corrected by what he does next.
5. **Name the players.** A digit reader trained on this film reads jersey numbers; a look memory knows a named player again on later plays.
6. **Value the play.** Catch and yards models trained on Big Data Bowl tracking score every receiver on every frame.

[docs/REPO_GUIDE.md](docs/REPO_GUIDE.md) walks through the code file by file;
[docs/PRIOR_ART.md](docs/PRIOR_ART.md) compares it with what exists elsewhere.

## How well it works

A working prototype, measured on three games (78 plays, 27 minutes of film), one of them
never seen in training.

| | Games it was built on | A game nothing was trained on |
|---|---|---|
| Plays worked out, of those identified | 43 of 49 | 24 of 29 |
| Quarterback picked out | 42 of 42 | 24 of 24 |
| Passes given a live value | 24 of 24 | 12 of 12 |
| Players named by number, a play | 6.6 | 0.8 |
| Tracked against hand-clicked positions, mean error by play | 0.78 to 1.02 yd | 0.84 yd |

**Against the league's published stats.** The league publishes a few tracking stats per
player per game. `nfl stats-check` measures them on the film and sets them beside the
published ones for the same players in the same games. First the definitions: on the
league's own 2023 tracking, our separation matches the published one (r 0.87, 0.1 yd apart)
and so does time to throw (r 0.88). Then the film: separation shows no lean against the
published numbers (-0.13 yd
on average over five receivers), with three of the five as close as perfect tracking on the
same few plays would usually be; time to the line is 0.15 to 0.5 s off for three runners.
Time to throw is right in one game and a second short in the other, which the check traces
to the film not seeing the ball (below). A small sample, 17 player-games.

### Limits

- **Who is who in a crowd.** 13 identity changes a play against a target of 2. A pile is drawn as one area, and nobody in it is named until he comes out.
- **Dark jerseys.** The number reader has seen mostly light ones, so names barely carry to a new game.
- **The throw.** Without tracking the ball, the moment of the throw is estimated: it ranks quarterbacks by how long they hold the ball but keeps only half the gap between them, and the throw grade is rough.
- **One source.** It reads NFL Pro's sideline view; the end-zone angle and TV broadcasts aren't mapped.

[docs/STATUS.md](docs/STATUS.md) has every number and how to check it;
[docs/WRITEUP.md](docs/WRITEUP.md) is the two-page technical summary.

## Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/), on a Mac with Apple silicon (window capture and the text recognition are macOS only). No API keys or accounts are needed; the tests (`uv run pytest`) run on Linux too, with no film.

```bash
uv sync --all-groups
uv run nfl check                                              # weights, GPU, screen capture
uv run nfl data --season 2026                                 # public play-by-play, once
uv run nfl overlay --window "Chrome" --out outputs/live.csv   # live, over a playing video
uv run nfl run data/clips/play.mp4 --topdown                  # or on a saved clip
```

[docs/USAGE.md](docs/USAGE.md) has every command, what a run writes, and how to train the models.

## Built with

[Ultralytics YOLO11](https://github.com/ultralytics/ultralytics), BoT-SORT, PyTorch on Apple MPS, OpenCV, Apple Vision,
PySide6, Polars, scikit-learn, [NFL Big Data Bowl 2026](https://www.kaggle.com/competitions/nfl-big-data-bowl-2026-prediction)
tracking data, and [nflverse](https://github.com/nflverse) play-by-play and FTN charting.

MIT for the code. The film, the tracking data and the models made from them are outside the
repository and carry their own terms; the eight seconds of film at the top are from NFL Pro,
shown to demonstrate the software.
