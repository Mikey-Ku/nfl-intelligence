# NFL Intelligence: what it does, how, and how well

A computer-vision pipeline that watches NFL All-22 film as it plays on screen and turns
it into the kind of live analysis the league shows from its sensor data: every player on a
top-down field in real yards, who is who, the formation, the coverage read, and a running
"play value" with a plus/minus for the pass the quarterback could throw right now.

Built solo from 2026-09-25; as of 2026-12-12 about 12,300 lines of Python. The test count is in
[REPO_GUIDE.md](REPO_GUIDE.md) and the CI badge on the README.
Public repository `Mikey-Ku/nfl-intelligence` (MIT).

## The one-minute version

Film is the only input at run time. Pointed at the NFL Pro player, the pipeline:

1. **Finds the players** with a YOLO11 detector fine-tuned on 275 hand-corrected frames and keeps identities with
   BoT-SORT, which compensates for the camera's pans.
2. **Maps the field.** It finds the painted yard lines and hash marks, fits a level
   pan/tilt/zoom camera to them, and follows that camera frame to frame. Every foot on
   screen becomes a point in yards.
3. **Reads the screen.** Apple's on-device text recognition reads NFL Pro's play header
   ("Q4 08:21 / 2ND & 7 / GB ON ATL 15") and the on-field roster beside the video. The
   header identifies the play's row in the public play-by-play; the roster gives personnel
   groupings and names.
4. **Anchors the yards to the real field** by laying the field flat through the camera
   model and reading the big painted numbers, whose arrows point at the nearer goal line.
5. **Tracks in yards**, finds the snap (a still formation starting to move), and names roles
   from where everyone stands: quarterback, receivers, linemen, rushers, coverage.
6. **Scores every receiver, every frame**, with models trained on the NFL's own tracking
   data (Big Data Bowl 2026): the chance a throw to him is caught and the yards if it is.
   The play value is the best throw available; the plus/minus compares it with a typical
   play from the same stretch of field at the same moment after the snap.

```
screen ─► YOLO ─► BoT-SORT ─► jersey split ─► field mapping ─► yards ─► snap ─► roles ─► value ─► panel
   │
   └─► OCR: play header ─► play-by-play row ─► real yard line, down, distance, personnel, result
```

## What the numbers say

Everything below is measured, and the note says where it came from.

**On film, stock detector** (two games, about 17 minutes, 45 runs and passes; `nfl plays-check` against
FTN's official charting, 2026 week 3):

| | |
|---|---|
| Plays identified in the play-by-play from the screen | every run and pass |
| Field anchored to real yard lines from the painted numbers | 36 of 40 (the rest from the formation) |
| Quarterback picked out | 39 of 42 |
| Passes given a live value | 22 of 24 |
| Backs in the backfield, within one of the charting | 39 of 40 (exact 15) |
| Defenders in the box, within one | 36 of 42 (exact 16) |
| Pass rushers, within one | 21 of 24 (exact 6) |
| Shotgun vs under centre, from the formation alone | 26 of 40 |
| Throughput on a 3024x1654 capture, Apple M5 | about 17 frames a second in that version's run logs (not saved to a results file); the current pipeline: 13.3 to 14.5 on the three clips of game play, [results/tracking.json](results/tracking.json) |

**On film, three games** (the two above and a night game no model was trained on; 78 runs
and passes, 27 minutes; the detector fine-tuned on 275 hand-corrected frames, passed with
`--weights`; `nfl plays-check` on `outputs/v13`, 2026-11-12, the field mapped at its true width and identities held by kit):

| | games it was built on | third game |
|---|---|---|
| Plays identified in the play-by-play from the screen | 49 of 49 | 29 of 29 |
| Quarterback picked out | 42 of 42 | 24 of 24 |
| Passes given a live value | 24 of 24 | 12 of 12 |
| Backs in the backfield, within one | 42 of 42 (exact 37) | 24 of 24 (exact 18) |
| Defenders in the box, within one | 42 of 42 (exact 28) | 21 of 24 (exact 8) |
| Pass rushers, within one | 24 of 24 (exact 14) | 10 of 12 (exact 5) |

Over all three, 58 of 66 plays were anchored from the painted numbers and the other 8 from
the direction the drive had already shown. Players found by the detector on 55 held-out
frames: 80.5% stock, 91.1% fine-tuned ([results/detector.json](results/detector.json), written by
`scripts/detector_results.py`). The play counts above are also in
[results/tracking.json](results/tracking.json) (`scripts/tracking_results.py`), except the plays
identified, which are not saved yet.

**Against positions labelled by hand** (`nfl truth`, then `nfl eval` on `outputs/v14`; five
plays of 14 frames each, four from Panthers at Browns and one from the unseen night game;
every row but the last two is in [results/tracking.json](results/tracking.json), with precision
and MOTA, multi-object tracking accuracy, 0.78 to 0.91 by play):

| | |
|---|---|
| Position error, mean of the five plays | 0.89 yd (0.78 to 1.02) |
| The same with the steady foot-point offset removed | 0.37 yd (0.34 to 0.40) |
| Where the mapping puts the far sideline's inner edge | within 0.1 yd on all three clips (0.7 to 3.0 yd inside before 2026-11-12) |
| Labelled player positions found | 89.7% of 1,531; the stock detector with the same code found 66.3% of 1,223 on the four plays it was run on |
| Placed players that were not players | 4 of 1,377 |
| Identity changes a play, counted against the labels | 13 (7 to 18) among the 86% of positions named, players in a pile being shown as one area and not named; 22 naming every box, 28 before; the target is 2, and the labels trade players in a crowd themselves |
| Player-seconds a play that an identity sat on a man of the other team | 0.3 over all 66 plays (`kits` in the play logs); 17.3 with the old matching |

Five plays are a small sample. Position held on every one, the unseen game included.
Identity holds between the teams and not among teammates in a pile.

**Against the league's published stats** (`nfl stats-check` on `outputs/v14`, 2026-12-06; the
league's published per-player numbers from nflverse; details in [STATUS.md](STATUS.md#against-the-leagues-published-stats-2026-12-06)):

| | |
|---|---|
| Our separation on the league's own 2023 tracking, against the published weekly numbers | r 0.87, 0.11 yd apart on average, 966 player-weeks |
| Our time to throw, the same way | r 0.88, 0.19 s apart, 452 player-weeks |
| Separation on film against the published number, same player, same game | no lean (-0.13 yd on average over 5 receivers, 9 plays); 3 of 5 as close as perfect tracking would usually be on so few plays |
| Time to the line on film against the published number | 2.44 / 3.17 / 2.60 s against 2.59 / 2.66 / 2.99 for three runners |
| Time to throw on film against the published number | right in one game (2.71 vs 2.73 s), a second short in the other |
| The film's throw timing on BDB tracking | orders quarterbacks (r 0.78) but keeps 48% of the gap between them |

**The models** (Big Data Bowl tracking, trained on 2023 weeks 1-14 and tested on weeks 15-18;
`nfl value-train`, `nfl coverage-train`; every number with its baseline and sample in
[results/models.json](results/models.json), written by `scripts/model_results.py`):

| Model | Measure | Result | Baseline | Held-out plays |
|---|---|---|---|---|
| catch | AUC | 0.758 | 0.5, a coin flip | 3,246 |
| catch | log loss | 0.53 | 0.621, always the average catch rate, 68.7% | 3,246 |
| catch | Brier score | 0.176 | 0.215, always the average catch rate | 3,246 |
| yards on a catch | mean absolute error, yd | 4.17 | 6.83, always the median gain | 2,231 |
| man or zone | accuracy, at the snap | 69.5% | 57.2%, always zone | 3,195 |
| coverage shell | accuracy, at the snap | 44.6% | 36.4%, always the most common shell | 3,195 |
| man or zone | accuracy, 2 s after the snap | 76.8% | 58.3%, always zone | 2,652 |
| coverage shell | accuracy, 2 s after the snap | 59.1% | 35.7%, always the most common shell | 2,652 |
| catch and yards | yards gained, threw to option 1 | 12.0 | 8.2, every held-out throw | 765 |
| catch and yards | yards gained, threw to option 2 | 9.4 | 8.2, every held-out throw | 806 |
| catch and yards | yards gained, threw to option 3+ | 5.8 | 8.2, every held-out throw | 1,675 |
| catch | calibration, worst of five bins | off by 3.1 points | 0, perfect | 3,246 |

The always-zone baseline moves with the moment: 57.2% at the snap, 58.3% at 2 s, because
only the 2,652 plays still going at 2 s count there. "Option 1" is the receiver the models
gave the most expected yards at the moment of the throw; the quarterbacks threw there on 765
of the 3,246 held-out passes and gained 12.0 yd a throw, against 5.8 when they threw to a
third option or worse. That is a link, not proof the model knows better: some of it is the
quarterback seeing the same open man.

**Role assignment** (`nfl roles-check`, 2,572 Big Data Bowl pass plays with no linemen in
the data and 0.4 yd of noise, a hard version of film): quarterback picked out 71% from the
formation alone and 96% with the play's charting; route runners named receivers 92% / 98%;
coverage named coverage 94% / 95%.

**Field mapping:** on the sideline angle the fitted grid sits on the paint on 70-100% of
frames with 0.03-0.08 yd residual against the lines used. Two different plays gave the same
camera (about 49 yd up, 23 degrees of tilt), which is good evidence the fit is physical.

## What was hard

- **The field has no sensors.** Positions had to come from paint. The yard-line family is
  found by vanishing point, numbered so equal steps in number are equal steps on the field,
  and checked against the hash marks, whose dashes must land on whole yards.
- **The detector loses people.** Linemen in a pile, a corner pressed on his receiver, the
  quarterback behind the line. Three things made it survivable: tracking in yards with a
  Hungarian assignment instead of trusting the image tracker's identities; a player hidden
  behind another rides with him until they part; a player lost and found again gets his
  role and name back by where he reappears.
- **Telling who is who with no labels.** Side of the ball first, jersey colour second,
  charted hints (shotgun, hash) when the play is known, and corrections from what players
  do after the snap. Marked against 2,572 real snaps, not eyeballed.
- **Speed.** Profiling showed the slow part wasn't the model: OpenCV's area resizes of a 4K
  grab cost 40 ms a frame. A block-average-then-linear resize with the same geometry took
  the pipeline of the time from 10 to 18 fps and moved the mapping by a median of 0.03 yd
  (timed during development, not saved; the pipeline has since grown and runs at 13.3 to
  14.5 fps, [results/tracking.json](results/tracking.json)).
- **Being honest about the snap and the value.** Two early results were wrong (a coasting
  track made the target look like the best throw; the huddle breaking was taken for the
  snap). Both were caught by looking at frames. Since then every claim is checked by eye or
  against charting before it is written down.

## What it doesn't do yet

- **The throw grade is experimental.** The play-by-play says who was thrown to and how
  deep; that picks out the target on about a third of passes. The moment of the throw,
  worked back from depth and a flight time fitted to 3,351 real throws, is within 0.6 s of
  the truth only 69% of the time. Without tracking the ball it won't get better, so a grade
  is marked firm only when the target's rank holds half a second either side, and few are.
- **The end-zone angle** isn't mapped (the long lens defeats the camera model); the panel
  replays the sideline read in step with it instead.
- **Officials** are told apart from players by sight only with the fine-tuned detector
  (passed with `--weights`); the stock default goes by count and position.
- **Values above 20 expected yards** on 4 of 22 passes are plausible (a receiver deep and
  open) but unverified.
- **The fine-tuned detector** has been tested only on frames from the two games it was trained
  on; the third game is the check of how far it carries.

## Demo videos

`scripts/make_showcase.py` builds two cuts of six plays from the two games
(`outputs/showcase/`, never committed):

- `sideline.mp4`: the film with the grid, names and lines, the top-down view and the panel.
  It contains NFL film, so it is for showing in person, not for posting.
- `topdown.mp4`: the top-down view and the panel only, no film in it. This is the one that
  can go on a website.

## Data and licences

Film comes from NFL Pro at run time and never enters the repository. Models are trained
on the Big Data Bowl 2026 tracking data (Kaggle, competition terms) and labelled with
nflverse play-by-play and FTN charting (public). None of that is committed either.
