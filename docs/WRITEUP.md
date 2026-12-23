# Player tracking from All-22 film, checked against the league's published stats

Michael Ku · December 2026 · [repository](https://github.com/Mikey-Ku/nfl-intelligence)

**Summary.** The NFL's player tracking comes from chips in the shoulder pads and is not
public for the current season. This project rebuilds it from the film: it finds the 22
players in NFL Pro's All-22 sideline view, maps the painted field to real yards, reads the
play off the screen, and redraws the play from above, at 13 to 14.5 frames a second on a
laptop (saved captures, full pipeline). On three games (78 runs and passes, one never used in training) it identifies
every play and picks out every quarterback, and on five hand-labelled plays tracked players
sit a mean 0.89 yd from the same players clicked by hand. Measured the way the league
measures it, separation comes off the film with no lean against the league's published numbers;
the moment of the throw is where the film is blind.

## 1. The pipeline

<p align="center"><img src="media/pipeline.svg" width="760" alt="The pipeline"></p>

- **Players.** A YOLO11 detector, fine-tuned on 275 hand-corrected frames of this film,
  finds players (80.5% → 91.1% found on 55 held-out frames, and boxes on officials from
  53 to 4; `docs/results/detector.json`). BoT-SORT follows them through the camera's pans.
- **The field.** The sideline camera is modelled as a level pan/tilt/zoom camera and fitted
  to the painted yard lines, hash marks and sideline border, so every foot on screen has a
  position in yards. The painted numbers and their arrows tie those yards to the real
  field.
- **The play.** On-device text recognition reads NFL Pro's play header and on-field
  roster. That finds the play's row in the public play-by-play and FTN charting: the line
  of scrimmage, down and distance, personnel, who was targeted.
- **Tracking in yards.** Players are matched frame to frame on the field, not in the
  image, with a Hungarian assignment that prices going unmatched. A small classifier fitted
  at each snap on the lined-up players' kits says which team every later box shows, so an
  identity never jumps to an opponent in a block.
- **Snap, roles, names.** The snap is a still formation starting to move. Roles come from
  where each player lines up, corrected by what he does next. A digit reader trained on
  this film reads jersey numbers, and a look embedding knows a named player again.
- **Value.** Catch and yards models trained on Big Data Bowl 2026 tracking (the league's
  own chip data, 2023 season) score every receiver on every frame: the play value is the
  best throw available, compared with a typical play from the same spot.

## 2. How well it works

Every number is checked against something outside the pipeline: official charting, hand
labels, league tracking, or the league's published stats.

| | result | checked against |
|---|---|---|
| Plays identified from the screen | 78 of 78 | play-by-play |
| Quarterback picked out at the snap | 66 of 66 | FTN charting |
| Position error, five plays (one from the unseen game) | 0.89 yd (0.78-1.02); 0.37 yd around a steady foot-point offset | 1,531 hand-clicked positions |
| Players found | 89.7%, 4 false of 1,377 placed | the same |
| Far sideline placed by the mapping | within 0.1 yd on all three games | the painted border |
| Identity on an opponent's box | 0.3 player-seconds a play (was 17.3) | the kit classifier, 66 plays |
| Catch model | AUC 0.76; throws to its option 1 / 2 / 3+ gained 12.0 / 9.4 / 5.8 yd | held-out weeks 15-18 |
| Quarterback from the formation alone | 71%, 96% with charting | 2,572 BDB snaps, 0.4 yd noise |

**Against the league's published stats.** The league publishes a few tracking stats per player
per game. `nfl stats-check` measures four of them on the film and sets them beside the published
ones for the same player in the
same game. Two questions come first. *Is our number their number?* The same arithmetic run
on BDB tracking matches the league's 2023 weekly figures for separation (r 0.87 over 966
player-weeks, 0.11 yd apart) and time to throw (r 0.88, 0.19 s), and only roughly for
cushion (r 0.64): the league measures to "the defender lined up against him", which is not always
the nearest. *How far can a few plays stray?* The film holds one to eight plays of a player;
the published number is the whole game. Sampling k plays from BDB player-games on perfect tracking
gives a band: 2.1 yd for one play of separation, 1.2 for three.

| on film, 17 player-games with a published number | film − published | inside the band |
|---|---|---|
| Separation, 5 receivers | −0.13 yd on average | 3 of 5 |
| Time to the line, 3 runners | 0.15 to 0.5 s off | no band (BDB has no runs) |
| Time to throw, 4 quarterbacks | right in one game (2.71 vs 2.73 s), ~1 s short in the other | 2 of 4 |

## 3. What was hard, and what it taught

- **A metric can be blind to the error that matters.** Hand labels were scored through the
  run's own field mapping, so when the mapping was a tenth too narrow across the field the
  labels agreed with it. Checking where the mapping put the painted sideline showed it 0.7 to
  3.0 yd inside the real one: the hash marks were followed at their centres but spaced as
  their inner ends are (6.17 against 6.83 yd), and two rows mid-field do not hold a field 53
  yards wide. The sideline is now a constraint on the camera, and lands within 0.1 yd.
- **Take a bad number apart before fixing it.** The identity count (28 changes a play) mixed
  three causes: the hand labels trading players in a crowd, the image tracker's box sliding
  onto an opponent in a block, and an assignment that preferred any match to none. The kit
  classifier and a price on going unmatched fixed the last two; a pile is now drawn as one
  area with nobody in it named, rather than claiming identities the film can't show.
- **Profile before optimising.** The detector was not the slow part: OpenCV's area resize
  of a 4K frame cost 40 ms. A block-average-then-linear resize with the same geometry took
  the pipeline of the time from 10 to 18 frames a second (timed during development, not
  saved).
- **Check claims on frames.** Two early results were wrong (a coasting track made the
  target look like the best throw; the huddle breaking was read as the snap). Both were
  caught by looking, and since then nothing is written down until it is checked.

## 4. Limits and next steps

- **The throw.** The film can't see the ball, so the release is worked back from where the
  target was when it arrived. On BDB tracking with 0.4 yd of noise that estimate is within
  0.3 s on 66% of 2,444 passes and orders quarterbacks correctly (r 0.78), but keeps only
  48% of the gap between a quick and a slow one. The quarterback's own motion is the
  obvious next signal, but BDB cannot test it: its passer's track ends at the throw, and his
  set (feet stopping after the drop) comes before the release on only 44% of 14,105 passes. Tracking that runs past the throw
  is needed to test it.
- **Real tracking under real film.** The Kaggle NFL Helmet Assignment set pairs sideline
  film with the chip positions for the same plays. Running the pipeline there would replace
  hand labels with the league's own positions, and its tracking runs past the throw, so it
  would test a better throw moment too. This is the next step.
- **Identity among teammates in a pile** (13 changes a play among the 86% of positions
  named, against a target of 2) and **dark jerseys**, which the number reader has rarely
  seen, are the main open problems in the tracking itself.

*Code: Python 3.12, ~12,300 lines, tested in GitHub Actions on macOS and Ubuntu. Ultralytics YOLO11, BoT-SORT, PyTorch on
Apple MPS, OpenCV, Apple Vision, Polars, scikit-learn; NFL Big Data Bowl 2026 tracking and
nflverse play-by-play, FTN charting and the league's published player stats. Film and models stay outside the repository.*
