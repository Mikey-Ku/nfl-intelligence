# Project status

Last updated 2026-12-06. "Measured" means a number checked against charting, tracking data
or by eye on frames; "by eye" means no ground truth exists yet. [SHOWCASE.md](SHOWCASE.md)
says where each number comes from; [USAGE.md](USAGE.md#how-to-know-it-is-working) says how
to see each of these for yourself on a run.

## Capabilities

| Capability | Status | Measured | How to check |
|---|---|---|---|
| Player detection and tracking | Working; fine-tuned detector available | 13.3 to 14.5 fps on 3024x1654 captures with full analysis (`docs/results/tracking.json`); 0.72-0.98 yd and 84-94% found on five labelled plays from two games; 0.89 yd on the wider field; identity 7-18 counted changes a play on those five among the 86% of positions it names (see Hand-labelled truth) | `nfl run --shots`, the panel's tracking line |
| Team split by jersey colour | Working before the snap; after it the tracker goes by the kits | right about two boxes in three after the snap on dark jerseys with big white numbers | overlay colours |
| Which team a box shows (kits) | Working | taught each play by the line-up; players' identities sit on a box in the other side's kit for 0.3 player-seconds a play over 66 plays (17 with the old matching) | `kits` in the play log |
| Piles shown as one area | Working | after the snap, four or more from both teams packed within two yards are one outline and a head count, with nobody in it named; 9% of player positions over 66 plays | white outline on `--shots` frames, shaded circle on `--topdown` |
| Field mapping, sideline angle | Working, day and night, across the whole width | 70-100% of frames; the far sideline lands within 0.1 yd of where it is and the near one within 0.4 (they were 0.7-3.0 yd inside); the hash marks and the sidelines are each left 0.2-0.35 yd off by the one camera that fits both | `--shots` shows the fitted grid on the paint |
| Field mapping, end-zone angle | Not mapped | long lens defeats the camera model | panel says "read from the sideline view" |
| Play identified from the screen | Working, both NFL Pro layouts | every run and pass on all three games (49 and 29) | `play: ...` line while running; `matched` in the play log |
| Anchoring to real yard lines | Working | 36 of 40 from the numbers, rest from the formation | `line of scrimmage ... settled by` line; `anchored_by` in the play log |
| Snap detection | Working | 0.0-0.2 s late on 4 plays by eye, then corrected | `snap` in the play log; `--topdown` video |
| Roles from the formation | Working | QB 39 of 42 on film; 71% / 96% on 2,572 BDB snaps | `nfl plays-check`, `nfl roles-check` |
| Pass value and plus/minus | Working | catch AUC 0.758 on 3,246 held-out plays; yards on a catch off by 4.17 yd (always the median: 6.83); 22 of 24 passes valued | `nfl value-train`; [results/models.json](results/models.json) |
| Coverage read (man/zone, shell) | Working, rough | man or zone 69.5% at the snap (always zone 57.2%, 3,195 plays), 76.8% at 2 s (always zone 58.3%, 2,652 plays) | `nfl coverage-train`; [results/models.json](results/models.json) |
| Names from jersey numbers | Working on light jerseys | 3.4 of 22 a play, 36 of 36 right; dark jerseys hardly read | `numbers` in the play log |
| Names from looks | Working, by eye only | +0.8 a play at ~85% | `looks` in the play log; `game-table` `known_by` |
| Throw grade | Experimental | throw moment within 0.6 s only 69% of the time | marked firm only when the rank holds |
| Against the league's published stats | Working, small sample | separation leans -0.13 yd against the published numbers over 5 receiver-games, 3 of them as close as perfect tracking would be on as few plays; time to the line 0.15 to 0.52 s off for 3 runners; time to throw right for one game, a second short for the other (see below) | `nfl stats-check` |
| Game table | Working | 621 player-plays over 42 plays on the test game | `nfl game-table` |
| Detector fine-tuning | Done once, on 275 corrected frames | players found 80.5% → 91.1% on 55 held-out frames (`docs/results/detector.json`); see below | `nfl prelabel`, `nfl boxes`, `nfl train` |
| Officials and the bench | Officials dropped by sight with the fine-tuned detector, by count and position with the stock one, and given no box or team either way; the bench kept out by the border measured in yards | boxes on an official 53 → 4 on the held-out frames; a side is never more than eleven, on the panel or in boxes: after the snap a man nobody has named is boxed only while his side is short of eleven, so the official on the sideline is not; with a play read the panel shows a block for each side in place of the counts | |

## Role assignment in detail

`nfl roles-check` marks roles against Big Data Bowl tracking, which has no linemen at all (a
hard version of linemen lost in a pile), with 0.4 yd of noise added:

| 2,572 pass plays, 2023 weeks 1-3 | formation alone | with the play's charting |
|---|---|---|
| quarterback picked out | 71% | 96% |
| route runners named receivers | 92% | 98% |
| coverage men named coverage | 94% | 95% |

The charting (shotgun or under centre, which hash the ball is on) comes with the matched
play. Without it, and with no linemen to show where the ball is, the quarterback is often
confused with the back beside him; on film the linemen that are found close most of that gap.

## The fine-tuned detector

`nfl train` on 275 hand-corrected frames (5,565 player boxes, 294 referee boxes) from the
three clips, 220 to train and 55 held out, on 2026-11-10. The weights are in
`runs/detect/nfl/weights/best.pt` and are passed with `--weights`; the default is still the
stock `yolo11s.pt`, which is what a fresh clone has.

| 55 held-out frames | stock | fine-tuned |
|---|---|---|
| players found | 80.5% | 91.1% |
| kept boxes that are players | 75.7% | 88.8% |
| boxes on an official | 53 | 4 |

| the three clips, same code, against the charting | stock | fine-tuned |
|---|---|---|
| quarterback named | 39 of 42 | 40 of 42 |
| passes given a value | 22 of 24 | 23 of 24 |
| throw found | 8 of 24 | 16 of 24 |
| backs in the backfield, exact | 15 of 40 | 30 of 41 |
| defenders in the box, exact | 16 of 42 | 21 of 42 |
| pass rushers, exact (within one) | 6 (21) of 24 | 11 (23) of 24 |
| players named by number | 213 | 228 |
| track identities used (fewer is steadier) | 3,691 | 2,663 |

The held-out frames and the clips are from the same two games the detector trained on, so a
new game will show less. The third game is the test of that.

## The third game

Jaguars at Ravens, Week 9: a Thursday night game in Baltimore, the home team in purple, ten
minutes of film from the first drive (`data/clips/live-06.mp4`, captured 2026-11-10). None
of it was in the detector's training frames or the number reader's crops.

Two things broke on the first run, and both are fixed:

- NFL Pro had redesigned its player since September. The header is now one line on the
  video's top edge ("2ND & 6 BAL 17") that no longer says who has the ball, and the
  on-field list lost its title. No play could be identified. `playinfo` and `personnel` now
  read both layouts; the offense comes from the list or from the play-by-play row.
- Under the lights the yard lines are light green, as colourful as the turf, and the line
  finder only took white. The mapping locked on 3 plays. `register` now tries white lines
  first and light-green ones when that gives no lock, so the three older clips score what
  they did before.

After the fixes, with the fine-tuned detector and the steadier identities described below,
against the charting:

| | games it was built on | third game |
|---|---|---|
| runs and passes worked out, of those identified | 43 of 49 | 24 of 29 |
| quarterback named | 42 of 42 | 24 of 24 |
| passes given a value | 24 of 24 | 12 of 12 |
| throw found | 15 of 24 | 7 of 12 |
| backs in the backfield, exact (within one) | 37 (42) of 42 | 18 (24) of 24 |
| defenders in the box, exact (within one) | 28 (42) of 42 | 8 (21) of 24 |
| pass rushers, exact (within one) | 14 (24) of 24 | 5 (10) of 12 |
| players named by number, a play | 6.6 | 0.8 |

What carries over: reading the screen, the mapping, the snap, the quarterback, the value.
What does not yet: exact counts in the box and of rushers, and names. The number reader has
seen almost no purple or teal-trimmed shirts, and the look memory is trained per game and
was not trained on this one. (These are from `outputs/v13`, with the identity work of 2026-11-12 described below. On
`outputs/v12`, before it, the throw was found on 13 of 24 and 5 of 12, the box was exact on
23 of 42, and pass rushers were exact on 16 of 24: that last one went down by two.) Of the five plays not worked out, two are snaps from the
1-yard line, where half the players are lost in the pile, and two are cut off by the ends
of the clip.

## Hand-labelled truth

Five plays so far, four from the Panthers at Browns game the detector was trained on and one
from the Jaguars at Ravens night game it never saw: 14 frames each, from a second before the
snap to six after, every player's feet clicked with `nfl truth` and scored with `nfl eval`
against the same run (`outputs/v14`).

| play | position error | around the steady offset | players found | identity changes, among the positions named |
|---|---|---|---|---|
| Panthers 2nd and 15, a pass (`live-02` shot 3) | 1.02 yd | 0.38 yd | 91.7% | 10 (87% named) |
| Panthers 1st and 10, a run (`live-02` shot 5) | 0.93 yd | 0.41 yd | 83.8% | 16 (71%) |
| Panthers 1st and 10, a pass (`live-04` shot 22) | 0.89 yd | 0.35 yd | 91.8% | 18 (97%) |
| Browns 3rd and 2, a run (`live-04` shot 48) | 0.78 yd | 0.34 yd | 93.8% | 7 (75%) |
| Ravens 1st and 10, a run, the unseen game (`live-06` shot 22) | 0.84 yd | 0.36 yd | 87.3% | 15 (98%) |
| all five | 0.89 yd | 0.37 yd | 89.7% of 1,531 | 13 a play (86% named); 22 with every box named, 28 before 2026-11-12 |
| the brief's target | about 1 yd | | | at most 2 |

Position meets the target on all five, and the play from the unseen game sits in the middle
of the others. What this measures is the tracked player against the same player clicked by
hand, both put through the run's own field mapping; an error in the mapping itself does not
show in it. That is how the mapping came to be a tenth too narrow across the field without
this table saying so (see Known limits). With the field at its true width the same errors
in the picture are more yards: these five read 0.72 to 0.98 before, 0.82 together. Most of
the error is one steady offset of 0.71 to 0.92 yd across the field:
the run places a player at the bottom of his box and the labeller clicks a little higher, the
same on every player and every frame. Of 1,377 players the run placed on these frames, 4 were
not players. The stock detector finds 58.9% of the players on the first play.

Identity is the miss. The first play scored 61 changes at first, and looking into it found
the field tracker, whose number the names and roles hang on, less steady than the image
tracker under it: a second, unconfirmed box on a player started a ghost beside him, and the
two traded his detections. A detection now stays with the player who had its image track,
an unconfirmed box starts a player only well clear of everyone, and a second track started
on a man takes over his number. That took the first play from 61 to 21 and lifted the
charting checks on all four clips (backs in the backfield exact 30 to 36 of 42, the box
within one 36 to 41 of 42). Corners, safeties and wide receivers now keep one number through
a pass play. The second play, labelled afterwards, is a run where everyone closes on the
ball, and there the field tracker does no better than the image tracker under it: 43. Some
of the count is the labels, since at half-second steps two linemen crossing are hard to
number by hand, but most of it is the pile.

The second play also showed a play anchored the wrong way round: the Browns marked as the
offense on a Panthers snap from their own 40. The painted arrows were not read there and a
painted 50 was not being used, so the direction was left to a guess from the formation. A 50
and one other number now settle it, and once the paint has settled which way a team is going
in a quarter a later play is not anchored the other way. Three of 66 plays had been the
wrong way round; now every play found in the play-by-play goes the way of its drive. (One
play the play-by-play does not have still disagrees with its neighbours.)

Identity missed the target on all five, passes and runs alike (22 to 42 changes against a
target of 2 on `outputs/v12`), so the first play, the one the fixes were worked out on, was
the low end and not the norm.

### Identity, taken apart (2026-11-12)

The count mixes three things, and telling them apart is what moved it.

**The labels.** `nfl truth` numbers each frame by pairing the clicks with the nearest
positions on the frame before, half a second earlier, and the labeller corrects what he
sees. In a pile that pairing trades players. Checked against the kits (below), on 16 of the
changes still counted the label itself has moved to a man of the other team, or the scoring
has paired it with his box. So some of the count is not the tracker's, and with these labels
it cannot reach 2.

**The picture tracker's box.** When two players lock up, the image tracker's box slides
from one to the other and keeps its number, and the yard-space tracker followed the number.
Strips of one slot's box, frame after frame, show a Panthers lineman's slot on a Browns
player from three seconds in to the whistle, on one unbroken image track. It happens to
receivers and defensive backs in tight coverage as well as linemen.

**The matching.** Leaving a known player without a box cost more than any match at all, so
the assignment matched as many as it could: a player whose box went missing took his
neighbour's, and the neighbour was pushed off an unbroken track onto a third box.

What says which man a box shows is his kit, and the jersey split could not be asked: it
votes per image track, and after the snap it is right about two boxes in three on a team in
dark jerseys with large white numbers. The line-up can teach it instead. Before the snap
the teams stand on opposite sides of the ball, so each box is a labelled picture of one
kit: helmet, jersey and pants. A small classifier fitted on the last 2.5 seconds of those
(`kits.py`) reads every later box. On a player who stays clear of the pile it agrees with
his side on practically every frame, and where it disagrees for a stretch the strips show
the other team's man in the box.

Two changes in `fieldtrack.py`: going without a box for a frame has a price of 3.5 yards,
and a player is not put on a box in the other side's kit while anything else will do. A
third in `roles.py` came out of the first two: a twelfth slot standing among the eleven is
the tracker's second slot on one of them, and it now goes before a man in plain sight (it
had cost one play its quarterback).

| | before (`outputs/v12`) | after (`outputs/v13`) |
|---|---|---|
| player-seconds a play on a box in the other side's kit, five labelled plays replayed | 12.7 | 0.0 |
| the same from the play logs of all 66 plays (the old matching run again with the kit reader watching, `outputs/v13-old`) | 17.3 (15% of the time a kit was read) | 0.33 (0.3%) |
| identity changes counted on the five labelled plays | 138 | 112 |
| of those, the tracker's slot on a man of the other team (in the replay) | 11 | 0 |
| throw found, of 36 passes | 18 | 22 |
| passes given a value | 35 | 36 |
| backs in the backfield, exact, of 66 | 53 | 55 |
| defenders in the box, exact (within one), of 66 | 31 (62) | 36 (63) |
| pass rushers, exact (within one), of 36 | 21 (33) | 19 (34) |
| position error and players found on the five | 0.89 yd, 89.7% | the same |

What is left in the count is players of one team trading places in the pile, which the
kits cannot see, and the labels. Telling those two apart needs jersey numbers read inside
the play or labels made with the identities checked by eye; neither is done.

### Piles as an area (2026-11-12)

In a pile nobody needs to be told which body is which, only where the pile is, until the
players get up. So after the snap, four or more players from both teams,
each within two yards of the next and the group not going anywhere fast, are a pile
(`fieldtrack.find_piles`). A player counted in one for a quarter of a second loses his box
and his name: the pile is one white outline on the film and one shaded circle with a head
count on the top-down view, with a small mark in his side's colour for each man in it. A
quarter of a second after he is clear he has his box and name back. The quarterback is
always himself. The tracker's own guess runs on underneath, so the rush, the value and the
play logs are exactly what they were (`outputs/v14` and `outputs/v13` have identical logs),
and the guess is still in the CSV's `slot` beside the new `pile` column.

`nfl eval` counts a player in a pile as found and not as named, and says what share it
named. On the five labelled plays the run names 86% of the positions it finds and changes
its mind 66 times among those, 13 a play, where naming every box it was 112. That is not
the tracker getting better: it is the run no longer claiming what it cannot know. Over all
66 plays 9% of player positions are in a pile. The two passes with clean pockets hardly
change (97% and 98% named, 18 and 15 changes); what is left there is pairs of blocker and
rusher, which are not piles, and the labels.

Five plays are a small sample, four of them from one game and one from the unseen game.

### Identity through piles, without labels (2026-12-12)

The labels can't say whether a player comes out of a pile as himself, because in a crowd they
trade players too. `nfl pile-check` (`pile_check.py`) tries two checks that need no labels, on
all 66 plays of `outputs/v14`: 756 times a player went into a pile and came out again, seen
clear on both sides. Results in `docs/results/pile_check.json`.

**Speed.** A player who comes out somewhere he could not have run to has changed men. 10 of the
753 exits that could be measured (1.3%) need more than 11 yd/s over a quarter of a second,
against 0.06% of the 152,174 quarter-seconds away from piles; going in to coming out, none do.
That is about 20 times the background, but it is a floor: teammates who trade places in a pile are next to
each other, and a swap between neighbours needs no burst.

**Numbers on the film.** The number read in the seconds before a player goes in, against the
one read as he comes out. The same comparison on two stretches of one player with no pile
anywhere near gives the reader's own disagreement. The run's names can't be used for this: a
slot's name is voted over the whole play, so it cannot change at a pile.

| window each side | numbers read on both sides, of 756 | differ across a pile | differ with no pile | p (one-sided Fisher) |
|---|---|---|---|---|
| 1 s, read as `jersey.assign` reads | 9 | 2 (22%) | 1 of 12 (8%) | 0.39 |
| 1 s, strongest number on any sure frame | 30 | 13 (43%) | 6 of 31 (19%) | 0.04 |
| 2 s, as `assign` reads | 12 | 2 (17%) | 1 of 13 (8%) | 0.47 |
| 2 s, any sure frame | 40 | 19 (48%) | 7 of 40 (18%) | 0.004 |
| 3 s, any sure frame | 45 | 22 (49%) | 22 of 58 (38%) | 0.18 |

What it says, and doesn't:
- Where a number can be read on both sides, it disagrees across a pile much more often than
  with no pile, at 1 and 2 s. At 3 s the no-pile stretches disagree with themselves 38% of the
  time and the difference is gone. So swaps between teammates in a pile look common, not
  rare. That is consistent with the 13 changes a play the labelled plays still count.
- The check sees only 1.6% of passages at the reader's own bar and 4 to 6% at the looser one,
  so it can size the problem roughly but can't measure a fix: halving the swaps would move 19
  of 40 to about 10, and the next run's 40 would be different passages.
- Most of the loose-level disagreement is linemen (12 of 22 at 2 s, against 7 of 18 for
  everyone else). The no-pile stretches are not split by role, and linemen are the hardest
  numbers to read, so how much of that is the reader is not known.
- 66 plays, three clips, two games.

Before re-pairing players at the pile exit (#28, step 2), it needs a yardstick that sees
most exits: identities at pile exits checked by eye on a few plays, or a number reader that
reads far more of them (#29, dark jerseys, is part of that).

## Against the league's published stats (2026-12-06)

The league publishes a handful of tracking stats per player per game, and nflverse carries them:
a targeted receiver's **cushion** (his defender's distance at the snap) and **separation**
(his nearest defender's distance when the ball arrives), a quarterback's **time to throw**,
a ball carrier's **time to the line of scrimmage**. `nfl stats-check` measures the same four
on the film and sets each player's number beside the published one for the same game. Two things have
to be settled first, and the command does both.

**Is our number their number?** The same arithmetic on Big Data Bowl 2023 tracking, which is
the league's own chip positions, against the published 2023 weekly numbers, for every player-week
where the set holds at least 70% of his targets or attempts:

| | player-weeks | r | ours - published | typical gap |
|---|---|---|---|---|
| separation, nearest defender when the ball arrives | 966 | 0.87 | -0.11 yd | 0.29 yd |
| time to throw | 452 | 0.88 | -0.19 s | 0.20 s |
| cushion, nearest coverage player at the snap | 1,040 | 0.64 | -0.60 yd | 0.98 yd |

Separation and time to throw are the same stat. Cushion is only roughly: the league measures to
"the defender he is lined up against", which the nearest man is not always, and no reading
of that tried (nearest downfield, nearest in his lane, weighted to the side) did better than
r 0.65.

**How far can a few plays stray?** The film has one to eight plays of a player in a game;
the published number is the whole game. Drawing k plays from each player-game in the same BDB set,
on perfect tracking, says how far a k-play average lands from the whole game's: for
separation the 80% band is 2.1 yd for one play, 1.5 for two, 1.2 for three. A film number
inside its band is as close as perfect tracking would usually be.

**On film** (`outputs/v14`, both games, 29 plays measured; the league lists a player only past a
minimum of plays, so 17 of the 35 player-games on film have a number to compare):

| | player-games | plays | film - published, on average | inside the 80% band |
|---|---|---|---|---|
| separation | 5 | 9 | -0.13 yd | 3 of 5 |
| cushion | 5 | 9 | -1.15 yd | 4 of 5 |
| time to the line | 3 | 6 | -0.01 s (-0.40 to +0.52) | no band: the BDB set has no runs |
| time to throw | 4 | 21 | -0.60 s | 2 of 4 |

Time to throw is right for both quarterbacks in the night game (2.71 s against the published 2.73,
2.31 against 2.65) and a second short for both in Panthers at Browns (2.10 against 3.09,
2.12 against 3.17). Two reasons, both measured. The film can't see the ball, so the release
is worked back from where the target was when it arrived, and where he was at the ball's
depth for a while the moment that fits a typical hold is taken. Run on BDB tracking with
0.4 yd of noise, that estimate is within 0.3 s on 66% of 2,444 passes and orders
quarterbacks right (r 0.78 over 97 quarterback-games), but it keeps only 48% of how much
longer one quarterback holds the ball than another: a slow game reads as an ordinary one.
And the passes the film found a throw on are not a fair draw: Watson's average 0.3 air yards,
against 5.9 over his game, so they are mostly screens, which are quick.

The sample is small: 17 player-games. What it shows is that the definitions are the league's
where they can be checked, that separation and time to the line come off the film at about
the published values with no lean either way (a single receiver's number still strays by a yard or
two on one to three plays, mostly as it would on perfect tracking), and where the film is blind (the
moment of the throw).

## Where it stands, in one paragraph

Measured on three games, 78 runs and passes, 27 minutes of film. Reading the screen, pinning the field
and reading the formation are solid, and they held on a game the models had never seen once
two things that game exposed were fixed. The number that matters most, how far each tracked
player is from the same player clicked by hand, has been measured on five plays from two games: 0.7 to
1.0 yard on every one, most of it a steady offset, and the same on the game no model had
seen. The field mapping under both was a tenth too narrow until 2026-11-12; it now puts
the sidelines within 0.4 yd of where they are. Identity was taken apart the same day: a
player's identity no longer follows a box onto a man of the other team (17 player-seconds a
play of that, now 0.3), and a pile is shown as one area with nobody in it named. The count
against the labels went from 28 a play to 13 among the 86% of positions the run names, part
of which is the labels. Teammates trading places in a pile are not solved, only no longer
claimed. So this is a
working prototype whose position claim holds on a small sample and whose identity claim
holds between the teams and not within one.

## The bar for a first release: closed 2026-11-11

The brief's own success criteria, plus the detector:

1. **Truth on hand-labelled plays.** The bar was 20 plays; it was closed at five. Target
   from the brief: about 1 yard mean error, at most 2 identity swaps a play. The first is
   met on all five, with too little spread between plays for fifteen more to move it. The
   second is met on none: 7 to 18 a play among the positions named after the work of
   2026-11-12, and the labels themselves trade players in a crowd, so this count will not
   show 2 whatever the tracker does.
2. **Detector fine-tuned.** Done 2026-11-10 on 275 corrected frames; the numbers are
   above.
3. **A third game.** Done 2026-11-11: a night game, dark home jerseys, another stadium.
   What broke and the numbers are above.

The README carries the result as tiles: 0.89 yd on five labelled plays, and the identity
count beside it. The word "prototype" stays, because the identity target is not met.
Measuring is finished; what would lift the project from here is in the next section.

## After that

- Identity among teammates in the pile: linemen of one side trading places. The kits settle
  which team a box shows and nothing more, so this needs the jersey numbers and looks used
  inside a play. It also needs a better test than the five labelled plays, whose own
  numbering trades players there: a few plays with every identity checked by eye, or the
  count of numbers read on a slot that disagree with each other.
- Crop-level "readable" labels for dark jerseys (a few hundred crops) so the number reader
  learns them; today it names almost only light shirts.
- Ground truth for the looks, so the 85% stops being an eye estimate.
- Roster fallback: done 2026-12-12. With NFL Pro's on-field list off screen, a number read
  off a shirt is named from the two teams' active rosters for the week (nflverse). Against
  the 292 names the three runs gave by number from the list (counted play by play), the
  roster gives the same man for 284;
  the other 8 are a name the list's OCR misread ("IIl" for a "III", now fixed) and a
  two-way player the roster lists on offense only, who is then left unnamed on defense.
- The end-zone angle, if ever: the long lens defeats the camera model and the sideline
  read already covers it.

What it will not become: chip-grade tracking (10 Hz at a tenth of a yard) or a ball
tracker. The throw grade stays rough for that reason.

## Known limits

- **The mapping was a tenth too narrow, and is now within 0.4 yd.** Until 2026-11-12 the
  camera was fitted to the yard lines and the two rows of hash marks alone, and the far
  sideline's inner edge landed 0.7 yd (`live-02`), 1.1 yd (`live-06`) and 3.0 yd (`live-04`)
  inside where it is. Two causes. The rows followed are the hash marks' centres, and they
  were taken to be 6.17 yd apart; that is the gap between the marks' inner ends, and the
  centres of two-foot marks painted outward from there are 6.83 yd apart. And two rows in
  the middle of the field do not hold the width of a field 53 yards across: with the
  spacing corrected, the sideline still landed anywhere from 0.8 yd outside to 2.1 yd
  inside. So the border's inner edge is now a constraint on the camera, the camera's
  position is solved again the first time a sideline shows, and that position is carried to
  later shots (it is one camera, bolted down). The far sideline now lands within 0.1 yd on
  all three clips and the near one within 0.4. What is left: one level camera over a flat
  field cannot put the hash marks and the sidelines both exactly right, and each is left
  0.2 to 0.35 yd off. A crowned field would do that; it has not been looked into.
- **The box widths were set on the narrow field.** Who counts as in the box (8.3 yd either
  side of the ball on the line, 5.0 behind it) is the old 7.5 and 4.5 scaled by 6.83/6.17.
  That one factor brought the box count back to what it was (within one on 62 of 66, from
  60); it was not searched for.
- **Linemen in a pile** come out as a few boxes, so heavy formations read roughly (a
  goal-line run charted with seven in the box read eight).
- **Dark jerseys** are hardly read by the number reader yet; the labelled training set was
  almost all light shirts.
- **The end-zone angle** is not mapped; the sideline read is replayed over it instead.
- **Run plays** get roles and a formation but no value: the models score passes.
- **The throw grade** cannot get better than the throw moment, and without tracking the ball
  that is within 0.6 s only 69% of the time. The moment also keeps only half of how much
  longer one quarterback holds the ball than another (`nfl stats-check`), so a time to throw
  from film orders quarterbacks and understates the gap between them. The quarterback's own
  motion can't be tested as a fix on the Big Data Bowl set: its passer's track ends at the
  throw, and his set (feet back under 1.5 yd/s after the drop) comes before the release on
  only 44% of 14,105 passes, 0.5 s before it at the median. That needs tracking that runs
  past the throw, such as the Kaggle Helmet Assignment set.
- **Officials** are recognised by sight only with the fine-tuned detector; the stock one
  keeps them out of the eleven by count and position.
- **Values above 20 expected yards** on 4 of 22 passes are plausible but unverified.
- Without the play-by-play file, or on the end-zone angle, the panel says what is missing
  instead of guessing.
