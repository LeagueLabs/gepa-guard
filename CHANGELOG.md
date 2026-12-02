# gepa-guard CHANGELOG

---

## 0.1.0

* Added `VetoStats.vetoed_floor_unverifiable` to count unscored floor checks apart from the minibatch ones (PR #13)
* Reported every regressed row of the floor batch, not only the first (PR #12)
* Stopped the run with `ValueError` when the seed has no `valset` score for a protected name (PR #11)
* Recorded no floor case for a check that the seed fails on every row, instead of raising (PR #10)

## 0.1.0rc1

* Treated a protected check left out of a row as not scored, the same as `None`, for gepa 0.1.4 (PR #7)
* Ran CodeQL on each change and signed the release files with sigstore (PR #5)
* Added `measure_scores` and row `ids` to the floor to reuse known scores (PR #4)
* Treated a `None` protected score as not scored, never as a pass, and added `UnscoredCheckError` (PR #3)
* Added `GuardedAcceptance`, which rejects a candidate that loses a protected pass of its parent
* Added `ProtectedFloor` and `FloorConfig` to check fixed protected rows in batches or through an adapter
* Added `VetoStats`, `Regression` and `FloorRegression` to record every decision
* Added the `BaseCriterion` and `Evaluator` protocols and `UnguardedMergeError`
* Required binary protected scores and rejected misspelled or mismatched protected names
* Made the guard and the floor thread-safe
* Published each release from one build, tested on TestPyPI before PyPI
