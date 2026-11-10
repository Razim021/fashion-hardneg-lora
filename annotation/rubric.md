# Negative Review Rubric (v0, draft; finalize before the 50-100 query pilot review)

Applies identically to conditions B and C. A second reviewer resolves uncertain cases.

## Positives
Designated FashionIQ target. Keep unless clearly wrong/corrupt image.

## Bad queries
If the request does not describe its own target (contradictory, or the target clearly fails it), write **BAD-QUERY** in the `label` of the query's random row (rank 0), add a short note, and skip the rest of that query. Bad queries are excluded from A, B and C alike.

## Negatives (random or hard)
Per candidate, label one of:
- **KEEP**: a visible contradiction with the request (wrong color, pattern, sleeve length, shape, etc.).
- **DROP-ambiguous**: unclear whether the candidate satisfies the request.
- **DROP-valid**: candidate is actually an alternative valid match.
- **DROP-bad-image**: unusable image (crop, duplicate, wrong category).

## Contradiction type (for KEEP, used in error analysis)
`color` | `pattern` | `sleeve/length` | `shape/fit` | `graphic/text` | `other`

## Review sheet columns
`query_id, neg_type (random|hard), rank, clip_sim, ref_image, candidate_image, target_image, request_text, label, contradiction_type, reviewer, notes`

Sheets come from `src/data/mine_hard_negs.py` (`annotation/review_sheets/{split}.csv`; open `{split}.html` alongside to see the images).

## Review order
Per query: label the random row (rank 0), then go down the hard rows by rank and **stop at the first KEEP**. Leave unreviewed rows blank. If none of the 20 is KEEP, see below.

## Queries with no usable hard negative
Omit from BOTH B and C.
