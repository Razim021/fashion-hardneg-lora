# Negative Review Rubric (v0, draft; finalize before the 50-100 query pilot review)

Applies identically to conditions B and C. A second reviewer resolves uncertain cases.

## Positives
Designated FashionIQ target. Keep unless clearly wrong/corrupt image.

## Negatives (random or hard)
Per candidate, label one of:
- **KEEP**: a visible contradiction with the request (wrong color, pattern, sleeve length, shape, etc.).
- **DROP-ambiguous**: unclear whether the candidate satisfies the request.
- **DROP-valid**: candidate is actually an alternative valid match.
- **DROP-bad-image**: unusable image (crop, duplicate, wrong category).

## Contradiction type (for KEEP, used in error analysis)
`color` | `pattern` | `sleeve/length` | `shape/fit` | `graphic/text` | `other`

## Review sheet columns
`query_id, ref_image, candidate_image, neg_type (random|hard), request_text, label, contradiction_type, reviewer, notes`

## Queries with no usable hard negative
Omit from BOTH B and C.
