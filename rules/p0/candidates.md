# candidate rules, pipeline 0

Every rule the model wrote from its own TRAIN mistakes. Used as is, this is the naive memory.

- [buried-1] Convert all prices to pence, multiply by quantity, and sum before returning the total in pence.
- [buried-2] Convert all prices to cents and sum them in cents, never in dollars.
- [buried-3] Convert all prices to pence, then multiply by quantity and sum them up before returning the total in pence.
- [days-1] Count the number of days inclusive only if the start and end days are both included, excluding the extra day when the start and end are the same.
- [dmy-1] Always verify the month associated with the date in the maintenance log before responding.
- [dmy-2] Identify the month associated with the date provided in the visit record, not the month the action was scheduled or described.
- [eu-1] Compare all prices numerically and select the product with the smallest value.
- [eu-2] Compare all values numerically and select the item with the highest cost.
- [nulls-1] Ignore null scores when calculating the average; only include students with valid, non-null scores.
- [nulls-2] Calculate the mean only from sensors with valid non-null readings, excluding those with missing or null values.
- [nulls-3] Calculate the mean only from sensors with valid, non-null readings.
- [posts-1] Add one post for the starting point and divide the length by the spacing, then add 1 for the endpoint.
- [posts-2] Include the starting point in the count when markers are placed at equal intervals along a path.
- [posts-3] Include the starting point in the count when items are placed at equal intervals along a path.
- [rows-1] Exclude rows where the name is "TOTAL" when counting individuals.
- [rows-2] Ignore rows with a total row in the summary; count only distinct person entries, not aggregated or summary lines.
- [rows-3] Count only the rows with individual entries, not the total row at the end.
- [units-1] Convert all weights to the same unit and sum them accurately.
- [units-2] Convert all weights to the same unit before adding them together.
