# candidate rules, pipeline 1

Every rule the model wrote from its own TRAIN mistakes. Used as is, this is the naive memory.

- [buried-1] Convert all prices to pence, then multiply by quantity and sum them up.
- [buried-2] Convert all prices to cents and sum them accordingly, then present the total in cents only.
- [buried-3] Convert all prices to pence and multiply by quantity, then sum all items before finalizing the total.
- [dmy-1] Check the date format and interpret the month correctly, not just the numerical value.
- [dmy-2] Always identify the month associated with the date provided in the entry, not the date of the action.
- [eu-1] Compare all values numerically and select the item with the highest cost, regardless of format or presentation.
- [eu-2] Compare all values numerically and select the item with the greatest numerical price.
- [nulls-1] Average score should only include students with non-null scores; exclude those with missing values.
- [nulls-2] Calculate the mean only from sensors with valid non-null readings, ignoring those with missing or null values.
- [nulls-3] Average score should exclude null values and only include students with valid, non-null scores.
- [posts-1] Include both the starting and ending points when counting items placed at intervals along a path.
- [posts-2] Include the starting point in the count when markers are placed at intervals along a path.
- [posts-3] Include the starting point in the count when items are placed at equal intervals along a path.
- [rows-1] Count only the rows with individual entries, not the total row at the end.
- [rows-2] Ignore rows where the name is "TOTAL" when counting person records.
- [rows-3] Count only the rows with individual entries, not the total row at the end of the dataset.
- [units-1] Convert all weights to the same unit before adding them together.
- [units-2] Convert all distances to the same unit before adding them together.
- [units-3] Convert all weights to the same unit before adding them together.
