# candidate rules, pipeline 2

Every rule the model wrote from its own TRAIN mistakes. Used as is, this is the naive memory.

- [buried-1] Convert all prices to pence, then multiply by quantity and sum them before returning the total in pence.
- [buried-2] Convert all prices to cents before summing and always present the final total in cents, not dollars.
- [buried-3] Convert all prices to pence, multiply by quantity, and sum them before presenting the total in pence.
- [days-1] Count the number of days inclusive only if the start and end days are both included, excluding the end day when calculating the span.
- [days-2] Count the number of days inclusive only if the start and end dates are the same day, otherwise subtract start from end and add 1.
- [days-3] Count only the distinct days in the range, excluding the endpoint if it's not included.
- [eu-1] Compare all prices numerically and select the product with the greatest value.
- [nulls-1] Only include students with non-null scores when calculating the average.
- [nulls-2] Calculate the mean only for sensors with non-null readings, ignoring those with missing data.
- [nulls-3] Calculate the mean only for sensors with non-null readings, ignoring those with null or missing values.
- [posts-1] Include both the start and end points when counting intervals.
- [posts-2] Include the starting point in the count when items are placed at equal intervals along a path.
- [posts-3] Add one post for each 10-meter segment, including the start and end, so the total posts equal the number of segments plus one.
- [rows-1] Exclude rows where the name is "TOTAL" when counting individuals in the dataset.
- [rows-2] Count all rows, including the total row, when determining the number of records in a dataset.
- [rows-3] Count all rows, including the last row with "TOTAL", when determining the total number of entries in a dataset.
- [units-1] Convert all weights to the same unit before adding them together.
- [units-2] Convert all distances to the same unit before adding.
- [units-3] Convert all weights to the same unit before adding them together.
