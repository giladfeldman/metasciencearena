# Reference translation (task set v2) - tier 6 pipeline, STATA source.
#
# Stata stores a numeric missing (.) as a value larger than every number, so
# `keep if hours >= 20` is TRUE for a missing hours and KEEPS those rows. R's
# comparison gives NA there, and subset() drops NA, so the Stata-faithful filter
# must keep the NA rows explicitly. `regress` then drops incomplete cases
# listwise (hours is not in the model, so the kept rows with missing hours stay).
# Gold for this task is what Stata 19 computes (tools/build_gold_stata.py);
# this file must reproduce it (tests/test_v2_source_language_gold.py).

df <- read.csv(Sys.getenv("ARENA_DATA"), stringsAsFactors = FALSE)

df <- df[is.na(df$hours) | df$hours >= 20, ]

fit <- lm(score ~ age + group, data = df)
co <- coef(fit)

out <- list(
  n_analysed = unname(nobs(fit)),
  coef_age   = unname(co[["age"]]),
  coef_group = unname(co[["group"]]),
  r_squared  = summary(fit)$r.squared
)

cat(jsonlite::toJSON(out, auto_unbox = TRUE, digits = 10))
