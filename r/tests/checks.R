# Checks of the R side. They run with R CMD check, or with Rscript once the package is installed.
library(statcrash)
.send <- statcrash:::.send
.back <- statcrash:::.back
said <- function(code) tryCatch({ force(code); "" }, error = function(e) conditionMessage(e))
set.seed(1)
k <- 24
wards <- data.frame(
  ward = rep(seq_len(k), each = 8L),
  day = rep(as.Date("2020-01-15") + 31 * 0:7, k),
  arm = factor(rep(sample(rep(c("usual", "new"), k / 2)), each = 8), levels = c("usual", "new")),
  size = factor(sample(c("small", "middle", "large"), 8 * k, TRUE), levels = c("small", "middle", "large"), ordered = TRUE),
  note = sample(c("a", NA), 8 * k, TRUE)
)
wards$y <- 10 + rep(rnorm(k), each = 8) + rnorm(8 * k)
wards$well <- wards$y > 10

# What goes to Python and comes back is the same table.
back <- .back(.send(wards), wards)
stopifnot(identical(back$arm, wards$arm), identical(back$size, wards$size), identical(back$day, wards$day), identical(back$note, wards$note),
          identical(back$well, wards$well), all.equal(back$y, wards$y), all(back$ward == wards$ward))

# p-values are read from tests and models, and never guessed.
near <- function(a, b) stopifnot(isTRUE(all.equal(as.numeric(a), as.numeric(b))))
fit <- lm(y ~ arm + day, wards)
near(p_value(t.test(y ~ arm, wards)), t.test(y ~ arm, wards)$p.value)
near(p_value(fit, "arm", wards), summary(fit)$coefficients["armnew", 4])
near(p_value(anova(lm(y ~ day, wards), fit), "arm", wards), anova(lm(y ~ day, wards), fit)[2, "Pr(>F)"])
near(p_value(aov(y ~ arm + size, wards), "size", wards), summary(aov(y ~ arm + size, wards))[[1]][2, "Pr(>F)"])
near(p_value(glm(well ~ arm + day, binomial, wards), "arm", wards), summary(glm(well ~ arm + day, binomial, wards))$coefficients["armnew", 4])
stopifnot(grepl("several p-values", said(p_value(lm(y ~ size, wards), "size", wards))), grepl("no p-value", said(p_value("text"))))

# A whole analysis: rows treated as separate evidence give false alarms, ward means do not.
rows <- function(d) lm(y ~ arm, data = d)
means <- function(d) { stopifnot(is.factor(d$arm), inherits(d$day, "Date")); t.test(y ~ arm, data = aggregate(y ~ ward + arm, d, mean)) }
r <- check_analysis(list(rows = rows, means = means), wards, "arm", "ward", outcome = "y", runs = 600, sensitivity = FALSE)
print(r)
stopifnot(r$results[[1]]$status != "sound", r$results[[2]]$status == "sound", identical(r$sound, "means"))

# The same seed gives the same answer, however many processes are used, also when the analysis uses random numbers itself.
shuffled <- function(d) { s <- replicate(19, abs(diff(tapply(sample(d$y), d$arm, mean)))); mean(c(s, 0) >= abs(diff(tapply(d$y, d$arm, mean))) - 1e-12) + 0.01 }
before <- .Random.seed
one <- check_analysis(shuffled, wards, "arm", "ward", outcome = "y", runs = 100, sensitivity = FALSE, workers = 1)
two <- check_analysis(shuffled, wards, "arm", "ward", outcome = "y", runs = 100, sensitivity = FALSE, workers = 2)
stopifnot(identical(one$results[[1]]$rate, two$results[[1]]$rate), identical(before, .Random.seed))

# Dates, yes/no results and many tables.
late <- function(d) t.test(y ~ late, data = transform(d, late = day > as.Date("2020-05-01")))
trend <- check_analysis(late, wards, "day", outcome = "y", runs = 100, sensitivity = FALSE)
well <- check_analysis(function(d) fisher.test(d$arm, d$well), wards, "arm", "ward", outcome = "well", runs = 100, sensitivity = FALSE)
stopifnot(well$plant$kind == "flip")
sites <- do.call(rbind, lapply(c("north", "south", "east"), function(s) transform(wards, site = s, y = sample(y))))
many <- check_analysis(means, sites, "arm", "ward", by = "site", outcome = "y", runs = 60, sensitivity = FALSE)
apart <- check_analysis(means, split(sites, sites$site), "arm", "ward", outcome = "y", runs = 60, sensitivity = FALSE)
stopifnot(nrow(tables(many)) == 3, setequal(tables(many)$table, c("north", "south", "east")), nrow(tables(apart)) == 3)

# Mistakes are explained.
stopifnot(grepl("no column called", said(check_analysis(rows, wards, "drug", "ward"))),
          grepl("object 'nothing' not found", said(check_analysis(function(d) nothing, wards, "arm", "ward", outcome = "y"))))

# Mixed models, when the packages are there.
if (requireNamespace("lmerTest", quietly = TRUE)) {
  plain <- function(d) lme4::lmer(y ~ arm + (1 | ward), data = d)
  tested <- function(d) lmerTest::lmer(y ~ arm + (1 | ward), data = d)
  compared <- function(d) anova(lme4::lmer(y ~ 1 + (1 | ward), d, REML = FALSE), lme4::lmer(y ~ arm + (1 | ward), d, REML = FALSE))
  near(p_value(tested(wards), "arm", wards), summary(tested(wards))$coefficients["armnew", "Pr(>|t|)"])
  near(p_value(compared(wards), "arm", wards), compared(wards)[2, "Pr(>Chisq)"])
  stopifnot(grepl("lme4 gives none", said(p_value(plain(wards), "arm", wards))))
  mixed <- check_analysis(tested, wards, "arm", "ward", outcome = "y", runs = 200, sensitivity = FALSE)
  print(mixed)
  stopifnot(mixed$results[[1]]$status != "false alarms", mixed$results[[1]]$tally$failed == 0)
}
if (requireNamespace("nlme", quietly = TRUE)) {
  fit <- nlme::lme(y ~ arm, random = ~ 1 | ward, data = wards)
  near(p_value(fit, "arm", wards), summary(fit)$tTable["armnew", "p-value"])
}

# Intervals.
fit <- lm(y ~ arm + day, wards)
near(interval(t.test(y ~ arm, wards))[2:3], t.test(y ~ arm, wards)$conf.int)
near(interval(fit, "arm", wards)[2:3], confint(fit)["armnew", ])
near(interval(confint(fit), "arm", wards)[2:3], confint(fit)["armnew", ])
near(interval(glm(well ~ arm, binomial, wards), "arm", wards)[2:3], confint.default(glm(well ~ arm, binomial, wards))["armnew", ])
near(interval(data.frame(term = c("(Intercept)", "armnew"), estimate = 1:2, conf.low = 0:1, conf.high = 2:3), "arm", wards), c(2, 1, 3))
near(interval(c(3, 1, 4)), c(3, 1, 4)); near(interval(c(1, 3, 4)), c(3, 1, 4)); near(interval(c(4, 1))[2:3], c(1, 4)); near(interval(c(NA, 1, 4))[2:3], c(1, 4))
stopifnot(grepl("several intervals", said(interval(lm(y ~ size, wards), "size", wards))), grepl("no interval", said(interval("text"))),
          grepl("level = 0.9", said(interval(t.test(y ~ arm, wards, conf.level = 0.9)))),
          grepl("conf.int = TRUE", said(interval(wilcox.test(y ~ arm, wards, exact = FALSE)))))
ends <- check_interval(list(rows = function(d) t.test(y ~ arm, d), means = function(d) t.test(y ~ arm, aggregate(y ~ ward + arm, d, mean))),
                       wards, "arm", "ward", outcome = "y", runs = 1000)
print(ends)
stopifnot(ends$results[[1]]$status == "misses", identical(unlist(ends$sound), "means"), ends$results[[1]]$meaning$measure == "difference")
near(unlist(ends$results[[2]]$reported)[2:3], t.test(y ~ arm, aggregate(y ~ ward + arm, wards, mean))$conf.int)

# A quoted statistic.
ice <- read.csv(system.file("extdata", "sea_ice.csv", package = "statcrash"))
picked <- check_claim("Arctic sea ice is up more than 30% since 2012", ice, "extent")
print(picked)
stopifnot(picked$number == "right", picked$start_year == "decides", !picked$ok)
page <- file.path(tempdir(), "claim.html")
picked$save(page)
page <- paste(readLines(page, encoding = "UTF-8"), collapse = "\n")
stopifnot(grepl("<svg", page, fixed = TRUE), grepl("2012: 3.57", page, fixed = TRUE), grepl("A FAIR WAY TO SAY IT", page, fixed = TRUE))
states <- read.csv(system.file("extdata", "state_income.csv", package = "statcrash"))
maine <- check_claim("Household income in Maine is up 42% since 2015", states, by = "state")
stopifnot(maine$number == "right", maine$group$answer == "no", maine$group$n == 51, maine$group$rank == 1)
wide <- reshape(states[states$year >= 2005, ], idvar = "year", timevar = "state", direction = "wide")
names(wide) <- sub("income.", "", names(wide), fixed = TRUE)
wide <- check_claim("Income in Maine is up 42% since 2015", wide, by = "columns")
stopifnot(wide$number == "right", wide$group$n == 51, wide$group$rank == 1)
same <- check_claim("up more than 30% since 2012", setNames(ice$extent, ice$year))
stopifnot(identical(same$to_dict()$chance, picked$to_dict()$chance))
yearly <- check_claim("fell between 1880 and 1900", Nile)
near(unlist(yearly$values), c(window(Nile, 1880, 1880), window(Nile, 1900, 1900)))
air <- check_claim("up between July 1950 and July 1960", AirPassengers)
near(unlist(air$values), c(170, 622))
stopifnot(air$number == "right", inherits(try(check_claim("it is up", ice), silent = TRUE), "try-error"))

deaths <- read.csv(system.file("extdata", "nz_road_deaths.csv", package = "statcrash"))
story <- check_article(
  list(
    "Road deaths rose by 15% in 2026",
    "Road deaths are up 15% since 2025",
    list(claim = "Over 60% of crashes involved speed", data = NULL, why = "needs another table")
  ),
  deaths,
  source = list(name = "Ministry of Transport", provisional = c(2025, 2026)),
  title = "NZ road deaths"
)
print(story)
stopifnot(
  story$rows[[1]]$verdict == "supported, not unusual",
  story$rows[[2]]$verdict == "supported, but misleading",
  story$rows[[3]]$verdict == "not checkable",
  grepl("2025 and 2026", story$rows[[1]]$warnings[[1]])
)
one_claim <- check_article("Road deaths rose by 15% in 2026", deaths)
stopifnot(length(one_claim$rows) == 1, one_claim$rows[[1]]$verdict == "supported, not unusual")
saved <- file.path(tempdir(), "story.json")
story$save(saved)
stopifnot(file.exists(saved), grepl("NZ road deaths", paste(readLines(saved, encoding = "UTF-8"), collapse = "\n")))

# A single test.
good <- crash_test(function(x, y) wilcox.test(x, y, exact = FALSE), "two-sample", sims = 3000, witness = FALSE, name = "wilcox.test")
print(good)
bad <- crash_test(function(x, y) t.test(x, y)$p.value / 3, "two-sample", sims = 3000, witness = FALSE)
stopifnot(good$ok, !bad$ok)
cat("all checks of the R side passed\n")
