# The analysis is an R function, and the work is done in Python by the code in inst/python. This file connects the two.

.sc <- new.env()

.onLoad <- function(libname, pkgname) {
  reticulate::py_require(c("numpy", "pandas"), python_version = ">=3.10") # fetched by reticulate unless you chose a Python yourself
}

.statcrash <- function() {
  if (is.null(.sc$py)) {
    for (m in c("numpy", "pandas")) if (!reticulate::py_module_available(m)) {
      stop("the Python that reticulate uses (", reticulate::py_config()$python, ") has no ", m, ". Install it with ",
           'reticulate::py_install("', m, '"), or start R again without choosing a Python yourself', call. = FALSE)
    }
    .sc$py <- reticulate::import_from_path("statcrash", system.file("python", package = "statcrash", mustWork = TRUE))
    .sc$random <- reticulate::import("numpy")$random
  }
  .sc$py
}

# The one p-value that answers the question. When several could be meant it stops, because a wrong guess would go unnoticed.
p_value <- function(result, about = NULL, data = NULL) {
  if (is.numeric(result) && length(result) == 1) return(as.numeric(result))
  if (inherits(result, "htest")) return(as.numeric(result$p.value))
  table <- if (is.matrix(result) || is.data.frame(result)) result else {
    s <- tryCatch(summary(result), error = function(e) NULL)
    if (is.list(s) && !is.null(s$tTable)) s$tTable else if (is.list(s) && is.matrix(s$coefficients)) s$coefficients
    else if (is.list(s) && length(s) && is.data.frame(s[[1]])) s[[1]] else tryCatch(stats::coef(s), error = function(e) NULL)
  }
  column <- grep("^(Pr\\(|p[-_. ]?val)|^p$", colnames(table), ignore.case = TRUE)
  if (!length(column)) {
    stop("no p-value found in a result of class ", class(result)[1],
         if (inherits(result, "merMod")) " (lme4 gives none; load lmerTest, or compare two models with anova())", ". Return the p-value itself")
  }
  p <- as.numeric(table[, column[length(column)]])
  terms <- trimws(rownames(table))
  mine <- .mine(terms, about, data)
  known <- is.finite(p)
  pick <- if (any(mine & known)) which(mine & known) else which(known & !terms %in% c("(Intercept)", "Residuals"))
  if (length(pick) == 1) return(p[pick])
  if (!any(known)) return(NA_real_)
  stop("the result holds several p-values (for ", paste(utils::head(terms[pick], 5), collapse = ", "), "). Return the one you mean, ",
       "for example summary(model)$coefficients[name, 4], or compare two models with anova()")
}

# The rows of a table of coefficients that belong to the columns `about`.
.mine <- function(terms, about, data) vapply(strsplit(trimws(terms), ":", fixed = TRUE), function(parts) any(vapply(about, function(k) {
  v <- data[[k]]
  any(parts %in% c(k, paste0(k, if (!is.numeric(v)) unique(as.character(v))), paste0(k, c(".L", ".Q", ".C"))))
}, logical(1))), logical(1))

# Estimate, low and high end of the one interval that answers the question. It stops when several could be meant.
interval <- function(result, about = NULL, data = NULL, level = 0.95) {
  if (is.numeric(result) && is.null(dim(result)) && length(result) %in% 2:3) {
    v <- as.numeric(result)
    if (length(v) == 3 && is.na(v[1])) v <- v[2:3]
    if (length(v) == 3 && !anyNA(v) && sort(v)[2] == v[3] && !any(v[1:2] == v[3])) {
      stop("these three numbers are not an interval. Return c(low, high) or c(estimate, low, high)")
    }
    v <- sort(v, na.last = TRUE)
    return(if (length(v) == 2) c(NA, v) else v[c(2, 1, 3)])
  }
  if (inherits(result, "htest")) {
    if (is.null(result$conf.int)) stop("this test gives no interval. Some do with conf.int = TRUE, such as wilcox.test()")
    given <- attr(result$conf.int, "conf.level")
    if (!is.null(given) && abs(given - level) > 1e-9) stop("this is a ", 100 * given, "% interval. Say so with level = ", given)
    e <- as.numeric(result$estimate)
    return(c(if (length(e) == 1) e else NA, as.numeric(result$conf.int))) # t.test gives two means, not their difference
  }
  if (is.matrix(result) || is.data.frame(result)) {
    table <- as.matrix(as.data.frame(result)[vapply(as.data.frame(result), is.numeric, logical(1))])
    rownames(table) <- if (is.data.frame(result) && is.character(result[[1]])) result[[1]] else rownames(result)
    low <- grep("low|lwr|lcl|^2\\.5 ?%|^conf\\.low|^5 ?%", colnames(table), ignore.case = TRUE)
    high <- grep("high|upp|upr|ucl|^97\\.5 ?%|^95 ?%", colnames(table), ignore.case = TRUE)
    if (length(low) != 1 || length(high) != 1) if (ncol(table) == 2) { low <- 1; high <- 2 } else {
      stop("no columns for the low and the high end found. Return c(low, high) or c(estimate, low, high)")
    }
    est <- grep("^(est|estimate|coef|fit|diff)", colnames(table), ignore.case = TRUE)
    table <- cbind(if (length(est) == 1) table[, est] else NA, table[, low], table[, high], deparse.level = 0)
    terms <- if (is.null(rownames(result)) && !is.data.frame(result)) rep("", nrow(table)) else if (is.data.frame(result) && is.character(result[[1]])) result[[1]] else rownames(result)
  } else {
    s <- tryCatch(summary(result), error = function(e) NULL)
    k <- if (is.list(s) && !is.null(s$tTable)) s$tTable else if (is.list(s) && is.matrix(s$coefficients)) s$coefficients
    if (is.null(k) || ncol(k) < 2) stop("no interval found in a result of class ", class(result)[1], ". Return c(low, high) or c(estimate, low, high)")
    terms <- rownames(k)
    df <- if (any(c("df", "DF") %in% colnames(k))) k[, intersect(c("df", "DF"), colnames(k))[1]] else if (identical(class(result), "lm")) result$df.residual else Inf
    half <- stats::qt(1 - (1 - level) / 2, df) * k[, grep("^Std", colnames(k))[1]]
    table <- cbind(k[, 1], k[, 1] - half, k[, 1] + half)
  }
  mine <- .mine(terms, about, data)
  pick <- if (any(mine)) which(mine) else if (nrow(table) == 1) 1 else which(!trimws(terms) %in% c("(Intercept)", ".sigma", ".sig01"))
  if (length(pick) == 1) return(as.numeric(table[pick, ]))
  stop("the result holds several intervals (for ", paste(utils::head(terms[pick], 5), collapse = ", "), "). Return the one you mean, ",
       "for example confint(model)[name, ]")
}

# Python has no factors with an order, dates or NA of the kind R has. Send plain columns, and put them back before the analysis sees them.
.send <- function(data) {
  data <- as.data.frame(data)
  for (k in names(data)) {
    v <- data[[k]]
    data[[k]] <- if (is.factor(v)) as.character(v) else if (inherits(v, "Date")) format(v, "%Y-%m-%d")
    else if (inherits(v, "POSIXt")) format(v, "%Y-%m-%d %H:%M:%S") else if (is.integer(v)) as.numeric(v) else v
  }
  rownames(data) <- NULL
  gone <- names(data)[vapply(data, function(v) !is.numeric(v) && anyNA(v), logical(1))]
  out <- reticulate::r_to_py(data)
  if (length(gone)) out <- do.call(out$assign, lapply(data[gone], function(v) lapply(v, function(x) if (is.na(x)) NULL else x)))
  out
}

.back <- function(d, like) {
  if (!is.data.frame(d)) d <- reticulate::py_to_r(d)
  for (k in intersect(names(d), names(like))) {
    v <- d[[k]]
    o <- like[[k]]
    if (is.list(v)) v <- unlist(lapply(v, function(x) if (is.null(x) || is.na(x)) NA else x))
    d[[k]] <- if (is.factor(o)) factor(v, levels = levels(o), ordered = is.ordered(o)) else if (inherits(o, "Date")) as.Date(v)
    else if (inherits(o, "POSIXt")) as.POSIXct(v, tz = if (is.null(attr(o, "tzone"))) "" else attr(o, "tzone")[1]) else as.vector(v)
  }
  d
}

# Random numbers in an analysis start from a number that statcrash gives, so that the same seed gives the same report.
.seeded <- function(code) {
  set.seed(as.integer(.sc$random$randint(.Machine$integer.max)))
  suppressWarnings(suppressMessages(code))
}

# The random numbers of the session go on as if nothing had happened.
.keep_random <- function(code) {
  old <- if (exists(".Random.seed", globalenv())) get(".Random.seed", globalenv())
  on.exit(if (is.null(old)) suppressWarnings(rm(".Random.seed", envir = globalenv())) else assign(".Random.seed", old, globalenv()))
  code
}

.options <- function(...) {
  o <- list(...)
  for (k in intersect(names(o), c("runs", "seed", "workers", "sims", "min_n", "max_n"))) if (!is.null(o[[k]])) o[[k]] <- as.integer(o[[k]])
  if (is.null(o$workers) && Sys.getenv("RSTUDIO") == "1") o$workers <- 1L # copies of a running RStudio session are not safe
  o
}

check_analysis <- function(analysis, data, no_effect, keep_together = NULL, ...) {
  sc <- .statcrash()
  many <- !is.data.frame(data)
  like <- if (many) as.data.frame(data[[1]]) else as.data.frame(data)
  if (is.function(analysis)) analysis <- list("the analysis" = analysis)
  calls <- lapply(analysis, function(f) function(d) .seeded({
    d <- .back(d, like)
    p_value(f(d), no_effect, d)
  }))
  .keep_random(do.call(sc$check_analysis, c(list(calls, if (many) lapply(data, .send) else .send(data), no_effect, keep_together), .options(...))))
}

check_interval <- function(analysis, data, no_effect, keep_together = NULL, ..., level = 0.95) {
  sc <- .statcrash()
  like <- as.data.frame(data)
  if (is.function(analysis)) analysis <- list("the analysis" = analysis)
  calls <- lapply(analysis, function(f) function(d) .seeded({
    d <- .back(d, like)
    v <- interval(f(d), no_effect, d, level)
    v[is.na(v)] <- NaN # Python reads NA as a missing value of another kind
    v
  }))
  .keep_random(do.call(sc$check_interval, c(list(calls, .send(data), no_effect, keep_together, level = level), .options(...))))
}

# A public series: a data frame, a yearly, quarterly or monthly ts, or a vector with years as names.
.series <- function(x) {
  if (is.null(x) || is.character(x)) return(x)
  if (stats::is.ts(x)) {
    every <- stats::frequency(x)
    if (!is.null(dim(x)) || !every %in% c(1, 4, 12)) stop("give one yearly, quarterly or monthly series")
    at <- as.numeric(stats::time(x))
    x <- data.frame(year = floor(at + 1e-6), month = if (every == 1) 1 else (stats::cycle(x) - 1) * 12 / every + 1, value = as.numeric(x))
    if (every == 1) x$month <- NULL
  } else if (is.atomic(x) && !is.null(names(x))) {
    x <- data.frame(year = as.numeric(names(x)), value = as.numeric(x))
  }
  .send(as.data.frame(x))
}

check_claim <- function(claim, data, value = NULL, time = NULL, by = NULL, group = NULL, how = "mean", per = NULL, said = NULL, seed = 0) {
  .statcrash()$check_claim(claim, .series(data), value, time, by = if (length(by) > 1) as.list(by) else by, group = group, how = how, per = .series(per),
                           said = said, seed = as.integer(seed))
}

.article_item <- function(x) {
  if (is.character(x) && length(x) == 1) return(x)
  if (is.list(x) && is.null(names(x))) return(if (length(x) > 1) list(x[[1]], .series(x[[2]])) else list(x[[1]]))
  if (!is.list(x)) stop("each claim must be a sentence or a list")
  if (!is.null(x$data)) x$data <- .series(x$data)
  if (!is.null(x$per)) x$per <- .series(x$per)
  if (length(x$by) > 1) x$by <- as.list(x$by)
  x
}

check_article <- function(claims, table = NULL, source = NULL, title = NULL, seed = 0) {
  items <- if (is.character(claims)) as.list(claims) else lapply(claims, .article_item)
  .statcrash()$check_article(items, .series(table), source = source, title = title, seed = as.integer(seed))
}

crash_test <- function(test, design = NULL, ..., name = deparse(substitute(test))[1]) {
  sc <- .statcrash()
  call <- function(...) .seeded(p_value(do.call(test, lapply(list(...), function(x) as.vector(if (is.atomic(x)) x else reticulate::py_to_r(x))))))
  .keep_random(do.call(sc$crash_test, c(list(call, design, name = name), .options(...))))
}

# One line for each table of a report made with by=.
tables <- function(report) do.call(rbind, lapply(report$rows(), as.data.frame))
