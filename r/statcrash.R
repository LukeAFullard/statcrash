# statcrash from R.
#
#   source("statcrash.R")
#   check_analysis(function(d) t.test(score ~ method, data = d), pupils, no_effect = "method", keep_together = "classroom")
#   crash_test(function(x, y) wilcox.test(x, y), "two-sample")
#
# It needs the R package reticulate and a Python with statcrash and pandas. If that is not the Python that reticulate finds by
# itself, run reticulate::use_python("path/to/python") or use_virtualenv("name") first.
#
# An analysis is any R function that takes a data frame and returns a p-value, a test such as t.test(), or a fitted model.

.sc <- new.env()

.statcrash <- function() {
  if (is.null(.sc$py)) {
    if (!requireNamespace("reticulate", quietly = TRUE)) stop('install.packages("reticulate") first', call. = FALSE)
    for (m in c("statcrash", "pandas")) if (!reticulate::py_module_available(m)) {
      stop("the Python that reticulate uses (", reticulate::py_config()$python, ") has no ", m,
           ". Install it there, or choose another with reticulate::use_python()", call. = FALSE)
    }
    .sc$py <- reticulate::import("statcrash")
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
  mine <- vapply(strsplit(terms, ":", fixed = TRUE), function(parts) any(vapply(about, function(k) {
    v <- data[[k]]
    any(parts %in% c(k, paste0(k, if (!is.numeric(v)) unique(as.character(v))), paste0(k, c(".L", ".Q", ".C"))))
  }, logical(1))), logical(1))
  known <- is.finite(p)
  pick <- if (any(mine & known)) which(mine & known) else which(known & !terms %in% c("(Intercept)", "Residuals"))
  if (length(pick) == 1) return(p[pick])
  if (!any(known)) return(NA_real_)
  stop("the result holds several p-values (for ", paste(utils::head(terms[pick], 5), collapse = ", "), "). Return the one you mean, ",
       "for example summary(model)$coefficients[name, 4], or compare two models with anova()")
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
  for (k in gone) reticulate::py_set_item(out, k, lapply(data[[k]], function(x) if (is.na(x)) NULL else x))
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

crash_test <- function(test, design = NULL, ..., name = deparse(substitute(test))[1]) {
  sc <- .statcrash()
  call <- function(...) .seeded(p_value(do.call(test, lapply(list(...), function(x) as.vector(if (is.atomic(x)) x else reticulate::py_to_r(x))))))
  .keep_random(do.call(sc$crash_test, c(list(call, design, name = name), .options(...))))
}

# One line for each table of a report made with by=.
tables <- function(report) do.call(rbind, lapply(report$rows(), as.data.frame))
