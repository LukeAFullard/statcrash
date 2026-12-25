\name{check_interval}
\alias{check_interval}
\title{Can you trust the confidence interval of your analysis?}
\description{
Plants changes of a known size in shuffled copies of your own table, and runs your whole analysis on each. A sound 95\% interval
contains the planted change about 95\% of the time. The report says how often yours does. It also gives a fair interval, which holds
even when the analysis is not sound.
}
\usage{
check_interval(analysis, data, no_effect, keep_together = NULL, ..., level = 0.95)
}
\arguments{
\item{analysis}{A function that takes a data frame and returns a test with an interval such as \code{t.test()}, a fitted model,
\code{c(low, high)}, or \code{c(estimate, low, high)}. Or a named list of such functions, to compare them.}
\item{data}{A data frame.}
\item{no_effect}{Name of the column whose effect the interval is about, such as the treatment, or the year for a trend.}
\item{keep_together}{Name of the column that says which rows belong together, as in \code{\link{check_analysis}}.}
\item{...}{More options: \code{outcome}, \code{within}, \code{runs}, \code{seconds}, \code{seed} and \code{workers} as in
\code{\link{check_analysis}}, and \code{measures}, which says what the interval is about: \code{"difference"}, \code{"ratio"},
\code{"percent"}, \code{"fraction"}, \code{"log ratio"}, \code{"percentage points"}, \code{"odds ratio"} or
\code{"log odds ratio"}. A slope is a difference. It is worked out by trying when you leave it out.}
\item{level}{What the interval promises.}
}
\value{A report. Print it to read it. \code{report$ok}, \code{report$sound} and \code{report$to_dict()} give its parts.}
\examples{
\dontrun{
pupils <- read.csv(system.file("extdata", "classes.csv", package = "statcrash"))
check_interval(function(d) t.test(score ~ method, data = d), pupils, "method", "classroom")
}
}
