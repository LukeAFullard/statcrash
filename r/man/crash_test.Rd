\name{crash_test}
\alias{crash_test}
\title{Is a statistical test reliable?}
\description{
Tries a test on many kinds of made-up data in which there is nothing to find, and looks for kinds where it gives too many false
alarms.
}
\usage{
crash_test(test, design = NULL, ..., name = deparse(substitute(test))[1])
}
\arguments{
\item{test}{A function that takes vectors and returns a test such as \code{wilcox.test()}, or a p-value.}
\item{design}{What it tests: \code{"two-sample"}, \code{"k-sample"}, \code{"paired"}, \code{"association"}, \code{"centre"},
\code{"normality"} or \code{"series"}. Worked out when left out.}
\item{...}{More options, such as \code{assumes = "normal"} for a test that openly needs normal data, \code{max_n} for the largest
sample, and \code{seconds} for roughly how long it may take.}
\item{name}{What to call the test in the report.}
}
\value{A report. Print it to read it. \code{report$ok} is \code{TRUE} when no problem was found.}
\examples{
\dontrun{
crash_test(function(x, y) wilcox.test(x, y, exact = FALSE), "two-sample")
}
}
