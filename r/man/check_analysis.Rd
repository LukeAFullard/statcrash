\name{check_analysis}
\alias{check_analysis}
\title{Can you trust the result of your analysis?}
\description{
Shuffles your own table many times, so that there is nothing to find, and runs your whole analysis again each time. A sound
analysis then reports p <= 0.05 about 5\% of the time. The report says how often yours does, and what to do.
}
\usage{
check_analysis(analysis, data, no_effect, keep_together = NULL, ...)
}
\arguments{
\item{analysis}{A function that takes a data frame and returns a test such as \code{t.test()}, a fitted model, or a p-value. Or a
named list of such functions, to compare them. Use the argument of the function, not the table outside it.}
\item{data}{A data frame. Or a named list of data frames, to check many tables at once.}
\item{no_effect}{Name of the column whose effect you test, such as the treatment.}
\item{keep_together}{Name of the column that says which rows belong together and are not separate evidence, such as the class, the
clinic or the patient. \code{"year"}, \code{"month"} and \code{"day"} work when the table has one column with dates.}
\item{...}{More options:
\describe{
\item{\code{outcome}}{Name of the measured column. Worked out when possible.}
\item{\code{by}}{Name of a column. Every value of it, such as every school, is analysed as a table of its own.}
\item{\code{within}}{Name of a column. Shuffles only inside each value of it.}
\item{\code{effect}}{How a planted change acts: \code{"multiply"}, \code{"add"} or \code{"flip"}.}
\item{\code{runs}, \code{seconds}}{How many shuffles, or roughly how long it may take.}
\item{\code{sensitivity}}{\code{FALSE} skips the search for the smallest change that would be noticed.}
\item{\code{seed}, \code{workers}}{Where random numbers start, and how many processor cores to use.}
}}
}
\value{
A report. Print it to read it. \code{report$ok}, \code{report$sound}, \code{report$best} and \code{report$to_dict()} give its
parts, and \code{\link{tables}(report)} gives one line for each table when there are many.
}
\details{
The first use in a new installation fetches Python with numpy and pandas, which takes a minute or less and needs the internet.
To use a Python of your own, call \code{reticulate::use_python()} first.

On Windows and in RStudio one processor core is used. Elsewhere up to eight are.
}
\examples{
\dontrun{
pupils <- read.csv(system.file("extdata", "classes.csv", package = "statcrash"))

every_pupil <- function(d) t.test(score ~ method, data = d)
class_averages <- function(d) {
  t.test(score ~ method, data = aggregate(score ~ classroom + method, d, mean))
}

check_analysis(
  list("every pupil" = every_pupil, "class averages" = class_averages),
  pupils,
  no_effect = "method",
  keep_together = "classroom"
)
}
}
