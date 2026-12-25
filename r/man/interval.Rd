\name{interval}
\alias{interval}
\title{Read the confidence interval from a test or a model}
\description{
This is how \code{\link{check_interval}} finds the interval in what your analysis returns. It stops when several could be meant.
For fitted models it is the estimate plus and minus a multiple of its standard error. Return \code{confint(model)} if you report that.
}
\usage{
interval(result, about = NULL, data = NULL, level = 0.95)
}
\arguments{
\item{result}{A test, a fitted model, a table with a low and a high end, or two or three numbers.}
\item{about}{Names of the columns whose effect is in question.}
\item{data}{The data frame that was analysed. It tells which terms of a model belong to a column with groups.}
\item{level}{The level of the interval.}
}
\value{Three numbers: the estimate (or \code{NA}), the low end and the high end.}
\examples{
interval(t.test(extra ~ group, data = sleep))
interval(lm(mpg ~ wt + hp, data = mtcars), about = "wt", data = mtcars)
interval(confint(lm(mpg ~ wt + hp, data = mtcars)), about = "wt")
}
