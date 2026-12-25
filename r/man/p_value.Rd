\name{p_value}
\alias{p_value}
\title{Read the p-value from a test or a model}
\description{
This is how \code{\link{check_analysis}} finds the p-value in what your analysis returns. It stops when several could be meant.
}
\usage{
p_value(result, about = NULL, data = NULL)
}
\arguments{
\item{result}{A test, a fitted model, a table with a column of p-values, or a number.}
\item{about}{Names of the columns whose effect is in question.}
\item{data}{The data frame that was analysed. It tells which terms of a model belong to a column with groups.}
}
\value{One number.}
\examples{
p_value(t.test(extra ~ group, data = sleep))
p_value(lm(mpg ~ wt + hp, data = mtcars), about = "wt", data = mtcars)
}
