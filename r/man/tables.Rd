\name{tables}
\alias{tables}
\title{One line for each table of a report on many tables}
\description{For reports of \code{\link{check_analysis}} made with \code{by}, or with a list of data frames.}
\usage{
tables(report)
}
\arguments{
\item{report}{What \code{check_analysis()} returned.}
}
\value{A data frame with the p-value, the fair p-value, and the fair p-value after allowing for the number of tables.}
