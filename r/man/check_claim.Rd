\name{check_claim}
\alias{check_claim}
\title{Is a quoted statistic right, and is it fair?}
\description{
Tests a claim such as "up 30\% since 2015" against the public series that it comes from. The report says whether the number is right,
how much it depends on the year it starts from, and whether ordinary ups and downs could give it.
}
\usage{
check_claim(claim, data, value = NULL, time = NULL, by = NULL, group = NULL,
            how = "mean", per = NULL, said = NULL, seed = 0)
}
\arguments{
\item{claim}{One claim in plain English, such as \code{"up 30\% since 2015"}, \code{"has halved between 2000 and 2020"},
\code{"the highest since 2008"}, \code{"has not risen since 1998"} or \code{"the fifth rise in a row"}. The report shows how it was read.}
\item{data}{The series: a data frame with a column for the time and one for the numbers, a yearly, quarterly or monthly \code{ts}, or
a vector with years as names.}
\item{value, time}{Names of the two columns. Worked out when there is only one candidate.}
\item{by}{For a table with many regions, schools or products: the column that says which. The report then says whether the one in the claim
stands out among all of them. \code{"columns"} when every region has a column of its own.}
\item{group}{The one that the claim is about, if the sentence does not name it as the table does.}
\item{how}{\code{"mean"}, \code{"median"} or \code{"sum"}: how several numbers from one year are put together.}
\item{per}{A column to divide by, such as the population or a price index, or a series of its own.}
\item{said}{The year in which the claim was made. Later numbers are not held against it.}
\item{seed}{For the made-up series that show what ordinary ups and downs can do.}
}
\value{A report. Print it to read it. \code{report$ok}, \code{report$number}, \code{report$start_year}, \code{report$ups_and_downs}
and \code{report$to_dict()} give its parts. \code{report$save("claim.html")} writes a page with a chart and the whole report, and
\code{report$save("claim.svg")} writes only the chart.}
\examples{
\dontrun{
ice <- read.csv(system.file("extdata", "sea_ice.csv", package = "statcrash"))
report <- check_claim("Arctic sea ice is up more than 30\% since 2012", ice, "extent")
report
report$save("sea-ice.html")

states <- read.csv(system.file("extdata", "state_income.csv", package = "statcrash"))
check_claim("Household income in Maine is up 42\% since 2015", states, by = "state")
}
}
