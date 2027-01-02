\name{check_article}
\alias{check_article}
\title{Check the claims of one article or statement}
\description{
Checks several claims from one article or statement, each against its own table, and prints a short report with fixed verdicts,
evidence, and source details. Claims without a table stay in the report as not checkable.
}
\usage{
check_article(claims, table = NULL, source = NULL, title = NULL, seed = 0)
}
\arguments{
\item{claims}{A character vector of claims, or a list. Each entry may be one sentence, an unnamed list \code{list(claim, data)},
or a named list with \code{claim} and optional \code{data}, \code{source}, \code{why}, and \code{\link{check_claim}} options
(\code{value}, \code{time}, \code{by}, \code{group}, \code{how}, \code{per}, \code{said}). Use \code{data = NULL} (or \code{why})
for a claim that has no table.}
\item{table}{The default series for every claim that has none of its own (a data frame, a yearly, quarterly or monthly \code{ts},
or a vector with years as names).}
\item{source}{Optional source for every claim that has none of its own: a name string or a named list with \code{name} and optional
\code{url}, \code{provisional}, \code{retrieved} and \code{note}. When omitted, the report says that the source was not stated.}
\item{title}{An optional heading for the report.}
\item{seed}{For the made-up series that show what ordinary ups and downs can do.}
}
\value{A report. Print it to read it. \code{report$counts}, \code{report$rows} and \code{report$to_dict()} give its parts.
\code{report$save("story.txt")} writes text and \code{report$save("story.json")} writes JSON.}
\examples{
\dontrun{
deaths <- read.csv(system.file("extdata", "nz_road_deaths.csv", package = "statcrash"))
story <- list(
  "Road deaths rose by 15\% in 2026",
  "Road deaths are up 15\% since 2025",
  list(claim = "Over 60\% of fatal crashes involved speed", data = NULL,
       why = "needs the table of causes")
)
check_article(
  story,
  deaths,
  source = list(name = "Ministry of Transport", provisional = c(2025, 2026)),
  title = "NZ road deaths in 2026"
)
}
}
