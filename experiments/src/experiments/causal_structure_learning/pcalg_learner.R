# Learns a partial ancestral graph with pcalg's fci or rfci and the G^2 test on the
# integer-coded columns of a CSV file, and writes its adjacency matrix as JSON.
# usage: Rscript pcalg_learner.R <rows csv> <method: fci or rfci> <significance level> <out json>
suppressMessages({library(pcalg); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
data <- as.matrix(read.csv(args[1], check.names = FALSE))
nodes <- colnames(data)
sufficient <- list(dm = data, nlev = apply(data, 2, max) + 1, adaptDF = FALSE)
alpha <- as.numeric(args[3])
fit <- if (args[2] == "fci") {
  fci(sufficient, indepTest = disCItest, alpha = alpha, labels = nodes,
      skel.method = "stable", selectionBias = FALSE)
} else {
  rfci(sufficient, indepTest = disCItest, alpha = alpha, labels = nodes,
       skel.method = "stable")
}
write_json(list(nodes = nodes, amat = unname(fit@amat)), args[4], digits = NA)
