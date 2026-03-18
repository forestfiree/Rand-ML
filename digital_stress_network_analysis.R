## =========================================================
## 4.1.3 Full-Dimension Network Analysis (R)
## Nodes: DS1-DS6, PE, NE, RZCP, BDYZ, YZKZ, RZLHX, GZJY
## =========================================================

## ---------- 0) Packages ----------
pkgs <- c("readxl", "dplyr", "qgraph", "bootnet", "networktools")
to_install <- pkgs[!pkgs %in% rownames(installed.packages())]
if (length(to_install) > 0) install.packages(to_install, dependencies = TRUE)
invisible(lapply(pkgs, library, character.only = TRUE))

## ---------- 1) Data prep ----------
set.seed(20260224)
dir.create("results_all_dimensions", showWarnings = FALSE)
out_dir <- "results_all_dimensions"

find_first <- function(pattern) {
  files <- list.files(path = ".", pattern = pattern, recursive = TRUE, full.names = TRUE)
  files <- files[!grepl("~\\$", basename(files))]
  if (length(files) == 0) return(NA_character_)
  files[[1]]
}

build_from_raw <- function(raw) {
  ds_items <- raw[, 11:41] |> dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric))
  de_items <- raw[, 42:61] |> dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric))
  er_items <- raw[, 62:71] |> dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric))
  ef_items <- raw[, 72:92] |> dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric))

  data.frame(
    DS1 = rowMeans(ds_items[, 1:6], na.rm = TRUE),
    DS2 = rowMeans(ds_items[, 7:11], na.rm = TRUE),
    DS3 = rowMeans(ds_items[, 12:16], na.rm = TRUE),
    DS4 = rowMeans(ds_items[, 17:21], na.rm = TRUE),
    DS5 = rowMeans(ds_items[, 22:27], na.rm = TRUE),
    DS6 = rowMeans(ds_items[, 28:31], na.rm = TRUE),
    PE = rowMeans(de_items[, c(1, 3, 5, 9, 10, 13, 14, 16, 17, 19)], na.rm = TRUE),
    NE = rowMeans(de_items[, c(2, 4, 6, 7, 8, 11, 12, 15, 18, 20)], na.rm = TRUE),
    RZCP = rowMeans(er_items[, c(1, 3, 5, 7, 8, 10)], na.rm = TRUE),
    BDYZ = rowMeans(er_items[, c(2, 4, 6, 9)], na.rm = TRUE),
    YZKZ = rowMeans(ef_items[, 1:6], na.rm = TRUE),
    RZLHX = rowMeans(ef_items[, 7:14], na.rm = TRUE),
    GZJY = rowMeans(ef_items[, 15:21], na.rm = TRUE)
  )
}

node_order <- c("DS1", "DS2", "DS3", "DS4", "DS5", "DS6", "PE", "NE", "RZCP", "BDYZ", "YZKZ", "RZLHX", "GZJY")

csv_path <- find_first("1016_network_means\\.csv$")
if (!is.na(csv_path)) {
  dat <- read.csv(csv_path, check.names = FALSE)
  if (!all(node_order %in% names(dat))) stop("CSV found, but expected node columns are missing.")
  dat <- dat[, node_order]
  input_used <- csv_path
} else {
  raw_path <- find_first("1016\\.xlsx$")
  if (is.na(raw_path)) stop("No input file found. Put a file matching '*1016*.xlsx' in workspace.")
  raw <- readxl::read_excel(raw_path)
  dat <- build_from_raw(raw)
  input_used <- raw_path
}

dat <- dat |> dplyr::mutate(dplyr::across(dplyr::everything(), as.numeric))
if (sum(complete.cases(dat)) < 50) stop("Too many missing rows after processing.")

# Reverse score executive-function dimensions (3-point scale):
# original high score = worse function; reversed high score = better function
dat <- dat |>
  dplyr::mutate(
    YZKZ = 4 - YZKZ,
    RZLHX = 4 - RZLHX,
    GZJY = 4 - GZJY
  )

write.csv(
  dat,
  file.path(out_dir, "network_input_13dims_EFreversed.csv"),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

## ---------- 4.1.3.1 Network estimation ----------
net_all <- bootnet::estimateNetwork(
  dat,
  default = "EBICglasso",
  corMethod = "cor",
  tuning = 0.5
)

## ---------- 4.1.3.2 Visualization ----------
groups_all <- list(
  DigitalStress = 1:6,
  DailyEmotion = 7:8,
  EmotionRegulation = 9:10,
  ExecutiveFunction = 11:13
)

group_palette <- c(
  DigitalStress = "#4E79A7",
  DailyEmotion = "#E15759",
  EmotionRegulation = "#59A14F",
  ExecutiveFunction = "#F28E2B"
)

node_colors <- c(
  rep(group_palette["DigitalStress"], 6),
  rep(group_palette["DailyEmotion"], 2),
  rep(group_palette["EmotionRegulation"], 2),
  rep(group_palette["ExecutiveFunction"], 3)
)

w_plot <- qgraph::getWmat(net_all)
edge_col <- matrix(NA_character_, nrow = nrow(w_plot), ncol = ncol(w_plot))
edge_col[w_plot > 0] <- "#2C7FB8"
edge_col[w_plot < 0] <- "#D7301F"

pdf(file.path(out_dir, "network_all_dimensions_qgraph_EFreversed.pdf"), width = 10, height = 8)
qgraph::qgraph(
  w_plot,
  layout = "spring",
  labels = node_order,
  groups = groups_all,
  color = node_colors,
  edge.color = edge_col,
  legend = TRUE,
  legend.cex = 0.6,
  vsize = 7,
  border.color = "gray20",
  label.color = "black"
)
dev.off()

## ---------- 4.1.3.3 Centrality ----------
w_all <- qgraph::getWmat(net_all)
cen_all <- qgraph::centrality_auto(w_all)$node.centrality
ei_all <- networktools::expectedInf(w_all, step = 1)$step1

centrality_table <- data.frame(
  Node = node_order,
  Strength = cen_all$Strength[node_order],
  Closeness = cen_all$Closeness[node_order],
  ExpectedInfluence = ei_all[node_order],
  row.names = NULL
)

write.csv(
  centrality_table,
  file.path(out_dir, "centrality_all_dimensions_EFreversed.csv"),
  row.names = FALSE,
  fileEncoding = "UTF-8"
)

pdf(file.path(out_dir, "centralityplot_all_dimensions_EFreversed.pdf"), width = 9, height = 6)
qgraph::centralityPlot(
  w_all,
  include = c("Strength", "Closeness", "ExpectedInfluence"),
  scale = "z-scores",
  orderBy = "ExpectedInfluence"
)
dev.off()

## ---------- 4.1.3.4 Accuracy and stability ----------
n_cores <- max(1, parallel::detectCores() - 1)
n_boots <- 2000

boot_edge <- bootnet::bootnet(
  net_all, nBoots = n_boots, nCores = n_cores, type = "nonparametric"
)

pdf(file.path(out_dir, "bootstrap_edgeCI_all_dimensions_EFreversed.pdf"), width = 10, height = 7)
plot(boot_edge, labels = FALSE, order = "sample")
dev.off()

boot_case <- bootnet::bootnet(
  net_all,
  nBoots = n_boots,
  nCores = n_cores,
  type = "case",
  statistics = c("strength", "closeness", "expectedInfluence")
)

pdf(file.path(out_dir, "bootstrap_case_all_dimensions_EFreversed.pdf"), width = 10, height = 7)
plot(boot_case, statistics = c("strength", "closeness", "expectedInfluence"))
dev.off()

cs_all <- bootnet::corStability(boot_case)

capture.output({
  cat("Input file used:\n")
  print(input_used)
  cat("\nExecutive-function reverse scoring:\n")
  cat("YZKZ, RZLHX, GZJY were reversed using new = 4 - old\n")
  cat("\nCS coefficients (all dimensions):\n")
  print(cs_all)
}, file = file.path(out_dir, "CS_coefficients_all_dimensions_EFreversed.txt"))

message("Done. Outputs are in results_all_dimensions/.")
