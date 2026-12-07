# Rscript fit_surfaces.R WORK OUTPUT WORKERS
# Fit spatial P(right | success) using the continuous expert-demonstration specification.
suppressPackageStartupMessages(library(mgcv))
args <- commandArgs(trailingOnly=TRUE)
work <- args[1]
output <- args[2]
workers <- as.integer(args[3])
index <- read.csv(file.path(work, "checkpoints.csv"), stringsAsFactors=FALSE)
read_field <- function(name, what, size) {
    path <- file.path(work, paste0(name, ".bin"))
    readBin(path, what, n=file.size(path) / size, size=size, endian="little")
}
starts <- data.frame(x=read_field("purple", "double", 8),
                     y=read_field("plunger", "double", 8),
                     holdout=as.logical(read_field("holdout", "integer", 1)))
stopifnot(nrow(starts) == 65536, sum(starts$holdout) == 13107)
bands <- c("negative", "positive")
limits <- list(negative=c(-.95, -.32), positive=c(.32, .95))
grids <- lapply(limits, function(lim) {
    expand.grid(x=seq(lim[1], lim[2], length.out=61), y=seq(-.93, .93, length.out=121))
})

# Store only the spatial basis and coefficients required to predict at arbitrary starts.
predict_band <- function(fit, coords) {
    if (!is.null(fit$constant)) return(rep(fit$constant, nrow(coords)))
    basis <- mgcv::PredictMat(fit$smooth, coords)
    plogis(fit$intercept + as.vector(basis %*% fit$beta))
}

fit_band <- function(train, test, grid) {
    count <- length(unique(train$right))
    if (count == 0) stop("No successful placements in training band")
    if (count == 1) {
        fit <- list(constant=train$right[1])
        edf <- 1
        method <- "single observed direction"
    } else {
        form <- right ~ te(x, y, k=c(8, 9), bs=c("cr", "cr"))
        knots <- list(x=as.numeric(quantile(train$x, seq(0, 1, length.out=8))),
                      y=as.numeric(quantile(train$y, seq(0, 1, length.out=9))))
        m <- bam(form, data=train, knots=knots, family=binomial(), method="fREML",
                 discrete=FALSE, chunk.size=3000, nthreads=1)
        if (!isTRUE(m$converged) || !all(is.finite(coef(m)))) stop("Spatial fit did not converge")
        sm <- m$smooth[[1]]
        fit <- list(intercept=unname(coef(m)[1]), smooth=sm,
                    beta=unname(coef(m)[sm$first.para:sm$last.para]))
        probe <- grid[seq(1, nrow(grid), length.out=100), ]
        stopifnot(max(abs(predict_band(fit, probe) - predict(m, probe, type="response"))) < 1e-9)
        edf <- sum(m$edf)
        method <- "tensor-product binomial GAM"
    }
    p <- predict_band(fit, grid)
    held <- predict_band(fit, test)
    stopifnot(all(is.finite(c(p, held))), all(p >= 0 & p <= 1))
    list(fit=fit, p=p, scores=data.frame(method=method, train_left=sum(train$right==0),
         train_right=sum(train$right==1), test_left=sum(test$right==0), test_right=sum(test$right==1),
         edf=edf, holdout_brier=mean((test$right-held)^2), p_min=min(p), p_max=max(p)))
}

fit_checkpoint <- function(i) {
    id <- index$id[i]
    part <- file.path(work, paste0(id, ".rds"))
    if (file.exists(part)) return(TRUE)
    d <- starts
    d$right <- read_field(id, "integer", 1)
    stopifnot(all(d$right %in% c(-1L, 0L, 1L)))
    fitted <- lapply(bands, function(band) {
        all_rows <- d[(d$x < 0) == (band == "negative"), ]
        success <- all_rows[all_rows$right >= 0, ]
        item <- fit_band(success[!success$holdout, ], success[success$holdout, ], grids[[band]])
        item$scores$train_failed <- sum(all_rows$right < 0 & !all_rows$holdout)
        item$scores$test_failed <- sum(all_rows$right < 0 & all_rows$holdout)
        item
    })
    names(fitted) <- bands
    saveRDS(fitted, paste0(part, ".partial"))
    stopifnot(file.rename(paste0(part, ".partial"), part))
    message("Fitted ", id)
    TRUE
}

result <- parallel::mclapply(seq_len(nrow(index)), fit_checkpoint, mc.cores=workers, mc.preschedule=FALSE)
if (!all(vapply(result, identical, logical(1), TRUE))) {
    print(Filter(function(x) !identical(x, TRUE), result))
    stop("Some checkpoint fits failed")
}
models <- list()
scores <- list()
dest <- file(file.path(work, "surfaces.f32"), "wb")
for (i in seq_len(nrow(index))) {
    item <- readRDS(file.path(work, paste0(index$id[i], ".rds")))
    for (band in bands) {
        fit <- item[[band]]$fit
        if (is.null(fit$constant)) {
            # PredictMat needs knots and basis transformations but can discard the training matrices.
            fit$smooth$S <- NULL
            for (j in seq_along(fit$smooth$margin)) {
                fit$smooth$margin[[j]]$X <- NULL
                fit$smooth$margin[[j]]$S <- NULL
            }
        }
        p <- predict_band(fit, grids[[band]])
        stopifnot(max(abs(p - item[[band]]$p)) < 1e-9)
        models[[index$id[i]]][[band]] <- fit
        writeBin(as.double(p), dest, size=4, endian="little")
        scores[[length(scores)+1]] <- cbind(index[i, ], band=band, item[[band]]$scores)
    }
}
close(dest)
write.csv(do.call(rbind, scores), file.path(output, "fit-scores.csv"), row.names=FALSE)
saveRDS(models, file.path(output, "checkpoint-models.rds"))
