# Called by refit_clearance.py with a verified grouped rollout table.
suppressPackageStartupMessages(library(mgcv))
args <- commandArgs(trailingOnly=TRUE)
work <- args[1]
dest <- args[2]
d <- read.csv(file.path(work, "counts.csv"))
fits <- list()
site_rows <- list()
for (policy in unique(d$policy)) {
    for (band in c("negative", "positive")) {
        neg <- band == "negative"
        sites <- d[d$policy == policy & (d$x < 0) == neg, ]
        limits <- if (neg) c(-0.95, -0.32) else c(0.32, 0.95)
        grid <- expand.grid(x=seq(limits[1], limits[2], length.out=61),
                            y=seq(-0.93, 0.93, length.out=121))
        train <- sites[sites$holdout == 0, ]
        knots <- list(x=as.numeric(quantile(train$x, seq(0, 1, length.out=8))),
                      y=as.numeric(quantile(train$y, seq(0, 1, length.out=9))))
        for (metric in c("direction", "clearance")) {
            if (metric == "direction") {
                train$hit <- train$right
                train$miss <- train$good - train$right
            } else {
                train$hit <- train$good
                train$miss <- train$trials - train$good
            }
            model <- bam(cbind(hit, miss) ~ te(x, y, k=c(8,9), bs=c("cr","cr")),
                         data=train, knots=knots, family=binomial(), method="fREML",
                         discrete=FALSE, nthreads=1)
            stopifnot(isTRUE(model$converged), all(is.finite(coef(model))))
            key <- paste(policy, metric, band, sep="_")
            pred <- predict(model, newdata=grid, type="response")
            observed <- predict(model, newdata=sites, type="response")
            stopifnot(all(is.finite(c(pred, observed))), range(c(pred, observed)) >= 0,
                      range(c(pred, observed)) <= 1)
            writeBin(as.double(pred), file.path(work, paste0(key, ".bin")), endian="little")
            site_rows[[key]] <- data.frame(policy, metric, band, id=sites$id,
                                           estimate=observed, edf=sum(model$edf))
            fits[[key]] <- model
        }
    }
}
write.csv(do.call(rbind, site_rows), file.path(work, "predictions.csv"), row.names=FALSE)
saveRDS(fits, file.path(dest, "start-surface-models.rds"), compress="xz")
