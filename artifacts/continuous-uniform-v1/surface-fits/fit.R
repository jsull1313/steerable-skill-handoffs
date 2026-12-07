library(mgcv)
a <- commandArgs(trailingOnly=TRUE)
source_dir <- a[1]
out <- a[2]
read_field <- function(name, type, bytes) readBin(file.path(source_dir,paste0(name,".bin")), type, n=480000L,size=bytes,endian="little")
d <- data.frame(x=read_field("x","double",8),y=read_field("y","double",8),test=read_field("test","integer",1))
rows <- list()
for (rate in c(50,90)) {
    d$right <- read_field(paste0("right",rate),"integer",1)
    for (n in c(480,4800,48000,480000)) {
        sub <- d[seq_len(n),]
        preds <- list()
        held <- numeric()
        for (side in c(-1,1)) {
            tr <- subset(sub,test==0 & sign(x)==side)
            te <- subset(sub,test==1 & sign(x)==side)
            form <- right~te(x,y,k=c(8,9),bs=c("cr","cr"))
            # Full-coordinate fits at every budget. Supply empirical marginal knots for the chunked solver.
            knots <- list(x=as.numeric(quantile(tr$x,seq(0,1,length.out=8))),
                          y=as.numeric(quantile(tr$y,seq(0,1,length.out=9))))
            if (n<=4800) {
                m <- gam(form,data=tr,knots=knots,family=binomial(),method="REML")
            } else {
                m <- bam(form,data=tr,knots=knots,family=binomial(),method="fREML",
                         discrete=FALSE,chunk.size=3000,nthreads=1)
            }
            stopifnot(isTRUE(m$converged))
            xlim <- if (side==1) c(.32,.95) else c(-.95,-.32)
            g <- expand.grid(x=seq(xlim[1],xlim[2],length.out=61),y=seq(-.93,.93,length.out=121))
            g$p <- predict(m,g,type="response")
            preds[[length(preds)+1]] <- g
            ph <- as.numeric(predict(m,te,type="response"))
            stopifnot(all(is.finite(ph)),all(is.finite(g$p)),length(ph)==nrow(te))
            held <- c(held,ph)
        }
        g <- do.call(rbind,preds)
        con <- gzfile(file.path(out,sprintf("surface-%s-%s.csv.gz",rate,n)),"wt"); write.csv(g,con,row.names=FALSE); close(con)
        rows[[length(rows)+1]] <- data.frame(rate,n,train=sum(sub$test==0),holdout=length(held),
            mae_pp=100*mean(abs(held-rate/100)),min_p=min(g$p),max_p=max(g$p))
        print(tail(rows,1))
        gc()
    }
}
write.csv(do.call(rbind,rows),file.path(out,"scores.csv"),row.names=FALSE)
