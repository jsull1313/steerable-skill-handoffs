library(mgcv)
d <- read.csv('counts.csv')
for (side in c(-1,1)) {
    ix <- which(sign(d$x)==side)
    band <- d[ix,]
    g <- expand.grid(x=seq(min(band$x),max(band$x),length.out=85),y=seq(min(band$y),max(band$y),length.out=161))
    for (kind in c("old","new")) {
        band$right <- band[[paste0(kind,"R")]]
        band$left <- band[[paste0(kind,"L")]]
        m <- gam(cbind(right,left)~te(x,y,k=c(8,9),bs=c("cr","cr")),data=subset(band,test==0 & right+left>0),family=binomial(),method="REML")
        stopifnot(m$converged)
        d[ix,paste0(kind,"Fit")] <- predict(m,band,type="response")
        g[[paste0(kind,"Fit")]] <- predict(m,g,type="response")
    }
    write.csv(g,sprintf("surface-%s.csv",side),row.names=FALSE)
}
write.csv(d,'evaluated-grid.csv',row.names=FALSE)
