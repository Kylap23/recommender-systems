"""Binary gradient boosting and ranking metrics."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


def booster(X,y,seed):
    X=np.asarray(X,dtype=np.float32); y=np.asarray(y,dtype=np.int8)
    if len(np.unique(y))!=2:
        raise ValueError("Both classes are needed: increase sample size or inspect weak labels.")
    return HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,min_samples_leaf=15,
           learning_rate=.08,l2_regularization=1.,early_stopping=False,random_state=seed).fit(X,y)


def metrics(ranked,targets,k=10):
    if not targets:
        raise ValueError("Metrics require at least one target")
    hits=np.array([i in targets for i in ranked[:k]],dtype=float)
    discounts=1/np.log2(np.arange(2,k+2))
    return float(hits@discounts[:len(hits)]/discounts[:min(k,len(targets))].sum()),float(hits.sum()/len(targets))


def rank(ids,scores):
    ids=np.asarray(ids,dtype=int); scores=np.asarray(scores)
    return ids[np.lexsort((ids,-scores))]
