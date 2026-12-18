"""Stage-separated recommendation pipeline. Test labels are never passed to fit/recommend."""
import numpy as np
import pandas as pd
from .data import known
from .i2i import ItemIndex
from .ranking import booster, metrics, rank


class Pipeline:
    def __init__(self,users,catalog,meta,seed=42,neighbors=25,M=100,encoder="lsa"):
        self.users=users; self.I=ItemIndex(users,catalog,meta,seed,neighbors)
        self.M=M; self.seed=seed; self.n=len(catalog)
        lengths=[len(self.I.lists[a]) for a in range(self.n)]
        self.ptr=np.r_[0,np.cumsum(lengths)]
        self.a=np.repeat(np.arange(self.n),lengths)
        self.b=np.concatenate([self.I.lists[a] for a in range(self.n)])
        self.base=np.concatenate([self.I.retrieval[a] for a in range(self.n)])
        F=self.I.features(self.a,self.b)
        labels,valid=self.I.labels(self.a,self.b,seed,encoder=encoder)
        # Disjoint undirected pair groups: 70% model / 10% threshold / 20% reporting.
        lo=np.minimum(self.a,self.b).astype(np.int64)
        hi=np.maximum(self.a,self.b).astype(np.int64)
        h=((lo*73856093+hi*19349663+seed)%1009)%10
        folds=((lo*83492791+hi*19349669+seed)%10007)%3
        tr=(h<7)&valid; tune=(h==7)&valid; va=(h>=8)&valid
        # OOF for training pairs, averaged predictions on untouched tune/report pairs.
        p=np.zeros(len(labels),dtype=np.float32); outside=h>=7
        for fold in range(3):
            use=tr&(folds!=fold)
            model=booster(F[use],labels[use],seed+fold)
            pred=(h<7)&(folds==fold)
            p[pred]=model.predict_proba(F[pred])[:,1]
            p[outside]+=model.predict_proba(F[outside])[:,1]/3
        y=labels[tune]; s=p[tune]
        if not len(y) or len(np.unique(y))!=2 or len(np.unique(labels[va]))!=2:
            raise ValueError("Insufficient held-out weak labels; increase catalog or inspect text.")
        def f1(t):
            pred=s>=t; tp=(pred&(y==1)).sum()
            return 2*tp/max(1,pred.sum()+y.sum())
        self.threshold=float(max(np.linspace(.05,.95,19),key=f1))
        self.rel=p
        self.keep=p>=self.threshold
        self.label=labels; self.labeled=valid
        self.pair_validation_mask=va
        self.pair_validation=pd.DataFrame({"label":labels[va],"score":p[va]})
        self.pair_counts={"training":int(tr.sum()),"threshold":int(tune.sum()),"report":int(va.sum()),
                          "all_edges":len(labels),"unlabeled":int((~valid).sum())}
        self.edge=[np.arange(self.ptr[a],self.ptr[a+1]) for a in range(self.n)]
        self.filtered=[e[self.keep[e]] for e in self.edge]
        self.features=np.column_stack([F,self.base,self.rel])
        self.attr_train_n=0
        # Fit attraction on observed A, anchors strictly from H.
        X,y=self._pair_examples("A",("H",))
        self.attr_train_n=len(y)
        self.attr_train_positive=int(np.sum(y))
        self.attr=booster(self.features[X],y,seed)
        self.attr_scores=np.zeros(len(self.rel),dtype=np.float32)
        self.attr_scores[self.keep]=self.attr.predict_proba(self.features[self.keep])[:,1]
        # Fit final ranking on later R, using H+A as the available history.
        X=[]; y=[]
        for u in users:
            ids,feat=self.candidates(known(u,"H","A"),True)
            held={self.I.idx[i]:r for i,r in u["R"].items() if i in self.I.idx}
            for j,b in enumerate(ids):
                if b in held:
                    X.append(feat[j]); y.append(held[b])
        self.rank_train_n=len(y); self.rank_train_positive=int(np.sum(y))
        X=np.asarray(X,dtype=np.float32)
        self.ranker=booster(X,y,seed+7)
        self.ranker_no_content=booster(X[:,:-1],y,seed+7)
        self.pop_order=rank(np.arange(self.n),self.I.pop)

    def history(self,history):
        seen={self.I.idx[i] for i in history if i in self.I.idx}
        anchors=[self.I.idx[i] for i,r in history.items() if r==1 and i in self.I.idx]
        return sorted(anchors),seen

    def _pair_examples(self,split,parts):
        ids=[]; y=[]
        for u in self.users:
            anchors,_=self.history(known(u,*parts))
            obs={self.I.idx[i]:r for i,r in u[split].items() if i in self.I.idx}
            for a in anchors:
                for e in self.filtered[a]:
                    b=self.b[e]
                    if b in obs:
                        ids.append(e); y.append(obs[b])
        return np.asarray(ids,dtype=int),np.asarray(y,dtype=np.int8)

    def candidates(self,hist,filtered=True):
        anchors,seen=self.history(hist)
        if not anchors:
            return np.empty(0,dtype=int),np.empty((0,10),dtype=np.float32)
        lists=self.filtered if filtered else self.edge
        e=np.concatenate([lists[a] for a in anchors])
        mask=np.ones(self.n,dtype=bool)
        mask[list(seen)]=False
        e=e[mask[self.b[e]]]
        if not len(e):
            return np.empty(0,dtype=int),np.empty((0,10),dtype=np.float32)
        b=self.b[e]
        count=np.bincount(b,minlength=self.n)
        retrieve=np.bincount(b,weights=self.base[e],minlength=self.n)
        ids=np.flatnonzero(count)
        ids=rank(ids,retrieve[ids])[:self.M]
        def aggregate(scores):
            values=scores[e]
            mx=np.zeros(self.n,dtype=np.float32)
            np.maximum.at(mx,b,values)
            avg=np.bincount(b,weights=values,minlength=self.n)[ids]/count[ids]
            return mx[ids],avg
        rm,ra=aggregate(self.rel); am,aa=aggregate(self.attr_scores)
        content=self.I.content.score(anchors,ids)
        feat=np.column_stack([rm,ra,am,aa,np.log1p(count[ids]),retrieve[ids],
            np.log1p(self.I.pop[ids]),self.I.rate[ids],np.full(len(ids),np.log1p(len(seen))),content])
        return ids,feat.astype(np.float32)

    def targets(self,history,heldout):
        return {self.I.idx[i] for i,r in heldout.items() if r==1 and i in self.I.idx and i not in history}

    def target_report(self,parts,heldout):
        stats={"users":len(self.users),"positive_total":0,"outside_catalog":0,
               "already_known":0,"without_anchor":0,"eligible_targets":0,
               "users_without_targets":0,"users_without_anchor":0,"evaluated_users":0}
        targets={}
        for u in self.users:
            hist=known(u,*parts); h=heldout[u["uid"]]
            positive={i for i,r in h.items() if r==1}
            inside=positive&self.I.idx.keys()
            novel=inside-hist.keys()
            stats["positive_total"]+=len(positive)
            stats["outside_catalog"]+=len(positive-inside)
            stats["already_known"]+=len(inside-novel)
            if not novel:
                stats["users_without_targets"]+=1
                continue
            if not self.history(hist)[0]:
                stats["users_without_anchor"]+=1
                stats["without_anchor"]+=len(novel)
                continue
            targets[u["uid"]]={self.I.idx[i] for i in novel}
            stats["eligible_targets"]+=len(novel)
            stats["evaluated_users"]+=1
        assert stats["positive_total"]==sum(stats[k] for k in ("outside_catalog","already_known","without_anchor","eligible_targets"))
        return targets,stats

    def relevance_report(self):
        val={u["uid"]:u["V"] for u in self.users}
        targets,stats=self.target_report(("H","A","R"),val)
        d=self.pair_validation
        selected=d.score>=self.threshold
        report=pd.DataFrame({"before":[d.label.mean(),np.diff(self.ptr).mean(),len(d)],
                             "after":[d.loc[selected,"label"].mean(),np.mean([len(x) for x in self.filtered]),selected.sum()]},
                            index=["related_fraction_heldout_pairs","mean_list_length","labeled_heldout_pairs"])
        if not targets:
            raise ValueError("No validation targets")
        for name,filtered in (("before",False),("after",True)):
            recalls=[]; lengths=[]
            for u in self.users:
                t=targets.get(u["uid"])
                if not t: continue
                ids,_=self.candidates(known(u,"H","A","R"),filtered)
                recalls.append(len(set(ids)&t)/len(t))
                lengths.append(len(ids))
            report.loc[f"Recall@{self.M}",name]=np.mean(recalls)
            report.loc["mean_user_candidates",name]=np.mean(lengths)
        return report,stats

    def attraction_report(self):
        rows=[]; all_groups=0
        for u in self.users:
            anchors,_=self.history(known(u,"H","A","R"))
            obs={self.I.idx[i]:r for i,r in u["V"].items() if i in self.I.idx}
            for a in anchors:
                all_groups+=1
                e=np.array([e for e in self.filtered[a] if self.b[e] in obs],dtype=int)
                b=self.b[e]; t={j for j in b if obs[j]==1}
                if not t: continue
                rows.append([u["uid"],a,len(b),len(t),metrics(rank(b,self.rel[e]),t)[0],
                             metrics(rank(b,self.attr_scores[e]),t)[0]])
        df=pd.DataFrame(rows,columns=["user","anchor","observed","positive","relevance","attractiveness"])
        return df,all_groups

    def _complete(self,items,seen,k=10):
        result=[]; used=set(seen)
        for source in (items,self.pop_order):
            for i in source:
                i=int(i)
                if i not in used:
                    used.add(i); result.append(i)
                    if len(result)==k: return result
        return result

    def recommend(self,hist):
        _,seen=self.history(hist)
        raw,rawf=self.candidates(hist,False)
        ids,f=self.candidates(hist,True)
        score=self.ranker.predict_proba(f)[:,1] if len(ids) else []
        score0=self.ranker_no_content.predict_proba(f[:,:-1])[:,1] if len(ids) else []
        ordered={"Popularity":self.pop_order,
                 "i2i before filter":rank(raw,rawf[:,0]),
                 "i2i relevance":rank(ids,f[:,0]),
                 "i2i attractiveness":rank(ids,f[:,2]),
                 "Boosting without Content ALS":rank(ids,score0),
                 "Boosting + Content ALS":rank(ids,score)}
        return {name:self._complete(L,seen) for name,L in ordered.items()},len(ids)

    def predict_all(self,parts=("H","A","R","V")):
        predictions={}; pool_sizes={}
        for u in self.users:
            uid=u["uid"]; hist=known(u,*parts)
            predictions[uid],pool_sizes[uid]=self.recommend(hist)
            seen={self.I.idx[i] for i in hist if i in self.I.idx}
            for pred in predictions[uid].values():
                assert len(pred)==min(10,self.n-len(seen))
                assert len(pred)==len(set(pred)) and not seen.intersection(pred)
        return predictions,pool_sizes

    def evaluate(self,predictions,tests,parts=("H","A","R","V")):
        targets,stats=self.target_report(parts,tests)
        rows=[]
        for uid,t in targets.items():
            for method,L in predictions[uid].items():
                nd,rec=metrics(L,t)
                rows.append((uid,method,nd,rec,len(L)))
        return pd.DataFrame(rows,columns=["user","method","NDCG@10","Recall@10","length"]),stats

    def example(self):
        for a in range(self.n):
            e=self.edge[a]; kept=self.filtered[a]; dropped=e[~self.keep[e]]
            if len(dropped)==0 or len(kept)<2: continue
            r=rank(kept,self.rel[kept]); t=rank(kept,self.attr_scores[kept])
            if np.array_equal(r,t): continue
            rows=[]
            for idx in list(r[:5])+[int(j) for j in t[:3] if j not in r[:5]]+list(dropped[:3]):
                b=self.b[idx]
                ar=np.flatnonzero(t==idx); rr=np.flatnonzero(r==idx)
                rows.append({"anchor":self.I.titles[a],"candidate":self.I.titles[b],
                 "relevance":self.rel[idx],"kept":bool(self.keep[idx]),"weak_label":int(self.label[idx]) if self.labeled[idx] else None,
                 "attractiveness":self.attr_scores[idx] if self.keep[idx] else np.nan,
                 "rank_relevance":int(rr[0]+1) if len(rr) else None,
                 "rank_attraction":int(ar[0]+1) if len(ar) else None})
            return pd.DataFrame(rows)
        return pd.DataFrame()
