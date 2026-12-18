"""Three independent item neighborhoods plus pair features and weak text labels."""
import re
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from .als import implicit_als, ContentALS


def tfidf(texts, **params):
    return TfidfVectorizer(dtype=np.float32, sublinear_tf=True, **params).fit_transform(texts)


def encode(matrix, dim, seed):
    n = min(dim,matrix.shape[1]-1,matrix.shape[0]-1)
    if n < 1:
        return normalize(matrix.toarray())
    return normalize(TruncatedSVD(n_components=n,random_state=seed,n_iter=5).fit_transform(matrix))


def pair_dot(z, a, b, batch=8192):
    out = np.empty(len(a), dtype=np.float32)
    for p in range(0,len(a),batch):
        sl = slice(p,p+batch)
        x,y = z[a[sl]],z[b[sl]]
        out[sl] = (np.asarray(x.multiply(y).sum(axis=1)).ravel() if sparse.issparse(x)
                   else np.einsum("ij,ij->i",x,y))
    return np.clip(out,-1,1)


class ItemIndex:
    def __init__(self,users,catalog,meta,seed=42,neighbors=25):
        self.ids=catalog; self.idx={i:k for k,i in enumerate(catalog)}
        n=len(catalog)
        entries=[(j,self.idx[i],r) for j,u in enumerate(users)
                 for i,r in u["H"].items() if i in self.idx]
        rr,cc,values=map(np.asarray,zip(*entries))
        pos=values==1
        R=sparse.csr_matrix((np.ones(pos.sum()),(rr[pos],cc[pos])),shape=(len(users),n))
        self.pop=np.asarray(R.sum(axis=0)).ravel()
        self.views=np.bincount(cc,minlength=n)
        self.rate=(self.pop+10*self.pop.sum()/max(1,self.views.sum()))/(self.views+10)
        self.graph=normalize(R.T.tocsr())
        self.latent=implicit_als(R,seed=seed)
        self.titles=[meta.get(i,("",""))[0] for i in catalog]
        self.bodies=[meta.get(i,("",""))[1] for i in catalog]
        self.title_word=tfidf(self.titles,ngram_range=(1,2),max_features=30000,
                              token_pattern=r"(?u)\b\w+\b")
        self.title_char=tfidf(self.titles,analyzer="char",ngram_range=(3,5),max_features=30000)
        self.content=ContentALS(encode(self.title_word,32,seed))
        # Base retrieval combines ranks from interaction, ALS and title neighborhoods.
        self.lists={}; self.retrieval={}
        sources=(self.graph,self.latent,self.title_word)
        k=min(neighbors+1,n)
        models=[NearestNeighbors(n_neighbors=k,metric="cosine",algorithm="brute",n_jobs=1).fit(z) for z in sources]
        for start in range(0,n,128):
            end=min(start+128,n)
            blocks=[nn.kneighbors(z[start:end],return_distance=False) for nn,z in zip(models,sources)]
            for j in range(end-start):
                a=start+j
                scores={}
                for block in blocks:
                    rank=0
                    for b in block[j]:
                        b=int(b)
                        if b==a: continue
                        rank+=1
                        scores[b]=scores.get(b,0.)+1/(10+rank)
                self.lists[a]=np.array(sorted(scores,key=lambda b:(-scores[b],b)),dtype=np.int32)
                self.retrieval[a]=np.array([scores[b] for b in self.lists[a]],dtype=np.float32)

    def features(self,a,b):
        # No body-text teacher scores: model uses separate title and historical signals.
        return np.column_stack([pair_dot(self.graph,a,b),pair_dot(self.latent,a,b),
                                pair_dot(self.title_word,a,b),pair_dot(self.title_char,a,b),
                                np.log1p(self.pop[a]),np.log1p(self.pop[b]),
                                np.log1p(self.views[a]),np.log1p(self.views[b]),
                                self.rate[a],self.rate[b]]).astype(np.float32)

    def labels(self,a,b,seed,lex_min=.04,lex_strong=.18,semantic_min=.55,encoder="lsa"):
        usable=np.array([bool(t.strip()) for t in self.bodies])
        if not usable.any():
            raise ValueError("No article bodies for weak relevance labels")
        words=tfidf(self.bodies,ngram_range=(1,1),max_features=60000,
                    token_pattern=r"(?u)\b\w\w+\b")
        lexical=pair_dot(words,a,b)
        if encoder=="lsa":
            semantic=pair_dot(encode(words,64,seed),a,b)
        elif encoder=="multilingual":
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError("Install sentence-transformers for multilingual encoder") from e
            model=SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
            e=model.encode(self.bodies,batch_size=32,normalize_embeddings=True,show_progress_bar=True)
            semantic=pair_dot(e,a,b)
        else:
            raise ValueError("Unknown teacher encoder")
        mask=usable[a]&usable[b]&(np.diff(words.indptr)[a]>0)&(np.diff(words.indptr)[b]>0)
        related=(lexical>=lex_strong)|((lexical>=lex_min)&(semantic>=semantic_min))
        return related.astype(np.int8),mask
