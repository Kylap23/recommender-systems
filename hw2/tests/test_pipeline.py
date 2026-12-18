import gzip
import csv
import tempfile
import unittest
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

from models.data import load, load_test, split_train, known, parse_ratings
from models.demo import make_demo
from models.als import ContentALS
from models.ranking import metrics
from models.pipeline import Pipeline


class ZenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp=tempfile.TemporaryDirectory()
        cls.folder=make_demo(Path(cls.tmp.name))
        cls.users,cls.cat,cls.meta,_,_=load(cls.folder,max_users=420,max_items=180)
        with threadpool_limits(limits=1):
            cls.model=Pipeline(cls.users,cls.cat,cls.meta,neighbors=15,M=50)
            cls.predictions,_=cls.model.predict_all()
        cls.test=load_test(cls.folder,cls.predictions)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_split_disjoint_and_chronological(self):
        ratings={str(i):i%2 for i in range(20)}
        times={k:int(k) for k in ratings}
        parts=split_train(ratings,times,np.random.default_rng(42))
        self.assertEqual([len(x) for x in parts],[12,3,2,3])
        self.assertEqual({k:v for p in parts for k,v in p.items()},ratings)
        self.assertEqual(sum(len(x) for x in parts),len(ratings))
        for left,right in zip(parts[:-1],parts[1:]):
            self.assertLess(max(map(int,left)),min(map(int,right)))

    def test_csv_and_ratings(self):
        self.assertEqual(parse_ratings("{'a': 0, 'b': 1}")[0],{"a":0,"b":1})
        self.assertEqual(set(self.test),{u["uid"] for u in self.users})
        for u in self.users:
            self.assertNotIn("test",u)

    def test_no_test_access_during_load(self):
        # Even an invalid test field is not parsed when loading model-training inputs.
        with tempfile.TemporaryDirectory() as d:
            folder=make_demo(Path(d))
            path=folder/"user_ratings.gz"
            with gzip.open(path,"rt",encoding="utf-8",newline="") as f:
                rows=list(csv.reader(f))
            for row in rows[1:]: row[3]="not parseable"
            with gzip.open(path,"wt",encoding="utf-8",newline="") as f:
                csv.writer(f).writerows(rows)
            users,cat,_,_,_=load(folder,max_users=420,max_items=180)
            self.assertEqual(users,self.users)
            self.assertEqual(cat,self.cat)
            with self.assertRaises((ValueError,SyntaxError)):
                load_test(folder,[u["uid"] for u in users])

    def test_recommendations(self):
        for u in self.users:
            seen={self.model.I.idx[i] for i in known(u,"H","A","R","V") if i in self.model.I.idx}
            for p in self.predictions[u["uid"]].values():
                self.assertEqual(len(p),10)
                self.assertEqual(len(set(p)),10)
                self.assertFalse(seen.intersection(p))
        report,stats=self.model.evaluate(self.predictions,self.test)
        self.assertEqual(report.groupby("method").user.nunique().nunique(),1)
        self.assertTrue(report[["NDCG@10","Recall@10"]].to_numpy().min()>=0)
        self.assertTrue(report[["NDCG@10","Recall@10"]].to_numpy().max()<=1+1e-10)
        self.assertEqual(stats["positive_total"],sum(stats[k] for k in ("outside_catalog","already_known","without_anchor","eligible_targets")))

    def test_metrics_missing_target(self):
        nd,rec=metrics([1,4,3],{1,2})
        self.assertAlmostEqual(rec,.5)
        self.assertAlmostEqual(nd,1/(1+1/np.log2(3)))

    def test_content_als(self):
        E=np.eye(2)
        m=ContentALS(E,alpha=20,reg=.1)
        score=m.score([0],[0,1])
        self.assertGreater(score[0],score[1])
        np.testing.assert_array_equal(m.items,E)

    def test_candidate_budget_and_group_comparison(self):
        result,_=self.model.relevance_report()
        self.assertTrue((result.loc["mean_user_candidates"]<=self.model.M).all())
        self.assertLessEqual(result.loc["mean_list_length","after"],result.loc["mean_list_length","before"])
        a,groups=self.model.attraction_report()
        self.assertGreater(groups,0); self.assertGreater(len(a),0)
        self.assertTrue((a.positive<=a.observed).all())


if __name__=="__main__":
    unittest.main()
