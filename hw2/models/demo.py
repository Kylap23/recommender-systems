"""Artificial Zen-like CSV fixture. Never use as real experiment results."""
import csv
import gzip
from pathlib import Path
import numpy as np


def make_demo(root,seed=42):
    root=Path(root); root.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(seed)
    topics=[
        ("спорт футбол матч","команда игрок тренировка гол стадион турнир"),
        ("кухня рецепт овощи","блюдо салат готовить ужин помидор кастрюля"),
        ("наука космос планета","телескоп орбита звезда астронавт вселенная"),
        ("музыка концерт песни","оркестр мелодия артист гитара альбом"),
        ("путешествия море город","отель маршрут поезд пляж отпуск"),
        ("технологии компьютер смартфон","процессор экран программа устройство сеть")]
    suffix=["новости","обзор","советы","история","мнение"]
    with gzip.open(root/"item_meta.gz","wt",encoding="utf-8",newline="") as f:
        writer=csv.writer(f); writer.writerow(["index","itemId","title","text"])
        for i in range(180):
            title,body=topics[i//30]
            other=topics[(i//30+1)%6][1].split()
            # Related documents have some overlapping but not identical text.
            text=body+" "+title+" "+suffix[i%5]+" "+str(rng.choice(other))
            writer.writerow([i,str(i),title+" "+suffix[i%5]+" "+str(i),text])
    with gzip.open(root/"user_ratings.gz","wt",encoding="utf-8",newline="") as f:
        writer=csv.writer(f); writer.writerow(["index","userId","trainRatings","testRatings"])
        for u in range(420):
            t=u%6; ids=rng.choice(180,85,replace=False)
            ratings={str(i):int(rng.random()<(.78 if i//30==t else .17)) for i in ids}
            writer.writerow([u,str(u),str(dict(list(ratings.items())[:70])),str(dict(list(ratings.items())[70:]))])
    return root
