"""Streaming Zen CSV reader, reproducible train-only selection and split."""
import ast
import csv
import gzip
import json
import shutil
import tarfile
from collections import Counter
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import pandas as pd

URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
FILES = ("user_ratings.gz", "item_meta.gz")


def prepare(root="data", download=False):
    """Accept extracted files, a local tar.gz, or optionally download."""
    root = Path(root)
    for folder in (root, root / "zen_dataset"):
        if all((folder / f).is_file() for f in FILES):
            return folder
    archive = root / "zen_dataset.tar.gz"
    if not archive.exists():
        if not download:
            raise FileNotFoundError(f"Place the archive in {archive} or extract the two gzip files. See DATA.md.")
        root.mkdir(parents=True, exist_ok=True)
        part = root / "zen_dataset.tar.gz.part"
        with urlopen(URL, timeout=120) as source, part.open("wb") as target:
            shutil.copyfileobj(source, target)
        part.replace(archive)
    # Copy only the expected regular files; do not extract arbitrary archive paths.
    folder = root / "zen_dataset"
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive, "r:gz") as tar:
        for name in FILES:
            matches = [m for m in tar.getmembers() if m.isfile() and Path(m.name).name == name]
            if len(matches) != 1:
                raise ValueError(f"Expected exactly one {name} in the archive")
            part = folder / (name + ".part")
            with tar.extractfile(matches[0]) as source, part.open("wb") as target:
                shutil.copyfileobj(source, target)
            part.replace(folder / name)
    return folder


def _csv(path):
    csv.field_size_limit(2**30)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source)
        header = next(reader, None)
        if header is None or len(header) < 4:
            raise ValueError(f"Invalid CSV header in {path}: {header}")
        for row in reader:
            if row:
                if len(row) != len(header):
                    raise ValueError(f"Malformed CSV row at line {reader.line_num} in {path}")
                yield header, row


def _column(header, aliases, fallback):
    cleaned = ["".join(c for c in h.lower() if c.isalnum()) for h in header]
    return next((cleaned.index(x) for x in aliases if x in cleaned), fallback)


def user_rows(folder, test=False):
    for header, row in _csv(Path(folder) / "user_ratings.gz"):
        uid = _column(header, ("userid", "user", "uid"), 1)
        idx = _column(header, ("testratings",) if test else ("trainratings",), 3 if test else 2)
        yield row[uid], row[idx]


def parse_ratings(field):
    # Zen uses Python-style quoted dictionaries. Fast JSON path for scalar values.
    try:
        x = json.loads(field.replace("'", '"'))
    except (ValueError, TypeError):
        x = ast.literal_eval(field)
    if not isinstance(x, dict):
        raise ValueError("Ratings cell must be a dictionary")
    if all(isinstance(v, (int, float, bool)) and v in (0, 1) for v in x.values()):
        return x, None
    ratings, times = {}, {}
    for item, value in x.items():
        timestamp = None
        if isinstance(value, dict):
            timestamp = next((value[k] for k in ("timestamp", "time", "ts", "date") if k in value), None)
            value = next((value[k] for k in ("rating", "value", "label", "score") if k in value), None)
        if value not in (0, 1):
            raise ValueError(f"Non-binary rating for item {item}")
        item = str(item)
        ratings[item] = int(value)
        if timestamp is not None:
            times[item] = timestamp
    if times and len(times) != len(ratings):
        raise ValueError("Partially missing timestamps; cannot safely order this user")
    return ratings, times or None


def split_train(ratings, times, rng):
    ids = sorted(ratings)
    if times:
        try:
            values = [float(times[i]) for i in ids]
        except (ValueError, TypeError):
            values = [pd.Timestamp(times[i]).value for i in ids]
        ids = [ids[j] for j in np.argsort(values, kind="stable")]
    else:
        rng.shuffle(ids)
    n = len(ids)
    a, b, c = np.rint(n * np.array([.60, .75, .85])).astype(int)
    cuts = (0, a, b, c, n)
    return [{i: int(ratings[i]) for i in ids[l:r]} for l, r in zip(cuts[:-1], cuts[1:])]


def read_meta(folder, wanted, chars=1500):
    meta = {}
    for header, row in _csv(Path(folder) / "item_meta.gz"):
        key = row[_column(header, ("itemid", "item", "articleid", "key"), 1)]
        if key in wanted:
            title = row[_column(header, ("title", "name", "headline"), 2)].strip()
            body = row[_column(header, ("body", "text", "content", "description"), 3)].strip()[:chars]
            meta[key] = (title, body)
    return meta


def load(folder, max_users=2500, seed=42, min_train=10, max_items=4000):
    rng = np.random.default_rng(seed)
    selected, all_items = [], set()
    eligible, n_users, n_train, n_pos = 0, 0, 0, 0
    for uid, field in user_rows(folder):
        tr, times = parse_ratings(field)
        n_users += 1
        n_train += len(tr)
        positives = sum(tr.values())
        n_pos += positives
        all_items.update(tr)
        if len(tr) < min_train or positives < 2:
            continue
        eligible += 1
        rec = (uid, tr, times)
        if len(selected) < max_users:
            selected.append(rec)
        else:
            j = int(rng.integers(eligible))
            if j < max_users:
                selected[j] = rec

    users, modes = [], Counter()
    for uid, tr, times in sorted(selected, key=lambda x: x[0]):
        h, a, r, v = split_train(tr, times, rng)
        modes["time" if times else "random"] += 1
        users.append(dict(uid=uid, H=h, A=a, R=r, V=v))
    if len({u["uid"] for u in users}) != len(users):
        raise ValueError("Duplicate user ids")
    pop = Counter(i for u in users for i, rating in u["H"].items() if rating == 1)
    catalog = sorted(sorted(pop, key=lambda i: (-pop[i], i))[:max_items])
    available = set(catalog)
    before_anchor = list(users)
    users = [u for u in users if any(r == 1 and i in available for i, r in u["H"].items())]
    if len(users) < 3 or len(catalog) < 11:
        raise ValueError("Not enough users/items with historical likes; increase sample size")
    # Keep the original sampled users' train ratings intact. Restrict only the candidate catalog.
    def statistics(us, restrict=False):
        items = set()
        total = positives = active = 0
        for u in us:
            tr = known(u, "H", "A", "R", "V")
            if restrict:
                tr = {i:r for i,r in tr.items() if i in available}
            items.update(tr)
            total += len(tr)
            positives += sum(tr.values())
            active += bool(tr)
        return [active, len(items), total, positives]
    stats = pd.DataFrame(
        [[n_users,len(all_items),n_train,n_pos],statistics(before_anchor),statistics(users),statistics(users,True)],
        index=["All trainRatings", "Sample before anchor rule", "Selected users", "Selected users / catalog"],
        columns=["users","items","ratings","positive"])
    meta = read_meta(folder, available)
    if not any(t or b for t,b in meta.values()):
        raise ValueError("No matching article text. Verify the Zen CSV format.")
    return users, catalog, meta, stats, dict(modes)


def known(user, *parts):
    return {i:r for p in parts for i,r in user[p].items()}


def load_test(folder, uids):
    """Call only after producing recommendations. Keep every original test rating of selected users."""
    wanted = set(uids)
    tests = {}
    for uid, field in user_rows(folder, test=True):
        if uid in wanted:
            if uid in tests:
                raise ValueError(f"Duplicate test user {uid}")
            tests[uid] = parse_ratings(field)[0]
    if set(tests) != wanted:
        raise ValueError(f"Missing test rows: {len(wanted - set(tests))}")
    return tests
