"""Dense retrieval (bi-encoder) on Kaggle GPUs, to measure what it adds to our blocking. Kaggle script kernel.

Model intfloat/multilingual-e5-small (MIT): "query: name | address" for S1, "passage: name | address" for S2/S3,
max_len 64, fp16, mean pooling, L2-normalised; batch 1024 over all GPUs (DataParallel).
Data: the private dataset from export_dense_data.py (auto-found under /kaggle/input).
Per split (train first, then test) and country:
  1. embeddings of all S1 and all S2/S3 -> <out>/emb/<split>_<s1|s23>_<country>.npy (float16, file order within
     the country); existing files (in <out>/emb or any /kaggle/input/**/emb) are reused (resume)
  2. forward: each S1 (test: all; train: sampled S1 only) -> top-10 S2/S3 of its country
     reverse: each S2/S3 -> top-3 S1 over ALL S1 of its country (train: pairs kept for sampled S1 only)
     exact inner product: faiss-gpu if available, else chunked torch matmul + top-k on every GPU
  3. cosine of every kept pair ({split}_kept_pairs.parquet)
Outputs (in <out>): dense_pairs_<split>.parquet (s1_id, cand_id, dense_cos, rank_fwd, rank_rev; rank 0 = not in
that direction's top-k) and dense_cos_existing_<split>.parquet (s1_id, cand_id, dense_cos; NaN if an id is unknown).
Throughput and ETA are logged every minute. DENSE_SMOKE=N: N S1 and 5N S2/S3 per split and country (CPU test)."""
import argparse
import glob
import os
import shutil
import threading
import time

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
T0 = time.time()


def log(m):
    print(f"[{(time.time() - T0) / 60:7.1f} min] {m}", flush=True)


def find_data(d):
    if d:
        return d
    hits = glob.glob("/kaggle/input/**/sampled_s1.parquet", recursive=True)
    if not hits:
        raise SystemExit("dataset not found under /kaggle/input (attach asithasrithar/amazon-ml-dense-data)")
    return os.path.dirname(hits[0])


class Pool(torch.nn.Module):
    """Mean pooling over the attention mask + L2 normalisation (returns one tensor, so DataParallel gathers it)."""

    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, input_ids, attention_mask):
        h = self.m(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        w = attention_mask.unsqueeze(-1).float()
        e = (h.float() * w).sum(1) / w.sum(1).clamp(min=1.0)
        return F.normalize(e, dim=-1)


class Batches(torch.utils.data.Dataset):
    def __init__(self, texts, order, bs, tok, max_len):
        self.texts, self.order, self.bs, self.tok, self.max_len = texts, order, bs, tok, max_len

    def __len__(self):
        return (len(self.order) + self.bs - 1) // self.bs

    def __getitem__(self, i):
        idx = self.order[i * self.bs:(i + 1) * self.bs]
        enc = self.tok([self.texts[j] for j in idx], max_length=self.max_len, truncation=True, padding=True,
                       return_tensors="pt")
        return i, enc["input_ids"], enc["attention_mask"]


class Job:
    def __init__(self, a):
        self.a = a
        self.out = a.out
        self.emb_dir = os.path.join(a.out, "emb")
        self.part_dir = os.path.join(a.out, "parts")
        os.makedirs(self.emb_dir, exist_ok=True)
        os.makedirs(self.part_dir, exist_ok=True)
        self.ngpu = torch.cuda.device_count()
        self.devs = [torch.device(f"cuda:{i}") for i in range(self.ngpu)] or [torch.device("cpu")]
        log(f"device(s) {self.devs}; GPUs {[torch.cuda.get_device_name(i) for i in range(self.ngpu)]}")
        try:
            from huggingface_hub import model_info
            info = model_info(a.model)
            cd = info.card_data
            lic = (cd.get("license") if hasattr(cd, "get") else getattr(cd, "license", None)) if cd else None
            lic = lic or [t for t in (info.tags or []) if t.startswith("license:")]
            log(f"model {a.model}: licence {lic}")
        except Exception as e:
            log(f"model {a.model}: licence check failed ({e})")
        self.data = find_data(a.data)
        log(f"data {self.data}")
        self.tok = AutoTokenizer.from_pretrained(a.model)
        self.model = None
        self.rec = {}  # (split, src) -> DataFrame entity_id, country, text
        self.sampled = set(pd.read_parquet(os.path.join(self.data, "sampled_s1.parquet")).entity_id)
        for split in ("train", "test"):
            for src, prefix in (("s1", "query: "), ("s23", "passage: ")):
                d = pd.read_parquet(os.path.join(self.data, f"{split}_{src}.parquet"))
                if a.smoke:
                    if split == "train" and src == "s1":  # smoke: sampled S1 first, so the train side is exercised
                        d = pd.concat([d[d.entity_id.isin(self.sampled)], d[~d.entity_id.isin(self.sampled)]])
                    d = d.groupby("country", group_keys=False).head(a.smoke * (1 if src == "s1" else 5))
                if a.countries:
                    d = d[d.country.isin(a.countries.split(","))]
                d = d.reset_index(drop=True)
                d["text"] = prefix + d.business_name.fillna("") + " | " + d.business_address.fillna("")
                d["nl"] = ~d.business_name.fillna("").str.contains("[A-Za-z]", regex=True)  # no Latin letter
                self.rec[(split, src)] = d[["entity_id", "country", "text", "nl"]]
                log(f"{split} {src}: {len(d)} records {d.country.value_counts().to_dict()}")
        self._restore_from_inputs()
        # embedding work list (train first) for the global ETA
        self.todo = [(s, src, c) for s in ("train", "test") for src in ("s1", "s23")
                     for c in sorted(self.rec[(s, src)].country.unique())]
        self.n_left = {k: int((self.rec[k[:2]].country == k[2]).sum()) for k in self.todo if self._find(*k) is None}
        self.rate = None
        log(f"embeddings to compute: {sum(self.n_left.values())} texts in {len(self.n_left)} files "
            f"({len(self.todo) - len(self.n_left)} files reused)")

    def _emb(self, split, src, c):
        return os.path.join(self.emb_dir, f"{split}_{src}_{c}.npy")

    def _find(self, split, src, c):
        """an existing embedding file: <out>/emb, else an attached input (read in place: no 20 GB copy)."""
        f = self._emb(split, src, c)
        return f if os.path.exists(f) else self.inp_emb.get(os.path.basename(f))

    def _restore_from_inputs(self):
        self.inp_emb = {os.path.basename(f): f for f in glob.glob("/kaggle/input/**/emb/*.npy", recursive=True)}
        if self.inp_emb:
            log(f"attached embeddings: {sorted(self.inp_emb)}")

    # ------------------------------------------------------------------ embeddings
    def _load_model(self):
        if self.model is None:
            m = AutoModel.from_pretrained(self.a.model)
            m = m.half() if self.ngpu else m
            p = Pool(m).to(self.devs[0]).eval()
            self.model = torch.nn.DataParallel(p) if self.ngpu > 1 else p
        return self.model

    def embed(self, split, src, c):
        f = self._emb(split, src, c)
        if self._find(split, src, c):
            return np.load(self._find(split, src, c), mmap_mode="r")
        model = self._load_model()
        d = self.rec[(split, src)]
        texts = d.text.values[(d.country == c).values]
        n = len(texts)
        order = np.argsort(-np.fromiter((len(t) for t in texts), dtype=np.int32, count=n), kind="stable")
        out = np.zeros((n, model.module.m.config.hidden_size if hasattr(model, "module") else model.m.config.hidden_size),
                       dtype=np.float16)
        dl = torch.utils.data.DataLoader(Batches(texts, order, self.a.batch, self.tok, self.a.max_len), batch_size=None,
                                         shuffle=False, num_workers=self.a.workers, prefetch_factor=4 if self.a.workers else None,
                                         pin_memory=self.ngpu > 0)
        t0 = last = time.time()
        done = 0
        with torch.inference_mode():
            for i, ids, mask in dl:
                e = model(ids.to(self.devs[0], non_blocking=True), mask.to(self.devs[0], non_blocking=True))
                idx = order[i * self.a.batch:(i + 1) * self.a.batch]
                out[idx] = e.half().cpu().numpy()
                done += len(idx)
                now = time.time()
                if now - last >= 60 or done == n:
                    last = now
                    rate = done / (now - t0)
                    self.rate = rate
                    rest = sum(v for k, v in self.n_left.items() if k != (split, src, c))
                    log(f"[embed {split} {src} {c}] {done}/{n} texts, {rate:.0f} texts/s, ETA this file "
                        f"{(n - done) / rate / 60:.1f} min, all embeddings {((n - done) + rest) / rate / 60:.1f} min")
        np.save(f + ".tmp.npy", out)
        os.replace(f + ".tmp.npy", f)
        self.n_left.pop((split, src, c), None)
        log(f"saved {f} ({n} x {out.shape[1]}, {time.time() - t0:.0f}s)")
        return out

    # ------------------------------------------------------------------ exact top-k search
    def topk(self, Q, X, k, tag):
        k_eff = min(k, len(X))
        try:
            import faiss
            if faiss.get_num_gpus() > 0:
                return self._topk_faiss(faiss, Q, X, k, k_eff, tag)
        except Exception as e:  # not installed / no GPU build / failed -> torch
            log(f"[{tag}] faiss-gpu unavailable ({type(e).__name__}: {e}); torch matmul")
        return self._topk_torch(Q, X, k, k_eff, tag)

    def _topk_faiss(self, faiss, Q, X, k, k_eff, tag):
        index = faiss.index_cpu_to_all_gpus(faiss.IndexFlatIP(X.shape[1]))
        for a in range(0, len(X), 1_000_000):
            index.add(np.ascontiguousarray(X[a:a + 1_000_000], dtype=np.float32))
        V = np.full((len(Q), k), -np.inf, dtype=np.float32)
        I = np.full((len(Q), k), -1, dtype=np.int64)
        t0 = last = time.time()
        for a in range(0, len(Q), 65536):
            v, i = index.search(np.ascontiguousarray(Q[a:a + 65536], dtype=np.float32), k_eff)
            V[a:a + len(v), :k_eff], I[a:a + len(v), :k_eff] = v, i
            if time.time() - last >= 60:
                last = time.time()
                self._search_log(tag, a + len(v), len(Q), t0)
        del index
        log(f"[{tag}] faiss-gpu: {len(Q)} queries x {len(X)} ({time.time() - t0:.0f}s)")
        return V, I

    def _search_log(self, tag, done, n, t0):
        rate = done / max(time.time() - t0, 1e-9)
        log(f"[{tag}] {done}/{n} queries, {rate:.0f} queries/s, ETA {(n - done) / rate / 60:.1f} min")

    def _topk_torch(self, Q, X, k, k_eff, tag):
        V = np.full((len(Q), k), -np.inf, dtype=np.float32)
        I = np.full((len(Q), k), -1, dtype=np.int64)
        dt = torch.float16 if self.ngpu else torch.float32
        Xs = [torch.from_numpy(np.asarray(X)).to(d, dt) for d in self.devs]
        bq, bi = self.a.q_block, self.a.i_block
        blocks = list(range(0, len(Q), bq))
        done = [0]
        lock = threading.Lock()
        err = []

        def work(w):
            try:
                d, Xd = self.devs[w], Xs[w]
                with torch.inference_mode():
                    for a in blocks[w::len(self.devs)]:
                        q = torch.from_numpy(np.asarray(Q[a:a + bq])).to(d, dt)
                        bv = bix = None
                        for j in range(0, len(Xd), bi):
                            s = q @ Xd[j:j + bi].T
                            v, i = s.topk(min(k_eff, s.shape[1]), dim=1)
                            i = i + j
                            if bv is not None:
                                v, pos = torch.cat([bv, v], 1).topk(k_eff, dim=1)
                                i = torch.cat([bix, i], 1).gather(1, pos)
                            bv, bix = v, i
                        V[a:a + len(q), :k_eff] = bv.float().cpu().numpy()
                        I[a:a + len(q), :k_eff] = bix.cpu().numpy()
                        with lock:
                            done[0] += len(q)
            except Exception as e:
                err.append(e)

        th = [threading.Thread(target=work, args=(w,)) for w in range(len(self.devs))]
        t0 = time.time()
        for t in th:
            t.start()
        last = t0
        while any(t.is_alive() for t in th):
            time.sleep(1)
            if time.time() - last >= 60:
                last = time.time()
                self._search_log(tag, done[0], len(Q), t0)
        for t in th:
            t.join()
        if err:
            raise err[0]
        del Xs
        torch.cuda.empty_cache() if self.ngpu else None
        log(f"[{tag}] torch top-{k}: {len(Q)} queries x {len(X)} ({time.time() - t0:.0f}s)")
        return V, I

    # ------------------------------------------------------------------ per split / country
    def pairs(self, split, c):
        part = os.path.join(self.part_dir, f"dense_pairs_{split}_{c}.parquet")
        if os.path.exists(part):
            return part
        d1, d23 = self.rec[(split, "s1")], self.rec[(split, "s23")]
        ids1 = d1.entity_id.values[(d1.country == c).values]
        ids23 = d23.entity_id.values[(d23.country == c).values]
        E1, E23 = self.embed(split, "s1", c), self.embed(split, "s23", c)
        if split == "train":
            q1 = np.flatnonzero(np.fromiter((x in self.sampled for x in ids1), dtype=bool, count=len(ids1)))
        else:
            q1 = np.arange(len(ids1))
        Vf, If = self.topk(E1[q1] if len(q1) < len(ids1) else E1, E23, self.a.k_fwd, f"fwd {split} {c}")
        Vr, Ir = self.topk(E23, E1, self.a.k_rev, f"rev {split} {c}")
        n23 = len(ids23)
        kf = self.a.k_fwd
        ok = If >= 0
        fw = pd.DataFrame({"key": (np.repeat(q1, kf).astype(np.int64) * n23 + If.ravel())[ok.ravel()],
                           "cos_f": Vf.ravel()[ok.ravel()],
                           "rank_fwd": np.tile(np.arange(1, kf + 1, dtype=np.int8), len(q1))[ok.ravel()]})
        kr = self.a.k_rev
        ok = Ir >= 0
        s1r = Ir.ravel()
        keep = ok.ravel()
        if split == "train":
            is_s = np.zeros(len(ids1), dtype=bool)
            is_s[q1] = True
            keep &= is_s[np.where(s1r >= 0, s1r, 0)]
        rv = pd.DataFrame({"key": (s1r.astype(np.int64) * n23 + np.repeat(np.arange(n23, dtype=np.int64), kr))[keep],
                           "cos_r": Vr.ravel()[keep],
                           "rank_rev": np.tile(np.arange(1, kr + 1, dtype=np.int8), n23)[keep]})
        m = fw.merge(rv, on="key", how="outer")
        s1i, ci = m.key.values // n23, m.key.values % n23
        t = pa.table({"s1_id": ids1[s1i], "cand_id": ids23[ci],
                      "dense_cos": m.cos_f.fillna(m.cos_r).values.astype(np.float32),
                      "rank_fwd": m.rank_fwd.fillna(0).values.astype(np.int8),
                      "rank_rev": m.rank_rev.fillna(0).values.astype(np.int8)})
        pq.write_table(t, part + ".tmp", compression="zstd")
        os.replace(part + ".tmp", part)
        log(f"[{split} {c}] dense pairs {t.num_rows} (fwd {len(fw)}, rev {len(rv)}, both {int(m.cos_f.notna().sum() + m.cos_r.notna().sum() - len(m))}) "
            f"for {len(q1)} query S1 -> {part}")
        return part

    def pairs_nl(self, split, c):
        """Second pass for names without a Latin letter (--nonlatin): forward top-K_FWD S2/S3 per query S1, kept at
        ranks > 10 only for non-Latin candidates; every non-Latin S2/S3 -> top-K_REV S1, kept at ranks > 3 (train:
        sampled S1). Same schema as dense_pairs (rank 0 = not in that direction)."""
        part = os.path.join(self.part_dir, f"dense_nl_pairs_{split}_{c}.parquet")
        if os.path.exists(part):
            return part
        d1, d23 = self.rec[(split, "s1")], self.rec[(split, "s23")]
        m1, m23 = (d1.country == c).values, (d23.country == c).values
        ids1, ids23, nl23 = d1.entity_id.values[m1], d23.entity_id.values[m23], d23.nl.values[m23]
        E1, E23 = self.embed(split, "s1", c), self.embed(split, "s23", c)
        n1, n23 = len(ids1), len(ids23)
        is_s = np.fromiter((x in self.sampled for x in ids1), dtype=bool, count=n1) if split == "train" else np.ones(n1, bool)
        q1 = np.flatnonzero(is_s)
        kf, kr = self.a.k_fwd, self.a.k_rev
        Vf, If = self.topk(E1[q1] if len(q1) < n1 else E1, E23, kf, f"nl fwd {split} {c}")
        rank = np.tile(np.arange(1, kf + 1, dtype=np.int16), len(q1))
        cand = If.ravel()
        ok = (cand >= 0) & (rank > 10)
        ok &= nl23[np.where(cand >= 0, cand, 0)]
        fw = pd.DataFrame({"key": (np.repeat(q1, kf).astype(np.int64) * n23 + cand)[ok], "cos_f": Vf.ravel()[ok],
                           "rank_fwd": rank[ok]})
        q23 = np.flatnonzero(nl23)
        Vr, Ir = self.topk(E23[q23], E1, kr, f"nl rev {split} {c}")
        s1r = Ir.ravel()
        rank = np.tile(np.arange(1, kr + 1, dtype=np.int16), len(q23))
        ok = (s1r >= 0) & (rank > 3)
        ok &= is_s[np.where(s1r >= 0, s1r, 0)]
        rv = pd.DataFrame({"key": (s1r.astype(np.int64) * n23 + np.repeat(q23.astype(np.int64), kr))[ok],
                           "cos_r": Vr.ravel()[ok], "rank_rev": rank[ok]})
        m = fw.merge(rv, on="key", how="outer")
        t = pa.table({"s1_id": ids1[m.key.values // n23], "cand_id": ids23[m.key.values % n23],
                      "dense_cos": m.cos_f.fillna(m.cos_r).values.astype(np.float32),
                      "rank_fwd": m.rank_fwd.fillna(0).values.astype(np.int16),
                      "rank_rev": m.rank_rev.fillna(0).values.astype(np.int16)})
        pq.write_table(t, part + ".tmp", compression="zstd")
        os.replace(part + ".tmp", part)
        log(f"[{split} {c}] non-Latin pairs {t.num_rows} (fwd ranks 11-{kf}: {len(fw)}, rev ranks 4-{kr} of "
            f"{len(q23)} non-Latin S2/S3: {len(rv)}) -> {part}")
        return part

    def existing(self, split):
        kp = pd.read_parquet(os.path.join(self.data, f"{split}_kept_pairs.parquet"))
        cos = np.full(len(kp), np.nan, dtype=np.float32)
        d1, d23 = self.rec[(split, "s1")], self.rec[(split, "s23")]
        t0 = time.time()
        for c in sorted(d1.country.unique()):
            ids1 = d1.entity_id.values[(d1.country == c).values]
            ids23 = d23.entity_id.values[(d23.country == c).values]
            a = pd.Index(ids1).get_indexer(kp.s1_id.values)
            b = pd.Index(ids23).get_indexer(kp.cand_id.values)
            r = np.flatnonzero((a >= 0) & (b >= 0))
            E1, E23 = self.embed(split, "s1", c), self.embed(split, "s23", c)
            for s in range(0, len(r), 1_000_000):
                rr = r[s:s + 1_000_000]
                cos[rr] = (np.asarray(E1[a[rr]], dtype=np.float32) * np.asarray(E23[b[rr]], dtype=np.float32)).sum(1)
            log(f"[{split} {c}] cosine of {len(r)} kept pairs ({time.time() - t0:.0f}s)")
        out = os.path.join(self.out, f"dense_cos_existing_{split}.parquet")
        pd.DataFrame({"s1_id": kp.s1_id.values, "cand_id": kp.cand_id.values, "dense_cos": cos}).to_parquet(
            out, index=False, compression="zstd")
        log(f"wrote {out}: {len(kp)} kept pairs, {int(np.isfinite(cos).sum())} with a cosine")

    def run(self):
        for split in ("train", "test"):
            countries = sorted(self.rec[(split, "s1")].country.unique())
            parts = [(self.pairs_nl if self.a.nonlatin else self.pairs)(split, c) for c in countries]
            out = os.path.join(self.out, f"dense_{'nl_' if self.a.nonlatin else ''}pairs_{split}.parquet")
            w = None
            n = 0
            for p in parts:
                t = pq.read_table(p)
                w = w or pq.ParquetWriter(out, t.schema, compression="zstd")
                w.write_table(t)
                n += t.num_rows
            w.close()
            log(f"wrote {out}: {n} pairs")
            if not self.a.nonlatin:
                self.existing(split)
        log(f"done in {(time.time() - T0) / 60:.1f} min")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--max-len", type=int, default=64)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--k-fwd", type=int, default=10)
    ap.add_argument("--k-rev", type=int, default=3)
    ap.add_argument("--q-block", type=int, default=4096)
    ap.add_argument("--i-block", type=int, default=262144)
    ap.add_argument("--smoke", type=int, default=int(os.environ.get("DENSE_SMOKE", "0")))
    ap.add_argument("--data", default="")
    ap.add_argument("--countries", default="")
    ap.add_argument("--nonlatin", action="store_true", default=os.environ.get("DENSE_NONLATIN") == "1")
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "dense_out")
    a, _ = ap.parse_known_args()
    log(f"args {vars(a)}")
    Job(a).run()


if __name__ == "__main__":
    main()
