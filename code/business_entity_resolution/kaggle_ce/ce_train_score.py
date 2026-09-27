"""Kaggle GPU cross-encoder for business entity resolution (runs as a Kaggle script kernel).

Model: a sequence-pair classifier (default intfloat/multilingual-e5-small, MIT) fine-tuned on
("S1 name | address", "candidate name | address"), max_len 96, fp16, batch 256, 1 epoch, lr 2e-5.
Folds {0,1} vs {2,3} (train.py GroupKFold folds): model A trains on {0,1} and scores {2,3}; model B the reverse,
so every train pair gets an out-of-fold score. Negatives are subsampled to 3:1 per S1 for training (at least 3 kept for
S1 without positives). Test pairs are scored by both models and averaged.

Resumable: a state file + checkpoints every 30 min in <out>/ckpt; on start it resumes from <out>/ckpt or from a
'ckpt' folder in any attached input (a previous version's output). Prints throughput and ETA from the first minute.
Outputs (in <out>): ce_<tag>_train_oof.parquet and ce_<tag>_test.parquet with s1_id, cand_id, score (probability);
the test file is written after model A already (n_models = 1) and rewritten after model B (n_models = 2).
"""
import argparse
import glob
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup


def log(m):
    print(time.strftime("%H:%M:%S"), m, flush=True)


def find_data(explicit):
    if explicit:
        return explicit
    hits = glob.glob("/kaggle/input/**/records.parquet", recursive=True)
    if not hits:
        raise SystemExit("records.parquet not found under /kaggle/input")
    return os.path.dirname(hits[0])


class Job:
    def __init__(self, a):
        self.a = a
        self.dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.out = a.out
        self.ck = os.path.join(a.out, "ckpt")
        os.makedirs(self.ck, exist_ok=True)
        self._restore_from_inputs()
        d = find_data(a.data)
        log(f"data {d}; device {self.dev}; GPUs {torch.cuda.device_count()} "
            f"{[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}")
        R = pd.read_parquet(os.path.join(d, "records.parquet"))
        self.text = dict(zip(R.entity_id.values, (R.business_name.fillna("") + " | " + R.business_address.fillna("")).values))
        del R
        self.tr = pd.read_parquet(os.path.join(d, "train_pairs.parquet"))
        self.te = pd.read_parquet(os.path.join(d, "test_pairs.parquet"))
        if a.smoke:
            rng = np.random.default_rng(0)
            s1 = rng.choice(self.tr.s1_id.unique(), a.smoke, replace=False)
            self.tr = self.tr[self.tr.s1_id.isin(s1)].reset_index(drop=True)
            self.te = self.te.iloc[: a.smoke * 5].reset_index(drop=True)
        log(f"train pairs {len(self.tr)} (positives {int(self.tr.label.sum())}), test pairs {len(self.te)}, "
            f"records {len(self.text)}")
        self.tok = AutoTokenizer.from_pretrained(a.model)
        try:
            from huggingface_hub import model_info
            log(f"model {a.model}: licence {(model_info(a.model).card_data or {}).get('license')}")
        except Exception as e:
            log(f"model {a.model}: licence check failed ({e})")
        self.state = self._load_state()
        self.rates = {"train": None, "score": None}

    # ------------------------------------------------------------- state / checkpoints
    def _restore_from_inputs(self):
        if os.path.exists(os.path.join(self.ck, "state.json")):
            return
        for s in glob.glob("/kaggle/input/**/ckpt/state.json", recursive=True):
            src = os.path.dirname(s)
            log(f"resuming from attached checkpoint {src}")
            shutil.copytree(src, self.ck, dirs_exist_ok=True)
            return

    def _load_state(self):
        p = os.path.join(self.ck, "state.json")
        if os.path.exists(p):
            st = json.load(open(p))
            log(f"resume state: {st}")
            return st
        return {"phase": 0, "pos": 0}

    def _save_state(self):
        json.dump(self.state, open(os.path.join(self.ck, "state.json.tmp"), "w"))
        os.replace(os.path.join(self.ck, "state.json.tmp"), os.path.join(self.ck, "state.json"))

    # ------------------------------------------------------------- data
    def pairs_text(self, df, idx):
        return [self.text[x] for x in df.s1_id.values[idx]], [self.text[x] for x in df.cand_id.values[idx]]

    def encode(self, df, idx):
        a, b = self.pairs_text(df, idx)
        enc = self.tok(a, b, truncation=True, max_length=self.a.max_len, padding=True, return_tensors="pt")
        return {k: v.to(self.dev, non_blocking=True) for k, v in enc.items()}

    def train_rows(self, folds, seed):
        """rows of the training half: all positives, negatives subsampled to neg_ratio:1 per S1 (>= 3 per S1)."""
        t = self.tr[self.tr.fold.isin(folds)]
        rng = np.random.default_rng(seed)
        r = pd.DataFrame({"i": t.index.values, "s1": t.s1_id.values, "y": t.label.values, "u": rng.random(len(t))})
        npos = r.groupby("s1")["y"].transform("sum")
        cap = np.maximum(self.a.neg_ratio * npos, 3)
        neg_rank = r[r.y == 0].groupby("s1")["u"].rank(method="first")
        keep = (r.y == 1) | (neg_rank.reindex(r.index).fillna(np.inf) <= cap)
        rows = r.i.values[keep.values]
        rows = rows[rng.permutation(len(rows))]
        if self.a.train_max and len(rows) > self.a.train_max:  # CE-lite: a fixed training budget per model
            rows = rows[:self.a.train_max]
        return rows

    # ------------------------------------------------------------- model
    def new_model(self):
        m = AutoModelForSequenceClassification.from_pretrained(self.a.model, num_labels=1).to(self.dev)
        return torch.nn.DataParallel(m) if torch.cuda.device_count() > 1 else m

    def save_model(self, m, name):
        mm = m.module if hasattr(m, "module") else m
        torch.save(mm.state_dict(), os.path.join(self.ck, f"{name}.pt"))

    def load_model(self, name):
        m = self.new_model()
        mm = m.module if hasattr(m, "module") else m
        mm.load_state_dict(torch.load(os.path.join(self.ck, f"{name}.pt"), map_location=self.dev, weights_only=False))
        return m

    # ------------------------------------------------------------- progress
    def progress(self, what, done, total, t0, done0):
        el = time.time() - t0
        rate = (done - done0) / max(el, 1e-6)
        kind = "train" if what.startswith("train") else "score"
        self.rates[kind] = rate
        eta = (total - done) / max(rate, 1e-6)
        rest = self.remaining_after_current()
        log(f"[{what}] {done}/{total} pairs | {rate:,.0f} pairs/s | phase ETA {eta / 60:.1f} min | "
            f"total ETA {(eta + rest) / 60:.1f} min")

    def remaining_after_current(self):
        tr_rate = self.rates["train"] or 1.0
        sc_rate = self.rates["score"] or (3 * tr_rate)
        n_half = len(self.tr) / 2
        n_te = len(self.te)
        work = {"trainA": ("train", n_half), "oofA": ("score", n_half), "testA": ("score", n_te),
                "trainB": ("train", n_half), "oofB": ("score", n_half), "testB": ("score", n_te)}
        names = [p[0] for p in self.phases()]
        sec = 0.0
        for n in names[self.state["phase"] + 1:]:
            if n in work:
                k, v = work[n]
                sec += v / (tr_rate if k == "train" else sc_rate)
        return sec

    # ------------------------------------------------------------- phases
    def phases(self):
        ph = self._phases()
        return [x for x in ph if not (self.a.no_oof and x[0] in ("oofA", "oofB"))]

    def _phases(self):
        return [("trainA", self.p_train, dict(folds=[0, 1], name="A", seed=1)),
                ("oofA", self.p_score, dict(model="A", which="train", folds=[2, 3])),
                ("testA", self.p_score, dict(model="A", which="test")),
                ("trainB", self.p_train, dict(folds=[2, 3], name="B", seed=2)),
                ("oofB", self.p_score, dict(model="B", which="train", folds=[0, 1])),
                ("testB", self.p_score, dict(model="B", which="test")),
                ("write", self.p_write, {})]

    def p_train(self, folds, name, seed):
        rows = self.train_rows(folds, seed)
        bs = self.a.batch
        n_steps = int(np.ceil(len(rows) / bs))
        m = self.new_model()
        opt = torch.optim.AdamW(m.parameters(), lr=self.a.lr, weight_decay=0.01)
        sch = get_linear_schedule_with_warmup(opt, int(0.05 * n_steps), n_steps)
        scaler = torch.cuda.amp.GradScaler(enabled=self.dev.type == "cuda")
        start = self.state["pos"]
        if start:
            ck = torch.load(os.path.join(self.ck, f"train{name}_ckpt.pt"), map_location=self.dev, weights_only=False)
            (m.module if hasattr(m, "module") else m).load_state_dict(ck["model"])
            opt.load_state_dict(ck["opt"])
            sch.load_state_dict(ck["sch"])
            scaler.load_state_dict(ck["scaler"])
            log(f"[train{name}] resumed at step {start}/{n_steps}")
        log(f"[train{name}] {len(rows)} pairs (folds {folds}, positives {int(self.tr.label.values[rows].sum())}), "
            f"{n_steps} steps of {bs}")
        y_all = torch.tensor(self.tr.label.values, dtype=torch.float32)
        # optional per-pair sample weights (column w, e.g. pseudo-labels); default 1
        w_all = torch.tensor(self.tr.w.values if "w" in self.tr.columns else np.ones(len(self.tr)), dtype=torch.float32)
        lossf = torch.nn.BCEWithLogitsLoss(reduction="none")
        m.train()
        t0, t_ck, t_log = time.time(), time.time(), time.time()
        for step in range(start, n_steps):
            idx = rows[step * bs:(step + 1) * bs]
            enc = self.encode(self.tr, idx)
            y, wb = y_all[idx].to(self.dev), w_all[idx].to(self.dev)
            with torch.autocast(device_type=self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                logit = m(**enc).logits.squeeze(-1)
                loss = (lossf(logit.float(), y) * wb).sum() / wb.sum().clamp(min=1e-6)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sch.step()
            if time.time() - t_log > (60 if step - start < 2000 else 300):
                self.progress(f"train{name} loss {loss.item():.4f}", (step + 1) * bs, len(rows), t0, start * bs)
                t_log = time.time()
            if time.time() - t_ck > self.a.ckpt_min * 60:
                torch.save({"model": (m.module if hasattr(m, "module") else m).state_dict(), "opt": opt.state_dict(),
                            "sch": sch.state_dict(), "scaler": scaler.state_dict()},
                           os.path.join(self.ck, f"train{name}_ckpt.pt"))
                self.state["pos"] = step + 1
                self._save_state()
                t_ck = time.time()
                log(f"[train{name}] checkpoint at step {step + 1}")
        self.save_model(m, name)
        p = os.path.join(self.ck, f"train{name}_ckpt.pt")
        if os.path.exists(p):
            os.remove(p)

    @torch.no_grad()
    def p_score(self, model, which, folds=None):
        df = self.tr if which == "train" else self.te
        rows = np.flatnonzero(df.fold.isin(folds).values) if which == "train" else np.arange(len(df))
        a, b = self.pairs_text(df, rows)
        order = rows[np.argsort([len(x) + len(y) for x, y in zip(a, b)], kind="stable")]  # length-sorted batches
        del a, b
        name = f"score_{which}_{model}"
        path = os.path.join(self.ck, f"{name}.npy")
        scores = np.load(path) if os.path.exists(path) else np.full(len(df), np.nan, dtype=np.float32)
        m = self.load_model(model)
        m.eval()
        bs = self.a.batch * 2
        start = self.state["pos"]
        t0, t_ck, t_log = time.time(), time.time(), time.time()
        for pos in range(start, len(order), bs):
            idx = order[pos:pos + bs]
            enc = self.encode(df, idx)
            with torch.autocast(device_type=self.dev.type, dtype=torch.float16, enabled=self.dev.type == "cuda"):
                logit = m(**enc).logits.squeeze(-1).float()
            scores[idx] = torch.sigmoid(logit).cpu().numpy()
            if time.time() - t_log > (60 if pos - start < 500_000 else 300):
                self.progress(name, pos + len(idx), len(order), t0, start)
                t_log = time.time()
            if time.time() - t_ck > self.a.ckpt_min * 60:
                np.save(path, scores)
                self.state["pos"] = pos + len(idx)
                self._save_state()
                t_ck = time.time()
                log(f"[{name}] checkpoint at {pos + len(idx)}")
        np.save(path, scores)
        if which == "test":
            self.write_test()

    def write_test(self):
        ss = [np.load(p) for p in sorted(glob.glob(os.path.join(self.ck, "score_test_*.npy")))]
        ss = [s for s in ss if np.isfinite(s).all()]
        if not ss:
            return
        out = pd.DataFrame({"s1_id": self.te.s1_id.values, "cand_id": self.te.cand_id.values,
                            "score": np.mean(ss, axis=0).astype(np.float32), "n_models": np.int8(len(ss))})
        out.to_parquet(os.path.join(self.out, f"ce_{self.a.tag}_test.parquet"), index=False)
        log(f"wrote ce_{self.a.tag}_test.parquet ({len(out)} pairs, {len(ss)} model(s))")

    def p_write(self):
        oof = np.full(len(self.tr), np.nan, dtype=np.float32)
        for mdl, folds in (("A", [2, 3]), ("B", [0, 1])):
            p = os.path.join(self.ck, f"score_train_{mdl}.npy")
            if os.path.exists(p):
                s = np.load(p)
                m = self.tr.fold.isin(folds).values
                oof[m] = s[m]
        out = pd.DataFrame({"s1_id": self.tr.s1_id.values, "cand_id": self.tr.cand_id.values, "score": oof})
        out.to_parquet(os.path.join(self.out, f"ce_{self.a.tag}_train_oof.parquet"), index=False)
        y = self.tr.label.values
        ok = np.isfinite(oof)
        try:
            from sklearn.metrics import roc_auc_score
            auc = roc_auc_score(y[ok], oof[ok])
        except Exception:
            auc = float("nan")
        log(f"wrote ce_{self.a.tag}_train_oof.parquet: {int(ok.sum())}/{len(oof)} scored, OOF AUC {auc:.4f}")
        self.write_test()

    def run(self):
        ph = self.phases()
        t_all = time.time()
        while self.state["phase"] < len(ph):
            name, fn, kw = ph[self.state["phase"]]
            log(f"=== phase {self.state['phase'] + 1}/{len(ph)}: {name} ===")
            fn(**kw)
            self.state = {"phase": self.state["phase"] + 1, "pos": 0}
            self._save_state()
        log(f"all phases done in {(time.time() - t_all) / 3600:.2f} h")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="intfloat/multilingual-e5-small")
    ap.add_argument("--tag", default="e5s")
    ap.add_argument("--max-len", type=int, default=96)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--neg-ratio", type=float, default=3.0)
    ap.add_argument("--train-max", type=int, default=0, help="cap on training pairs per model (0 = all)")
    ap.add_argument("--no-oof", action="store_true", help="skip the OOF scoring phases (test scores only)")
    ap.add_argument("--ckpt-min", type=float, default=30.0)
    ap.add_argument("--smoke", type=int, default=int(os.environ.get("CE_SMOKE", "0")),
                    help="use only this many train S1 (and 5x test pairs) to test every phase quickly")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="/kaggle/working" if os.path.isdir("/kaggle/working") else "ce_out")
    a, _ = ap.parse_known_args()
    torch.manual_seed(0)
    Job(a).run()


if __name__ == "__main__":
    main()
