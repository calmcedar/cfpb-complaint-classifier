"""Fine-tuning DistilBERT for complaint classification (phase 4). Train and val only; the test split is never opened here.

Plain PyTorch loop (fp16 autocast, class-weighted cross-entropy). A checkpoint is written every N steps and after every epoch,
so an interrupted run resumes when `run` is called again.
Usage: python src/finetune.py --benchmark   # speed per max_length, writes reports/finetune_speed_benchmark.csv
       python src/finetune.py --smoke       # tiny run in a temporary folder to test the plumbing
"""
import argparse  # CLI
import json  # class list and metadata
import os  # atomic checkpoint replace
import time  # timings

import numpy as np  # arrays
import pandas as pd  # tables
import torch  # model and training
from sklearn.metrics import f1_score
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from common import PROC, REPORTS, ROOT, SEED, load_split

MODEL_ID = "distilbert-base-uncased"
BATCH = 32
LR = 5e-5
WARMUP = 0.06  # share of steps used for the linear warm-up
OUT = PROC / "finetune"  # logs, checkpoint, val logits (gitignored)
MODEL_DIR = ROOT / "models" / "distilbert_complaints"  # best weights (gitignored)


def encode(texts, tokenizer, max_length):
    """Token ids per text (truncated to max_length; padding happens per batch)."""
    return tokenizer(list(texts), truncation=True, max_length=max_length, add_special_tokens=True)["input_ids"]


def encode_np(texts, tokenizer, max_length, chunk=20_000):
    """Like encode, but every text is an int32 array (Python lists of ids for 290k texts would need several GB)."""
    out = []
    for i in range(0, len(texts), chunk):
        out += [np.asarray(x, dtype=np.int32) for x in encode(texts[i:i + chunk], tokenizer, max_length)]
    return out


def make_batch(ids_list, labels, idx, pad_id, device):
    """Pad the selected sequences to the longest one in the batch."""
    seqs = [ids_list[i] for i in idx]
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for r, s in enumerate(seqs):
        x[r, : len(s)] = torch.as_tensor(np.asarray(s), dtype=torch.long)
        mask[r, : len(s)] = 1
    y = torch.as_tensor(np.asarray(labels)[idx], dtype=torch.long)
    return x.to(device), mask.to(device), y.to(device)


def class_weights(y_int, k):
    """'Balanced' weights n / (k * count), the same rule as class_weight='balanced' of the classical models."""
    cnt = np.bincount(y_int, minlength=k).astype(float)
    return torch.tensor(len(y_int) / (k * cnt), dtype=torch.float32)


def evaluate(model, ids, y, pad_id, device, k, bs=128):
    """Logits for all texts (computed in length order to save padding, returned in the original order) and the metrics."""
    order = np.argsort([len(s) for s in ids])
    logits = np.zeros((len(ids), k), dtype=np.float32)
    model.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(order), bs):
            idx = order[i:i + bs]
            x, m, _ = make_batch(ids, y, idx, pad_id, device)
            logits[idx] = model(input_ids=x, attention_mask=m).logits.float().cpu().numpy()
    pred = logits.argmax(1)
    loss = torch.nn.functional.cross_entropy(torch.tensor(logits), torch.tensor(y)).item()
    return logits, {"val_macro_f1": float(f1_score(y, pred, average="macro")), "val_weighted_f1": float(f1_score(y, pred, average="weighted")),
                    "val_accuracy": float((pred == y).mean()), "val_loss": loss}


def benchmark(max_lengths=(256, 384, 512), n_texts=3200, steps=60, warm=8):
    """Measure training and inference speed on real train texts (dynamic padding), batch 32, fp16."""
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tr = load_split("train").sample(n_texts, random_state=SEED)
    classes = np.unique(tr.label)
    y = np.searchsorted(classes, tr.label.to_numpy())
    rows = []
    for L in max_lengths:
        t0 = time.time()
        ids = encode(tr.narrative, tok, L)
        tok_s = time.time() - t0
        torch.manual_seed(SEED)
        model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=len(classes)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
        scaler = torch.amp.GradScaler()
        rng = np.random.default_rng(SEED)
        torch.cuda.reset_peak_memory_stats()
        model.train()
        for s in range(warm + steps):
            if s == warm:
                torch.cuda.synchronize()
                t0 = time.time()
            x, m, yy = make_batch(ids, y, rng.choice(len(ids), BATCH, replace=False), tok.pad_token_id, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(input_ids=x, attention_mask=m).logits, yy)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
        torch.cuda.synchronize()
        train_sps = steps * BATCH / (time.time() - t0)
        peak = torch.cuda.max_memory_allocated() / 1e9
        model.eval()
        t0 = time.time()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            for i in range(0, 1600, 64):
                x, m, _ = make_batch(ids, y, np.arange(i, i + 64), tok.pad_token_id, dev)
                model(input_ids=x, attention_mask=m)
        torch.cuda.synchronize()
        infer_sps = 1600 / (time.time() - t0)
        lens = np.array([len(s) for s in ids])
        rows.append({"max_length": L, "share_truncated_%": round(100 * float((lens >= L).mean()), 1), "mean_tokens": round(float(lens.mean()), 1),
                     "train_texts_per_s": round(train_sps, 1), "infer_texts_per_s": round(infer_sps, 1), "peak_gpu_gb": round(peak, 2),
                     "tokenise_s_per_3200": round(tok_s, 1)})
        print(rows[-1], flush=True)
        del model, opt
        torch.cuda.empty_cache()
    df = pd.DataFrame(rows)
    df["hours_per_epoch_full_train"] = (290_908 / df.train_texts_per_s / 3600).round(2)
    df["hours_3_epochs_full_train"] = (3 * df.hours_per_epoch_full_train).round(2)
    return df


def run(train_n=None, val_n=None, epochs=3, max_length=512, out_dir=OUT, model_dir=MODEL_DIR, ckpt_every=2000, log_every=200):
    """Fine-tune on train, score on val after every epoch, keep the weights of the best epoch (val macro-F1).
    A checkpoint (model, optimiser, scheduler, position) is written every ckpt_every steps; calling run again resumes from it."""
    dev = "cuda"
    out_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    tr, va = load_split("train"), load_split("val")
    if train_n:
        tr = tr.sample(train_n, random_state=SEED).reset_index(drop=True)
    if val_n:
        va = va.sample(val_n, random_state=SEED).reset_index(drop=True)
    classes = np.unique(tr.label)
    k = len(classes)
    ytr, yva = np.searchsorted(classes, tr.label.to_numpy()), np.searchsorted(classes, va.label.to_numpy())
    t0 = time.time()
    ids_tr, ids_va = encode_np(tr.narrative.tolist(), tok, max_length), encode_np(va.narrative.tolist(), tok, max_length)
    print(f"tokenised {len(ids_tr)} + {len(ids_va)} texts in {time.time() - t0:.0f}s", flush=True)
    torch.manual_seed(SEED)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_ID, num_labels=k).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    spe = int(np.ceil(len(ids_tr) / BATCH))  # steps per epoch
    sched = get_linear_schedule_with_warmup(opt, int(WARMUP * epochs * spe), epochs * spe)
    scaler = torch.amp.GradScaler()
    w = class_weights(ytr, k).to(dev)
    ck_path = out_dir / "ckpt.pt"
    log_p, ep_p = out_dir / "train_log.csv", out_dir / "epoch_log.csv"
    start_epoch, start_step, best = 0, 0, -1.0
    if ck_path.exists():  # resume an interrupted run
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        start_epoch, start_step, best = ck["epoch"], ck["step"], ck["best"]
        print(f"resumed at epoch {start_epoch}, step {start_step}", flush=True)
    else:
        log_p.unlink(missing_ok=True)
        ep_p.unlink(missing_ok=True)

    def save_ckpt(epoch, step):
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "scaler": scaler.state_dict(),
                    "epoch": epoch, "step": step, "best": best}, str(ck_path) + ".tmp")
        os.replace(str(ck_path) + ".tmp", ck_path)

    for ep in range(start_epoch, epochs):
        perm = np.random.default_rng(SEED + ep).permutation(len(ids_tr))  # same order again after a resume
        model.train()
        t0, run_loss = time.time(), []
        for st in range(start_step if ep == start_epoch else 0, spe):
            x, m, yy = make_batch(ids_tr, ytr, perm[st * BATCH:(st + 1) * BATCH], tok.pad_token_id, dev)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=x, attention_mask=m).logits
            loss = torch.nn.functional.cross_entropy(logits.float(), yy, weight=w)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss.append(loss.item())
            if (st + 1) % log_every == 0 or st + 1 == spe:
                row = {"epoch": ep + 1, "step_in_epoch": st + 1, "global_step": ep * spe + st + 1, "train_loss": float(np.mean(run_loss)),
                       "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1)}
                pd.DataFrame([row]).to_csv(log_p, mode="a", header=not log_p.exists(), index=False)
                print(row, flush=True)
                run_loss = []
            if (st + 1) % ckpt_every == 0 and st + 1 < spe:
                save_ckpt(ep, st + 1)
        logits, met = evaluate(model, ids_va, yva, tok.pad_token_id, dev, k)
        met = {"epoch": ep + 1, **met}
        np.save(out_dir / f"val_logits_epoch{ep + 1}.npy", logits)
        pd.DataFrame([met]).to_csv(ep_p, mode="a", header=not ep_p.exists(), index=False)
        print(met, flush=True)
        if met["val_macro_f1"] > best:  # best epoch by validation macro-F1 (selection on val is optimistic; noted in the notebook)
            best = met["val_macro_f1"]
            model_dir.mkdir(parents=True, exist_ok=True)
            model.save_pretrained(model_dir)
            tok.save_pretrained(model_dir)
            (model_dir / "classes.json").write_text(json.dumps([str(c) for c in classes]), encoding="utf-8")
            np.save(out_dir / "val_logits_best.npy", logits)
            (out_dir / "best.json").write_text(json.dumps({**met, "max_length": max_length, "n_train": len(ids_tr), "seed": SEED}), encoding="utf-8")
        save_ckpt(ep + 1, 0)
    return pd.read_csv(ep_p)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny run in a temporary folder to test the plumbing")
    a = ap.parse_args()
    if a.benchmark:
        out = benchmark()
        out.to_csv(REPORTS / "finetune_speed_benchmark.csv", index=False)
        print(out.to_string())
    if a.smoke:
        import pathlib
        import tempfile
        d = pathlib.Path(tempfile.mkdtemp())
        print(run(train_n=2000, val_n=800, epochs=2, max_length=128, out_dir=d / "o", model_dir=d / "m", ckpt_every=20, log_every=20))
