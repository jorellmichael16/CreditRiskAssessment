"""
CPU5006 - Rule-Based AI experiment: Credit Risk dataset
=======================================================
  How effectively can two different rule-based approaches identify loan
  defaulters?

  Algorithm 1: Additive risk-scoring system (points + threshold)
  Algorithm 2: Ordered decision list (first matching IF fires, then stops)

Method
  * Remove obvious data errors (age > 100, employment length > 60 years)
  * Fixed-seed 70/30 train/test split (seed 42)
  * Rules/thresholds are designed using TRAINING rows only; the test set is
    used once, for the final comparison (avoids data leakage)
  * Metrics: accuracy, precision, recall, specificity, F1, balanced accuracy

Run:  python rb_ai_experiment.py   (credit_risk_dataset.csv in same folder)
"""

import csv
import random

DATA_FILE = "credit_risk_dataset.csv"
SEED = 42   
TRAIN_FRACTION = 0.70


# ---------------------------------------------------------------
# 1. LOAD, CLEAN, SPLIT
# ---------------------------------------------------------------
def to_float(x):
    return float(x) if x not in ("", None) else None


def load_data(path):
    rows, removed = [], 0
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rec = {
                "age": float(r["person_age"]),
                "income": float(r["person_income"]),
                "home": r["person_home_ownership"],
                "emp": to_float(r["person_emp_length"]),
                "intent": r["loan_intent"],
                "grade": r["loan_grade"],
                "amount": float(r["loan_amnt"]),
                "rate": to_float(r["loan_int_rate"]),
                "pct": float(r["loan_percent_income"]),
                "prior": r["cb_person_default_on_file"],
                "hist": float(r["cb_person_cred_hist_length"]),
                "y": int(r["loan_status"]),
            }
            if rec["age"] > 100 or (rec["emp"] is not None and rec["emp"] > 60):
                removed += 1          # impossible values -> data error
                continue
            rows.append(rec)
    return rows, removed


def split(rows):
    rng = random.Random(SEED)
    shuffled = rows[:]
    rng.shuffle(shuffled)
    cut = int(len(shuffled) * TRAIN_FRACTION)
    return shuffled[:cut], shuffled[cut:]


# ---------------------------------------------------------------
# 2. ALGORITHM 1 - ADDITIVE RISK SCORE
# ---------------------------------------------------------------
def risk_score(a):
    score = 0
    if a["grade"] in ("D", "E", "F", "G"):
        score += 3
    elif a["grade"] == "C":
        score += 1

    if a["pct"] > 0.30:
        score += 3
    elif a["pct"] > 0.20:
        score += 1

    if a["rate"] is not None:
        if a["rate"] > 14:
            score += 2
        elif a["rate"] > 12:
            score += 1

    if a["income"] < 25000:
        score += 2
    elif a["income"] < 40000:
        score += 1

    if a["home"] in ("RENT", "OTHER"):
        score += 1

    if a["prior"] == "Y":
        score += 1

    if a["emp"] is not None and a["emp"] < 2:
        score += 1
    return score


def make_algorithm1(threshold):
    def predict(a):
        if risk_score(a) >= threshold:
            return 1
        else:
            return 0
    return predict


# ---------------------------------------------------------------
# 3. ALGORITHM 2 - ORDERED DECISION LIST (first match wins)
# ---------------------------------------------------------------
def algorithm2(a):
    # Rules ordered from strongest to weakest evidence (training default rates)
    if a["grade"] in ("E", "F", "G"):                        # ~66% default
        return 1
    elif a["grade"] == "D":                                  # ~59%
        return 1
    elif a["pct"] > 0.30:                                    # ~70%
        return 1
    elif a["home"] in ("RENT", "OTHER") and a["pct"] > 0.25: # ~75%
        return 1
    elif a["rate"] is not None and a["rate"] > 16:           # ~61%
        return 1
    elif a["income"] < 25000 and a["home"] in ("RENT", "OTHER"):  # ~60%
        return 1
    else:
        return 0                                             # default: repay


# ---------------------------------------------------------------
# 4. BASELINE + METRICS
# ---------------------------------------------------------------
def baseline(a):
    return 0          # always "will repay" (majority class)


def metrics(predict, data):
    tp = tn = fp = fn = 0
    for a in data:
        p, y = predict(a), a["y"]
        if p == 1 and y == 1: tp += 1
        elif p == 0 and y == 0: tn += 1
        elif p == 1 and y == 0: fp += 1
        else: fn += 1
    div = lambda x, y: x / y if y else 0.0
    acc = div(tp + tn, tp + tn + fp + fn)
    prec = div(tp, tp + fp)
    rec = div(tp, tp + fn)
    spec = div(tn, tn + fp)
    f1 = div(2 * prec * rec, prec + rec)
    return {"acc": acc, "prec": prec, "rec": rec, "spec": spec, "f1": f1,
            "bal": (rec + spec) / 2, "tp": tp, "tn": tn, "fp": fp, "fn": fn}


def show(name, m):
    print(f"{name:<34}{m['acc']:>8.1%}{m['prec']:>8.1%}{m['rec']:>8.1%}"
          f"{m['spec']:>8.1%}{m['f1']:>8.3f}{m['bal']:>8.1%}   "
          f"TP={m['tp']} FP={m['fp']} FN={m['fn']} TN={m['tn']}")


HEADER = f"{'Model':<34}{'Acc':>8}{'Prec':>8}{'Recall':>8}{'Spec':>8}{'F1':>8}{'BalAcc':>8}"


# ---------------------------------------------------------------
# 5. EXPERIMENT
# ---------------------------------------------------------------
def main():
    rows, removed = load_data(DATA_FILE)
    train, test = split(rows)
    base_rate = sum(a["y"] for a in train) / len(train)
    print(f"Rows kept: {len(rows)} (removed {removed} impossible records)")
    print(f"Train: {len(train)}  Test: {len(test)}  Default rate (train): {base_rate:.1%}\n")

    # Tune Algorithm 1's threshold on TRAINING data only (best F1)
    print("Algorithm 1 threshold sweep (training data):")
    best_t, best_f1 = None, -1
    for t in range(2, 10):
        m = metrics(make_algorithm1(t), train)
        print(f"  threshold {t}: acc={m['acc']:.1%} recall={m['rec']:.1%} "
              f"precision={m['prec']:.1%} F1={m['f1']:.3f}")
        if m["f1"] > best_f1:
            best_t, best_f1 = t, m["f1"]
    print(f"  -> chosen threshold = {best_t}\n")

    algo1 = make_algorithm1(best_t)

    for label, data in (("TRAINING SET", train), ("TEST SET (unseen)", test)):
        print(label)
        print(HEADER)
        show("Baseline (always repay)", metrics(baseline, data))
        show("Algorithm 1: additive score", metrics(algo1, data))
        show("Algorithm 2: decision list", metrics(algorithm2, data))
        print()

    # Agreement between the two algorithms on the test set
    agree = sum(algo1(a) == algorithm2(a) for a in test) / len(test)
    print(f"Test-set agreement between Algorithm 1 and 2: {agree:.1%}")

    # Error analysis: which loan grades does each algorithm get wrong (test)?
    print("\nError analysis by loan grade (test set) - false negatives / false positives")
    print(f"{'Grade':<7}{'N':>6}{'Default%':>10}{'A1 FN':>8}{'A1 FP':>8}{'A2 FN':>8}{'A2 FP':>8}")
    for g in "ABCDEFG":
        sub = [a for a in test if a["grade"] == g]
        if not sub:
            continue
        def fnfp(p):
            fn = sum(1 for a in sub if p(a) == 0 and a["y"] == 1)
            fp = sum(1 for a in sub if p(a) == 1 and a["y"] == 0)
            return fn, fp
        f1_, f2_ = fnfp(algo1), fnfp(algorithm2)
        print(f"{g:<7}{len(sub):>6}{sum(a['y'] for a in sub)/len(sub):>10.1%}"
              f"{f1_[0]:>8}{f1_[1]:>8}{f2_[0]:>8}{f2_[1]:>8}")


if __name__ == "__main__":
    main()