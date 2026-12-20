"""
Quant Stock Direction Predictor - Indian Market (NSE / BSE)

Implements ideas from the uploaded papers:
  * Technical-indicator features (MA, RSI, MACD, Stochastic, ATR, Aroon, ...)      [Srivastava et al.]
  * Dimensionality reduction: PCA  vs  QUBO feature selection (Quantum Annealing)  [Srivastava et al.]
  * Classical ML (SVM, RF, GB, KNN, LogReg, NB, XGBoost) and Quantum SVM (ZZ map)  [Srivastava et al.]
  * LSTM / Attention-LSTM sequence models                                           [Zou & Qu, Stanford]
  * Risk-aware evaluation / baselines                                               [Liu review]

Run:  streamlit run app.py
"""
import warnings
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from scipy.stats import binomtest
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
st.set_page_config(page_title="Quant Predictor - India", page_icon="📈", layout="wide")

NIFTY_PICKS = ["RELIANCE", "TCS", "HDFCBANK", "INFY", "ICICIBANK", "SBIN", "ITC", "LT", "BHARTIARTL",
               "HINDUNILVR", "KOTAKBANK", "AXISBANK", "BAJFINANCE", "MARUTI", "SUNPHARMA",
               "TATAMOTORS", "TITAN", "WIPRO", "ONGC", "ADANIENT"]
INDICES = {"NIFTY 50": "^NSEI", "BANK NIFTY": "^NSEBANK", "SENSEX": "^BSESN"}
RF_INDIA = 0.065  # approx. 10Y G-Sec yield, used for Sharpe


# ----------------------------------------------------------------------------------------------
# Data + features
# ----------------------------------------------------------------------------------------------
def normalize_symbol(s: str) -> str:
    s = s.strip().upper()
    return s if (s.startswith("^") or "." in s) else s + ".NS"


@st.cache_data(ttl=3600, show_spinner=False)
def load_data(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(symbol, start=start, end=end, auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
    df.index = pd.to_datetime(df.index).tz_localize(None)
    return df


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]
    f = pd.DataFrame(index=df.index)
    r = c.pct_change()
    for n in (1, 2, 3, 5, 10):
        f[f"ret_{n}d"] = c.pct_change(n)
    for n in (5, 10, 20, 50):
        f[f"sma{n}_gap"] = c / c.rolling(n).mean() - 1
    f["ema12_26_gap"] = c.ewm(span=12).mean() / c.ewm(span=26).mean() - 1
    # RSI(14)
    d = c.diff()
    up, dn = d.clip(lower=0).ewm(alpha=1 / 14).mean(), (-d.clip(upper=0)).ewm(alpha=1 / 14).mean()
    f["rsi14"] = 100 - 100 / (1 + up / dn.replace(0, np.nan))
    # MACD
    macd = c.ewm(span=12).mean() - c.ewm(span=26).mean()
    sig = macd.ewm(span=9).mean()
    f["macd"], f["macd_hist"] = macd / c, (macd - sig) / c
    # Stochastic
    lo, hi = l.rolling(14).min(), h.rolling(14).max()
    f["stoch_k"] = 100 * (c - lo) / (hi - lo).replace(0, np.nan)
    f["stoch_d"] = f["stoch_k"].rolling(3).mean()
    # ATR (normalised)
    pc = c.shift()
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    f["atr14_pct"] = tr.rolling(14).mean() / c
    # Aroon (25)
    f["aroon_up"] = h.rolling(26).apply(lambda x: x.argmax(), raw=True) * 100 / 25
    f["aroon_down"] = l.rolling(26).apply(lambda x: x.argmin(), raw=True) * 100 / 25
    f["aroon_osc"] = f["aroon_up"] - f["aroon_down"]
    # Bollinger %b
    m, s = c.rolling(20).mean(), c.rolling(20).std()
    f["boll_pctb"] = (c - (m - 2 * s)) / (4 * s).replace(0, np.nan)
    f["vol10"], f["vol20"] = r.rolling(10).std(), r.rolling(20).std()
    f["range_pct"] = (h - l) / c
    f["gap_open"] = df["Open"] / pc - 1
    if v.sum() > 0:  # indices on Yahoo often have no volume
        f["vol_ratio"] = v / v.rolling(20).mean().replace(0, np.nan)
        obv = (np.sign(r.fillna(0)) * v).cumsum()
        f["obv_chg10"] = obv.diff(10) / v.rolling(10).sum().replace(0, np.nan)
    return f.replace([np.inf, -np.inf], np.nan)


# ----------------------------------------------------------------------------------------------
# QUBO feature selection (Quantum Annealing formulation)
# ----------------------------------------------------------------------------------------------
def build_qubo(X: np.ndarray, y: np.ndarray, k: int, penalty: float = 2.0):
    n = X.shape[1]
    rel = np.nan_to_num(np.abs([np.corrcoef(X[:, i], y)[0, 1] for i in range(n)]))
    rel = rel / (rel.max() + 1e-12)
    red = np.nan_to_num(np.abs(np.corrcoef(X, rowvar=False)))
    np.fill_diagonal(red, 0)
    diag = -rel + 0.5 * red.sum(1) / max(n - 1, 1) * 0.0  # relevance term
    M = 0.5 * red  # redundancy (pairwise)
    # cardinality constraint penalty * (sum x - k)^2
    diag = diag + penalty * (1 - 2 * k)
    M = M + 2 * penalty * (1 - np.eye(n))
    M = np.triu(M, 1)
    return diag, M + M.T  # symmetric, zero diagonal


def solve_sa(diag, M, seed=0, sweeps=1500, restarts=20):
    rng = np.random.default_rng(seed)
    n = len(diag)
    best_x, best_e = None, np.inf
    for _ in range(restarts):
        x = rng.integers(0, 2, n).astype(float)
        for t in range(sweeps):
            T = 2.0 * (1 - t / sweeps) + 0.01
            i = rng.integers(n)
            delta = (1 - 2 * x[i]) * (diag[i] + M[i] @ x)
            if delta < 0 or rng.random() < np.exp(-delta / T):
                x[i] = 1 - x[i]
        e = diag @ x + 0.5 * x @ M @ x
        if e < best_e:
            best_x, best_e = x.copy(), e
    return best_x


def solve_dwave(diag, M, token):
    import dimod
    from dwave.system import DWaveSampler, EmbeddingComposite
    n = len(diag)
    Q = {(i, i): float(diag[i]) for i in range(n)}
    Q.update({(i, j): float(M[i, j]) for i in range(n) for j in range(i + 1, n)})
    ss = EmbeddingComposite(DWaveSampler(token=token)).sample(dimod.BinaryQuadraticModel.from_qubo(Q), num_reads=200)
    b = ss.first.sample
    return np.array([b[i] for i in range(n)], dtype=float)


def qubo_select(X, y, k, solver="sa", token="", seed=0):
    diag, M = build_qubo(X, y, k)
    x = None
    if solver == "dwave" and token:
        try:
            x = solve_dwave(diag, M, token)
        except Exception as e:  # fall back gracefully
            st.warning(f"D-Wave unavailable ({type(e).__name__}); using simulated annealing instead.")
    if x is None:
        x = solve_sa(diag, M, seed)
    idx = np.where(x > 0.5)[0]
    if len(idx) == 0:  # safety net
        idx = np.argsort(-np.abs([np.corrcoef(X[:, i], y)[0, 1] for i in range(X.shape[1])]))[:k]
    return idx


class Reducer(BaseEstimator, TransformerMixin):
    def __init__(self, mode="none", k=8, solver="sa", token="", seed=42):
        self.mode, self.k, self.solver, self.token, self.seed = mode, k, solver, token, seed

    def fit(self, X, y=None):
        if self.mode == "pca":
            self.p_ = PCA(n_components=min(self.k, X.shape[1]), random_state=self.seed).fit(X)
        elif self.mode == "qa":
            self.idx_ = qubo_select(X, np.asarray(y, float), min(self.k, X.shape[1]), self.solver, self.token, self.seed)
        return self

    def transform(self, X):
        if self.mode == "pca":
            return self.p_.transform(X)
        if self.mode == "qa":
            return X[:, self.idx_]
        return X


# ----------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------
def classical_models(names):
    all_m = {
        "Logistic Regression": lambda: LogisticRegression(C=0.1, max_iter=1000),
        "SVM (RBF)": lambda: SVC(C=1.0, probability=True, random_state=0),
        "Random Forest": lambda: RandomForestClassifier(300, max_depth=5, min_samples_leaf=10, n_jobs=-1, random_state=0),
        "Gradient Boosting": lambda: GradientBoostingClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0),
        "KNN": lambda: KNeighborsClassifier(25),
        "Naive Bayes": lambda: GaussianNB(),
    }
    try:
        from xgboost import XGBClassifier
        all_m["XGBoost"] = lambda: XGBClassifier(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                                                  eval_metric="logloss", verbosity=0, random_state=0)
    except Exception:
        pass
    return {n: all_m[n]() for n in names if n in all_m}


def make_pipe(model, cfg, quantum=False):
    steps = [("scale", StandardScaler()),
             ("reduce", Reducer(cfg["red_mode"], cfg["k"], cfg["solver"], cfg["token"]))]
    if quantum:
        steps.append(("angle", MinMaxScaler((0, np.pi))))
    return Pipeline(steps + [("model", model)])


def make_qsvc(n_qubits, reps, ent):
    from qiskit_machine_learning.algorithms import QSVC
    from qiskit_machine_learning.kernels import FidelityQuantumKernel
    try:
        from qiskit.circuit.library import zz_feature_map
        fm = zz_feature_map(n_qubits, reps=reps, entanglement=ent)
    except ImportError:
        from qiskit.circuit.library import ZZFeatureMap
        fm = ZZFeatureMap(n_qubits, reps=reps, entanglement=ent)
    return QSVC(quantum_kernel=FidelityQuantumKernel(feature_map=fm))


def metrics(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    acc = accuracy_score(y_true, y_pred)
    base = max(y_true.mean(), 1 - y_true.mean())
    p = binomtest(int((y_true == y_pred).sum()), len(y_true), base, alternative="greater").pvalue
    return dict(Accuracy=acc, F1=f1_score(y_true, y_pred, zero_division=0), Baseline=base,
                Edge=acc - base, p_value=p, N=len(y_true))


# ----------------------------------------------------------------------------------------------
# LSTM / Attention-LSTM (Zou & Qu)
# ----------------------------------------------------------------------------------------------
def run_sequence_model(kind, Xtr_t, ytr, Xall_t, test_pos, lookback, epochs):
    import tensorflow as tf
    from tensorflow.keras import layers, models, callbacks
    tf.random.set_seed(0)
    np.random.seed(0)

    class Attn(layers.Layer):  # soft attention over time steps (Eq. 5 of the paper)
        def build(self, shape):
            self.d = layers.Dense(1, activation="tanh")
        def call(self, x):
            a = tf.nn.softmax(self.d(x), axis=1)
            return tf.reduce_sum(a * x, axis=1)

    def windows(Xm, positions):
        return np.stack([Xm[p - lookback + 1:p + 1] for p in positions])

    tr_pos = np.arange(lookback - 1, len(Xtr_t))
    Xw, yw = windows(Xtr_t, tr_pos), ytr[tr_pos]
    inp = layers.Input((lookback, Xw.shape[2]))
    if kind == "LSTM":
        z = layers.LSTM(32)(inp)
    else:
        z = Attn()(layers.LSTM(32, return_sequences=True)(inp))
    z = layers.Dropout(0.2)(z)
    out = layers.Dense(1, activation="sigmoid")(z)
    m = models.Model(inp, out)
    m.compile("adam", "binary_crossentropy")
    m.fit(Xw, yw, epochs=epochs, batch_size=32, validation_split=0.15, shuffle=False, verbose=0,
          callbacks=[callbacks.EarlyStopping(patience=5, restore_best_weights=True)])
    return m.predict(windows(Xall_t, test_pos), verbose=0).ravel()


# ----------------------------------------------------------------------------------------------
# Analysis driver
# ----------------------------------------------------------------------------------------------
def run_analysis(cfg):
    prog = st.progress(0.0, "Downloading data...")
    df = load_data(cfg["symbol"], str(cfg["start"]), str(date.today()))
    if len(df) < 400:
        raise ValueError(f"Only {len(df)} rows found for {cfg['symbol']}. Check the symbol or widen the date range.")
    h = cfg["h"]
    feats = build_features(df).dropna()
    fut = df["Close"].shift(-h)
    y_all = (fut > df["Close"]).astype(float).where(fut.notna()).reindex(feats.index)
    lab = y_all.notna()
    X, y = feats[lab], y_all[lab].astype(int)
    live_row = feats.iloc[[-1]]

    split = int(len(X) * (1 - cfg["test_frac"]))
    Xtr, ytr = X.iloc[:split - h], y.iloc[:split - h]  # gap of h days prevents label leakage
    Xte, yte = X.iloc[split:], y.iloc[split:]

    # feature-selection preview (fit on training data only)
    Xs = StandardScaler().fit_transform(Xtr)
    if cfg["red_mode"] == "qa":
        idx = qubo_select(Xs, ytr.values, cfg["k"], cfg["solver"], cfg["token"])
        sel = list(X.columns[idx])
    else:
        sel = list(X.columns)

    models = classical_models(cfg["models"])
    steps = len(models) * (2 if cfg["wf"] else 1) + 3
    done = 0

    def tick(msg):
        nonlocal done
        done += 1
        prog.progress(min(done / steps, 1.0), msg)

    # ---- holdout evaluation (same window for every model) ----
    ho_rows, ho_pred, ho_proba = [], {}, {}
    for name, mdl in models.items():
        tick(f"Holdout: {name}")
        pipe = make_pipe(mdl, cfg).fit(Xtr, ytr)
        p = pipe.predict_proba(Xte)[:, 1]
        ho_proba[name], ho_pred[name] = p, (p > 0.5).astype(int)
        ho_rows.append({"Model": name, **metrics(yte, ho_pred[name])})

    prep = make_pipe("passthrough", cfg).steps[:-1]
    if cfg["use_qsvm"]:
        tick("Holdout: QSVM (quantum kernel simulation - slow)")
        try:
            q_cfg = {**cfg, "k": min(cfg["k"], cfg["qubits"])}
            sub = slice(-cfg["q_train"], None)
            qpipe = make_pipe(make_qsvc(q_cfg["k"], cfg["q_reps"], cfg["q_ent"]), q_cfg, quantum=True)
            qpipe.fit(Xtr.iloc[sub], ytr.iloc[sub])
            qp = qpipe.predict(Xte)
            ho_pred["QSVM"], ho_proba["QSVM"] = qp, qp.astype(float)
            ho_rows.append({"Model": f"QSVM ({cfg['q_ent']}, {q_cfg['k']}q)", **metrics(yte, qp)})
        except Exception as e:
            st.warning(f"QSVM skipped: {type(e).__name__}: {e}. Install qiskit + qiskit-machine-learning (see requirements.txt).")

    if cfg["use_lstm"]:
        tick("Holdout: LSTM / Attention-LSTM")
        try:
            pre = Pipeline(prep).fit(Xtr, ytr)
            Xall_t = pre.transform(X)
            test_pos = np.arange(split, len(X))
            for kind in ("LSTM", "Attention-LSTM"):
                p = run_sequence_model(kind, Xall_t[:split - h], ytr.values, Xall_t, test_pos, cfg["lookback"], cfg["epochs"])
                ho_proba[kind], ho_pred[kind] = p, (p > 0.5).astype(int)
                ho_rows.append({"Model": kind, **metrics(yte, ho_pred[kind])})
        except Exception as e:
            st.warning(f"LSTM skipped: {type(e).__name__}: {e}. Install tensorflow (see requirements.txt).")

    # ---- walk-forward (classical models) ----
    wf_rows = []
    if cfg["wf"]:
        tscv = TimeSeriesSplit(n_splits=cfg["folds"], gap=h, test_size=max(len(X) // (cfg["folds"] + 2), 30))
        for name, mdl in models.items():
            tick(f"Walk-forward: {name}")
            yt, yp = [], []
            for tr, te in tscv.split(X):
                pipe = make_pipe(clone(mdl), cfg).fit(X.iloc[tr], y.iloc[tr])
                yp.extend(pipe.predict(X.iloc[te]))
                yt.extend(y.iloc[te])
            wf_rows.append({"Model": name, **metrics(yt, yp)})

    # ---- live signal: ensemble of classical models trained on everything ----
    tick("Fitting live ensemble")
    probs = {}
    for name, mdl in models.items():
        probs[name] = make_pipe(clone(mdl), cfg).fit(X, y).predict_proba(live_row)[0, 1]
    sigma = df["Close"].pct_change().tail(20).std()
    return dict(df=df, cfg=cfg, X=X, y=y, sel=sel, split=split, yte=yte,
                ho=pd.DataFrame(ho_rows), wf=pd.DataFrame(wf_rows),
                ho_pred=ho_pred, ho_proba=ho_proba, live=probs, sigma=sigma,
                last=float(df["Close"].iloc[-1]), last_date=df.index[-1])


def backtest(res, model, cost_bps):
    df, yte = res["df"], res["yte"]
    pos = pd.Series(res["ho_pred"][model], index=yte.index).astype(float)
    nxt = df["Close"].pct_change().shift(-1).reindex(pos.index)
    ok = nxt.notna()
    pos, nxt = pos[ok], nxt[ok]
    turn = pos.diff().abs().fillna(pos.iloc[0])
    strat = pos * nxt - turn * cost_bps / 1e4
    def stats(r):
        eq = (1 + r).cumprod()
        yrs = len(r) / 250
        cagr = eq.iloc[-1] ** (1 / yrs) - 1 if yrs > 0 else np.nan
        sharpe = (r.mean() - RF_INDIA / 250) / r.std() * np.sqrt(250) if r.std() > 0 else np.nan
        dd = (eq / eq.cummax() - 1).min()
        return eq, dict(Return=eq.iloc[-1] - 1, CAGR=cagr, Sharpe=sharpe, MaxDD=dd)
    eq_s, s = stats(strat)
    eq_b, b = stats(nxt)
    return eq_s, eq_b, s, b, int(turn.sum())


# ----------------------------------------------------------------------------------------------
# UI
# ----------------------------------------------------------------------------------------------
st.title("📈 Quant Stock Direction Predictor — Indian Markets")
st.caption("NSE / BSE · technical indicators → PCA or QUBO (quantum-annealing) feature selection → classical ML, QSVM, LSTM / Attention-LSTM")

with st.expander("⚠️ Read first: what 'accurate' realistically means here", expanded=True):
    st.markdown(
        "Daily stock direction is close to a coin flip. The reference paper reports average accuracies of "
        "roughly **54–60%** and found **no significant QSVM advantage** over classical SVM. This app therefore "
        "does not just report accuracy: every model is compared with a **majority-class baseline** and a "
        "**binomial p-value** (is it genuinely better than baseline?). Evaluation is strictly chronological with a "
        "label gap (no look-ahead), scaling / PCA / feature selection are fit on training data only, and the "
        "backtest includes Indian transaction costs. Treat outputs as research, **not investment advice**."
    )

with st.sidebar:
    st.header("1 · Instrument")
    pick = st.selectbox("Choose", ["Custom"] + list(INDICES) + NIFTY_PICKS, index=NIFTY_PICKS.index("RELIANCE") + 4)
    custom = st.text_input("Custom symbol (e.g. DMART, ZOMATO, TCS.NS, ^CNXIT)", "")
    symbol = normalize_symbol(custom) if custom.strip() else (
        INDICES[pick] if pick in INDICES else normalize_symbol(pick if pick != "Custom" else "RELIANCE"))
    st.caption(f"Yahoo symbol: `{symbol}`")
    start = st.date_input("History from", date(2015, 1, 1))
    h = st.selectbox("Predict direction over (trading days)", [1, 3, 5], index=0)
    test_frac = st.slider("Holdout fraction", 0.10, 0.40, 0.20, 0.05)

    st.header("2 · Dimensionality reduction")
    red_label = st.radio("Method", ["QUBO feature selection (Quantum Annealing)", "PCA", "None"])
    red_mode = {"QUBO feature selection (Quantum Annealing)": "qa", "PCA": "pca", "None": "none"}[red_label]
    k = st.slider("Features / components (k)", 3, 12, 5)
    solver, token = "sa", ""
    if red_mode == "qa":
        sv = st.radio("QUBO solver", ["Simulated annealing (local)", "D-Wave QPU"])
        if sv == "D-Wave QPU":
            solver, token = "dwave", st.text_input("D-Wave API token", type="password")

    st.header("3 · Models")
    avail = list(classical_models(["Logistic Regression", "SVM (RBF)", "Random Forest", "Gradient Boosting", "KNN", "Naive Bayes", "XGBoost"]))
    models_sel = st.multiselect("Classical", avail, default=["Logistic Regression", "SVM (RBF)", "Random Forest", "Gradient Boosting"])
    wf = st.checkbox("Walk-forward validation (more reliable)", True)
    folds = st.slider("Walk-forward folds", 3, 8, 5) if wf else 5
    use_qsvm = st.checkbox("Quantum SVM (Qiskit simulator, slow)", False)
    qubits, q_train, q_reps, q_ent = 4, 120, 2, "linear"
    if use_qsvm:
        qubits = st.slider("Qubits (= features)", 2, 6, 4)
        q_ent = st.selectbox("Entanglement", ["linear", "circular", "full", "pairwise"])
        q_reps = st.slider("Feature-map reps", 1, 3, 2)
        q_train = st.slider("QSVM training samples", 60, 300, 120, 20)
    use_lstm = st.checkbox("LSTM + Attention-LSTM (TensorFlow)", False)
    lookback, epochs = 20, 30
    if use_lstm:
        lookback = st.slider("Look-back days", 10, 60, 20, 5)
        epochs = st.slider("Max epochs", 10, 100, 30, 5)
    run = st.button("🚀 Run analysis", type="primary", use_container_width=True)

cfg = dict(symbol=symbol, start=start, h=h, test_frac=test_frac, red_mode=red_mode, k=k, solver=solver, token=token,
           models=models_sel, wf=wf, folds=folds, use_qsvm=use_qsvm, qubits=qubits, q_train=q_train, q_reps=q_reps,
           q_ent=q_ent, use_lstm=use_lstm, lookback=lookback, epochs=epochs)

if run:
    if not models_sel:
        st.error("Select at least one classical model.")
    else:
        try:
            st.session_state["res"] = run_analysis(cfg)
        except Exception as e:
            st.session_state.pop("res", None)
            st.error(str(e))

res = st.session_state.get("res")
if not res:
    st.info("Pick an Indian stock or index in the sidebar and click **Run analysis**.")
    st.stop()

df, c = res["df"], res["cfg"]
tabs = st.tabs(["🎯 Signal", "📊 Model comparison", "💹 Backtest", "🧪 Features", "📉 Price chart"])

with tabs[0]:
    avg = float(np.mean(list(res["live"].values())))
    conf = abs(avg - 0.5) * 2
    direction = "UP ▲" if avg > 0.5 else "DOWN ▼"
    a, b, d, e = st.columns(4)
    a.metric(f"{c['symbol']} last close", f"₹{res['last']:,.2f}", help=f"As of {res['last_date']:%d %b %Y}")
    b.metric(f"Ensemble view ({c['h']}d)", direction, f"P(up) = {avg:.1%}")
    d.metric("Signal strength", f"{conf:.0%}", help="0% = coin flip, 100% = unanimous & certain")
    s = res["sigma"] * np.sqrt(c["h"])
    e.metric("±1σ range (vol-based)", f"₹{res['last'] * (1 - s):,.0f} – ₹{res['last'] * (1 + s):,.0f}")
    st.dataframe(pd.DataFrame({"P(up)": res["live"]}).style.format("{:.1%}"), use_container_width=True)
    best_edge = res["ho"]["Edge"].max()
    if conf < 0.1 or best_edge <= 0:
        st.warning("Models show little or no edge over the baseline on the holdout window. Treat this signal as noise.")
    st.caption("The price range is a volatility estimate, not a model price target: direction is the only thing the models predict.")

with tabs[1]:
    st.subheader("Holdout window (same dates for every model)")
    fmt = {"Accuracy": "{:.1%}", "F1": "{:.1%}", "Baseline": "{:.1%}", "Edge": "{:+.1%}", "p_value": "{:.3f}"}
    st.dataframe(res["ho"].style.format(fmt), use_container_width=True, hide_index=True)
    if len(res["wf"]):
        st.subheader("Walk-forward out-of-sample (classical models)")
        st.dataframe(res["wf"].style.format(fmt), use_container_width=True, hide_index=True)
    allm = pd.concat([res["ho"].assign(Eval="Holdout"), res["wf"].assign(Eval="Walk-forward")]) if len(res["wf"]) else res["ho"].assign(Eval="Holdout")
    fig = go.Figure()
    for ev, g in allm.groupby("Eval"):
        fig.add_bar(x=g["Model"], y=g["Accuracy"], name=ev)
    fig.add_hline(y=res["ho"]["Baseline"].mean(), line_dash="dash", annotation_text="baseline")
    fig.update_layout(yaxis_tickformat=".0%", yaxis_range=[0.4, 0.7], height=380, barmode="group")
    st.plotly_chart(fig, use_container_width=True)
    st.caption("p_value < 0.05 means accuracy beats the baseline beyond what luck explains. With a few hundred test days, "
               "differences of 1–3 points are statistical noise; picking the 'best' row after looking is selection bias.")

with tabs[2]:
    cost = st.slider("Cost per trade, one side (bps)", 0, 30, 10,
                     help="Delivery: STT 0.1% each side + brokerage/GST/stamp ≈ 10–15 bps. Intraday: ~3–6 bps.")
    mname = st.selectbox("Model", list(res["ho_pred"]))
    eq_s, eq_b, s, b, trades = backtest(res, mname, cost)
    fig = go.Figure()
    fig.add_scatter(x=eq_s.index, y=eq_s, name=f"{mname} (long / cash)")
    fig.add_scatter(x=eq_b.index, y=eq_b, name="Buy & hold")
    fig.update_layout(height=380, yaxis_title="Growth of ₹1")
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(pd.DataFrame({"Strategy": s, "Buy & hold": b}).T.style.format(
        {"Return": "{:+.1%}", "CAGR": "{:+.1%}", "Sharpe": "{:.2f}", "MaxDD": "{:.1%}"}), use_container_width=True)
    st.caption(f"{trades} position changes. Long-or-cash only (no shorting: retail short-selling in Indian cash equities is intraday-only). "
               f"Sharpe uses a {RF_INDIA:.1%} risk-free rate. Out-of-sample window only; no slippage modelled.")

with tabs[3]:
    st.write(f"**Method:** {dict(qa='QUBO feature selection', pca='PCA', none='None')[c['red_mode']]}  ·  features available: {res['X'].shape[1]}")
    if c["red_mode"] == "qa":
        st.success("Selected by the QUBO (fit on training data only): " + ", ".join(res["sel"]))
    corr = res["X"].corrwith(res["y"]).abs().sort_values(ascending=False)
    st.plotly_chart(go.Figure(go.Bar(x=corr.index, y=corr.values)).update_layout(
        title="|correlation| of each indicator with next-period direction", height=350), use_container_width=True)
    st.caption("Correlations this low (typically < 0.05) are exactly why high accuracy should not be expected.")

with tabs[4]:
    d = df.tail(400)
    fig = go.Figure(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price"))
    for n in (20, 50):
        fig.add_scatter(x=d.index, y=df.Close.rolling(n).mean().reindex(d.index), name=f"SMA{n}")
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, yaxis_title="₹")
    st.plotly_chart(fig, use_container_width=True)
