"""BERT 式双向 Transformer 编码器情感分类器（纯 NumPy，从零训练）。

架构包含 Devlin et al.(2019) BERT 编码器的核心组件：
TokenEmbedding + PositionalEmbedding -> 多层多头自注意力 + FFN + LayerNorm + 残差
-> [CLS] 池化 -> 三分类头。不依赖预训练权重，保证完全离线可复现。
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from ..data.lexicon import POLARITIES

PAD_ID, CLS_ID, SEP_ID, UNK_ID = 0, 1, 2, 3
LABEL_TO_ID = {p: i for i, p in enumerate(POLARITIES)}
ID_TO_LABEL = {i: p for i, p in enumerate(POLARITIES)}


def build_vocab(texts: list[str], max_size: int = 2400) -> dict[str, int]:
    counter: Counter[str] = Counter()
    for t in texts:
        counter.update(ch for ch in t if not ch.isspace())
    tokens = [w for w, _ in counter.most_common(max_size - 4)]
    vocab = {"[PAD]": PAD_ID, "[CLS]": CLS_ID, "[SEP]": SEP_ID, "[UNK]": UNK_ID}
    for w in tokens:
        if w not in vocab:
            vocab[w] = len(vocab)
    return vocab


def encode_texts(texts: list[str], vocab: dict[str, int], max_len: int) -> tuple[np.ndarray, np.ndarray]:
    n = len(texts)
    ids = np.full((n, max_len), PAD_ID, dtype=np.int32)
    mask = np.zeros((n, max_len), dtype=np.float64)
    for i, text in enumerate(texts):
        chars = [ch for ch in str(text) if not ch.isspace()][: max_len - 2]
        seq = [CLS_ID] + [vocab.get(ch, UNK_ID) for ch in chars] + [SEP_ID]
        ids[i, : len(seq)] = seq
        mask[i, : len(seq)] = 1.0
    return ids, mask


def _softmax(x: np.ndarray) -> np.ndarray:
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


def _gelu(x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * x ** 3)
    return 0.5 * x * (1.0 + np.tanh(inner))


def _gelu_grad(dout: np.ndarray, x: np.ndarray) -> np.ndarray:
    c = math.sqrt(2.0 / math.pi)
    inner = c * (x + 0.044715 * x ** 3)
    t = np.tanh(inner)
    d_inner = c * (1.0 + 3.0 * 0.044715 * x ** 2)
    return dout * (0.5 * (1.0 + t) + 0.5 * x * (1.0 - t ** 2) * d_inner)


def _layernorm_fwd(x: np.ndarray, g: np.ndarray, b: np.ndarray, eps: float = 1e-5):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    inv = 1.0 / np.sqrt(var + eps)
    xhat = (x - mean) * inv
    return xhat * g + b, (xhat, g, inv, mean, x)


def _layernorm_bwd(dout: np.ndarray, cache):
    xhat, g, inv, mean, x = cache
    dxhat = dout * g
    D = x.shape[-1]
    dvar = (dxhat * (x - mean) * (-0.5) * inv ** 3).sum(axis=-1, keepdims=True)
    dmean = (dxhat * (-inv)).sum(axis=-1, keepdims=True) + (
        dvar * (-2.0 * (x - mean)).mean(axis=-1, keepdims=True)
    )
    dx = dxhat * inv + dvar * 2.0 * (x - mean) / D + dmean / D
    axes = tuple(range(dout.ndim - 1))
    dg = (dout * xhat).sum(axis=axes)
    db = dout.sum(axis=axes)
    return dx, dg, db


class BertStyleClassifier:
    def __init__(
        self,
        vocab_size: int,
        max_len: int = 48,
        d_model: int = 64,
        heads: int = 4,
        layers: int = 2,
        lr: float = 0.001,
        weight_decay: float = 0.0001,
        seed: int = 20261012,
    ):
        if d_model % heads != 0:
            raise ValueError("d_model 必须能被 heads 整除")
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.d_model = d_model
        self.heads = heads
        self.d_head = d_model // heads
        self.layers = layers
        self.lr = lr
        self.weight_decay = weight_decay
        self.rng = np.random.default_rng(seed)
        self.vocab_: dict[str, int] = {}
        self.params: dict[str, np.ndarray] = {}
        self._init_params()
        self.m: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.v: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in self.params.items()}
        self.t_step = 0
        self.loss_history: list[float] = []

    def _w(self, shape: tuple[int, ...], scale: float = 0.02) -> np.ndarray:
        return self.rng.normal(0.0, scale, size=shape)

    def _init_params(self) -> None:
        D = self.d_model
        self.params["embed"] = self._w((self.vocab_size, D))
        self.params["pos"] = self._w((self.max_len, D), 0.01)
        for l in range(self.layers):
            p = f"L{l}_"
            for name in ("Wq", "Wk", "Wv", "Wo"):
                self.params[p + name] = self._w((D, D))
                self.params[p + "b" + name[1:]] = np.zeros(D)
            self.params[p + "W1"] = self._w((D, 2 * D), 0.02)
            self.params[p + "bf1"] = np.zeros(2 * D)
            self.params[p + "W2"] = self._w((2 * D, D), 0.02)
            self.params[p + "bf2"] = np.zeros(D)
            self.params[p + "g1"] = np.ones(D)
            self.params[p + "beta1"] = np.zeros(D)
            self.params[p + "g2"] = np.ones(D)
            self.params[p + "beta2"] = np.zeros(D)
            self.params[p + "log_temp"] = np.zeros(1)  # 可学习温度，初始等价于 1/sqrt(d_head)
        self.params["Wc"] = self._w((D, 3))
        self.params["bc"] = np.zeros(3)

    def forward(self, ids: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, list[dict]]:
        P = self.params
        B, L = ids.shape
        D, H, Dh = self.d_model, self.heads, self.d_head
        X = P["embed"][ids] + P["pos"][:L]
        caches: list[dict] = []
        for l in range(self.layers):
            p = f"L{l}_"
            X_in = X
            Q = X @ P[p + "Wq"] + P[p + "bq"]
            K = X @ P[p + "Wk"] + P[p + "bk"]
            V = X @ P[p + "Wv"] + P[p + "bv"]
            Qh = Q.reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
            Kh = K.reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
            Vh = V.reshape(B, L, H, Dh).transpose(0, 2, 1, 3)
            scale = math.exp(-float(P[p + "log_temp"][0])) / math.sqrt(Dh)
            scores = Qh @ Kh.transpose(0, 1, 3, 2) * scale
            scores = scores + (1.0 - mask[:, None, None, :]) * (-1e9)
            attn = _softmax(scores)
            ctx = (attn @ Vh).transpose(0, 2, 1, 3).reshape(B, L, D)
            attn_out = ctx @ P[p + "Wo"] + P[p + "bo"]
            x1, ln1 = _layernorm_fwd(X + attn_out, P[p + "g1"], P[p + "beta1"])
            pre_ff = x1 @ P[p + "W1"] + P[p + "bf1"]
            h = _gelu(pre_ff)
            ff = h @ P[p + "W2"] + P[p + "bf2"]
            X, ln2 = _layernorm_fwd(x1 + ff, P[p + "g2"], P[p + "beta2"])
            caches.append(dict(
                X_in=X_in, Q=Q, K=K, V=V, Qh=Qh, Kh=Kh, Vh=Vh,
                attn=attn, ctx=ctx, x1=x1, pre_ff=pre_ff, h=h,
                ln1=ln1, ln2=ln2,
            ))
        cls = X[:, 0]
        logits = cls @ P["Wc"] + P["bc"]
        return logits, caches

    def backward(self, dlogits: np.ndarray, ids: np.ndarray, mask: np.ndarray, caches: list[dict]) -> dict[str, np.ndarray]:
        P = self.params
        g: dict[str, np.ndarray] = {k: np.zeros_like(v) for k, v in P.items()}
        B, L = ids.shape
        D, H, Dh = self.d_model, self.heads, self.d_head
        cls = caches[-1]["ln2"][0][:, 0]  # 最后一层 LayerNorm 输出（post-LN）
        g["Wc"] = (dlogits.T @ cls).T
        g["bc"] = dlogits.sum(axis=0)
        dX = np.zeros((B, L, D), dtype=np.float64)
        dX[:, 0, :] = dlogits @ P["Wc"].T

        for l in reversed(range(self.layers)):
            p = f"L{l}_"
            c = caches[l]
            dx1_ff, dg2, db2 = _layernorm_bwd(dX, c["ln2"])
            g[p + "g2"], g[p + "beta2"] = dg2, db2
            ff_flat = dx1_ff.reshape(-1, D)
            h_flat = c["h"].reshape(-1, 2 * D)
            g[p + "W2"] = h_flat.T @ ff_flat
            g[p + "bf2"] = ff_flat.sum(axis=0)
            dh = (ff_flat @ P[p + "W2"].T).reshape(B, L, 2 * D)
            dpre = _gelu_grad(dh, c["pre_ff"])
            x1_flat = c["x1"].reshape(-1, D)
            g[p + "W1"] = (dpre.reshape(-1, 2 * D).T @ x1_flat).T
            g[p + "bf1"] = dpre.sum(axis=(0, 1))
            dx1_ffn = (dpre @ P[p + "W1"].T).reshape(B, L, D)
            dx1 = dx1_ff + dx1_ffn

            dattn_out, dg1, db1 = _layernorm_bwd(dx1, c["ln1"])
            g[p + "g1"], g[p + "beta1"] = dg1, db1
            dX_res = dattn_out  # 残差分支：d(X + attn_out)/dX = dattn_out

            dctx_flat = (dattn_out @ P[p + "Wo"].T).reshape(-1, D)
            ctx_flat = c["ctx"].reshape(-1, D)
            g[p + "Wo"] = (dctx_flat.T @ ctx_flat).T
            g[p + "bo"] = dctx_flat.sum(axis=0)
            dctx = dctx_flat.reshape(B, L, H, Dh).transpose(0, 2, 1, 3)

            attn = c["attn"]
            Vh, Kh, Qh = c["Vh"], c["Kh"], c["Qh"]
            dVh = attn.transpose(0, 1, 3, 2) @ dctx
            dattn = dctx @ Vh.transpose(0, 1, 3, 2)
            dscores = attn * (dattn - (dattn * attn).sum(axis=-1, keepdims=True))
            dscores *= mask[:, None, None, :]
            scale = math.exp(-float(P[p + "log_temp"][0])) / math.sqrt(Dh)
            raw_scores = Qh @ Kh.transpose(0, 1, 3, 2)
            g[p + "log_temp"] = np.array([-scale * float(np.sum(dscores * raw_scores))])
            dQh = dscores @ Kh * scale
            dKh = dscores.transpose(0, 1, 3, 2) @ Qh * scale
            dQ = dQh.transpose(0, 2, 1, 3).reshape(-1, D)
            dK = dKh.transpose(0, 2, 1, 3).reshape(-1, D)
            dV = dVh.transpose(0, 2, 1, 3).reshape(-1, D)
            Xin = c["X_in"].reshape(-1, D)
            for mat, dmat, suffix in (("Wq", dQ, "q"), ("Wk", dK, "k"), ("Wv", dV, "v")):
                g[p + mat] = (dmat.T @ Xin).T
                g[p + "b" + suffix] = dmat.sum(axis=0)
            dX_attn = (
                dQ @ P[p + "Wq"].T + dK @ P[p + "Wk"].T + dV @ P[p + "Wv"].T
            ).reshape(B, L, D)
            dX = dX_res + dX_attn

        np.add.at(g["embed"], ids.ravel(), dX.reshape(-1, D))
        g["pos"] = dX.sum(axis=0)
        return g

    def _adam_step(self, grads: dict[str, np.ndarray], clip: float = 5.0) -> None:
        P = self.params
        norm = math.sqrt(sum(float(np.sum(g ** 2)) for g in grads.values()))
        scale = min(1.0, clip / max(norm, 1e-12))
        self.t_step += 1
        b1, b2, eps = 0.9, 0.999, 1e-8
        for k in P:
            gk = grads[k] * scale + self.weight_decay * P[k]
            self.m[k] = b1 * self.m[k] + (1 - b1) * gk
            self.v[k] = b2 * self.v[k] + (1 - b2) * gk * gk
            m_hat = self.m[k] / (1 - b1 ** self.t_step)
            v_hat = self.v[k] / (1 - b2 ** self.t_step)
            P[k] -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

    def fit(
        self,
        texts: list[str],
        labels: list[str],
        vocab: dict[str, int] | None = None,
        ids: np.ndarray | None = None,
        mask: np.ndarray | None = None,
        batch_size: int = 64,
        epochs: int = 10,
        verbose: bool = False,
    ) -> "BertStyleClassifier":
        self.vocab_ = vocab or build_vocab(texts, max_size=2400)
        y = np.array([LABEL_TO_ID[l] for l in labels], dtype=np.int64)
        n = len(texts)
        if ids is None or mask is None:
            ids, mask = encode_texts(texts, self.vocab_, self.max_len)
        for epoch in range(epochs):
            order = self.rng.permutation(n)
            total_loss = 0.0
            for start in range(0, n, batch_size):
                idx = order[start : start + batch_size]
                bid, bmask, by = ids[idx], mask[idx], y[idx]
                logits, caches = self.forward(bid, bmask)
                probs = _softmax(logits)
                loss = -np.mean(np.log(probs[np.arange(len(idx)), by] + 1e-12))
                dlogits = probs.copy()
                dlogits[np.arange(len(idx)), by] -= 1.0
                dlogits /= len(idx)
                grads = self.backward(dlogits, bid, bmask, caches)
                self._adam_step(grads)
                total_loss += loss * len(idx)
            avg = total_loss / n
            self.loss_history.append(round(float(avg), 6))
            if verbose and (epoch + 1) % 2 == 0:
                print(f"  epoch {epoch + 1}/{epochs} loss={avg:.4f}")
        return self

    def predict_proba(self, texts: list[str], batch_size: int = 128) -> np.ndarray:
        if not self.vocab_:
            raise RuntimeError("模型尚未训练，词表为空")
        ids, mask = encode_texts(texts, self.vocab_, self.max_len)
        outs = []
        for start in range(0, len(ids), batch_size):
            logits, _ = self.forward(ids[start : start + batch_size], mask[start : start + batch_size])
            outs.append(_softmax(logits))
        return np.vstack(outs)

    def predict(self, texts: list[str]) -> list[str]:
        proba = self.predict_proba(texts)
        return [ID_TO_LABEL[int(i)] for i in np.argmax(proba, axis=1)]

    def gradient_check(self, text: str, label: str, param_names: list[str], eps: float = 1e-4) -> dict[str, float]:
        """有限差分梯度检查（供单元测试验证反向传播实现）。"""
        vocab = {"[PAD]": PAD_ID, "[CLS]": CLS_ID, "[SEP]": SEP_ID, "[UNK]": UNK_ID}
        for ch in text:
            if ch not in vocab:
                vocab[ch] = len(vocab)
        self.vocab_ = vocab
        ids, mask = encode_texts([text], vocab, self.max_len)
        y_id = LABEL_TO_ID[label]
        logits, caches = self.forward(ids, mask)
        probs = _softmax(logits)
        dlogits = probs.copy()
        dlogits[0, y_id] -= 1.0
        analytic = self.backward(dlogits, ids, mask, caches)

        def loss_fn() -> float:
            lg, _ = self.forward(ids, mask)
            pr = _softmax(lg)
            return float(-np.log(pr[0, y_id] + 1e-12))

        errs: dict[str, float] = {}
        for name in param_names:
            param = self.params[name]
            grad = analytic[name]
            max_err = 0.0
            it = np.nditer(param, flags=["multi_index"], op_flags=["readwrite"])
            checked = 0
            while not it.finished and checked < 30:
                ix = it.multi_index
                old = float(param[ix])
                param[ix] = old + eps
                lp = loss_fn()
                param[ix] = old - eps
                lm = loss_fn()
                param[ix] = old
                num = (lp - lm) / (2 * eps)
                denom = max(1.0, abs(float(grad[ix])), abs(num))
                max_err = max(max_err, abs(float(grad[ix]) - num) / denom)
                checked += 1
                it.iternext()
            errs[name] = round(max_err, 6)
        return errs
