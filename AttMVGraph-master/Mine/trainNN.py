# trainnn_pairs_stream.py
# -*- coding: utf-8 -*-
import numpy as np, gc
from keras.models import Sequential
from keras.layers import Dense, Dropout, BatchNormalization, LeakyReLU
from keras import backend as K

def _build_model(input_dim: int):
    model = Sequential()
    model.add(Dense(1024, input_dim=input_dim))
    model.add(BatchNormalization())
    model.add(LeakyReLU())
    model.add(Dropout(0.3))
    model.add(Dense(512))
    model.add(BatchNormalization())
    model.add(LeakyReLU())
    model.add(Dropout(0.3))
    model.add(Dense(1, activation='sigmoid'))
    model.compile(loss='binary_crossentropy', optimizer='adam')
    return model

def _make_pair_batch(indices, z_sm, z_mi, y_pairs, four_d=True):

    indices = np.asarray(indices, dtype=np.int64)
    M = z_mi.shape[0]
    sm = indices // M
    mi = indices %  M
    A = z_sm[sm]                  # [B,d]
    B = z_mi[mi]                  # [B,d]
    if four_d:
        X = np.concatenate([A, B, A * B, np.abs(A - B)], axis=1)
    else:
        X = np.concatenate([A, B], axis=1)
    y = y_pairs[indices].astype(np.float32).reshape(-1, 1)
    return X, y

def _iter_minibatches(idxs, batch_size):
    n = len(idxs)
    for s in range(0, n, batch_size):
        e = min(s + batch_size, n)
        yield idxs[s:e]

def _predict_scores_on_indices(model, idxs, z_sm, z_mi, y_pairs, batch_size=8192, four_d=True):

    out = np.empty((len(idxs),), dtype=np.float32)
    cursor = 0
    for chunk in _iter_minibatches(idxs, batch_size):
        Xc, _ = _make_pair_batch(chunk, z_sm, z_mi, y_pairs, four_d=four_d)
        sc = model.predict(Xc, batch_size=batch_size, verbose=0).ravel().astype(np.float32)
        out[cursor: cursor + len(chunk)] = sc
        cursor += len(chunk)
    return out

def train_nn(
    z_sm, z_mi, y_pairs, tr_indices, te_indices,
    total_epochs=50, pos_weight=5.0, batch_size=128,
    dns_interval=10, hard_neg_ratio=0.20, warmup_epochs=9,
    four_d=True, test_balance=True, predict_batch=8192
):

    y_pairs = np.asarray(y_pairs, dtype=np.int32).reshape(-1)
    tr_indices = np.asarray(tr_indices, dtype=np.int64)
    te_indices = np.asarray(te_indices, dtype=np.int64)


    y_tr = y_pairs[tr_indices]
    pos_tr = tr_indices[y_tr == 1]
    neg_tr = tr_indices[y_tr == 0]
    n_pos = len(pos_tr)
    if n_pos == 0 or len(neg_tr) == 0:

        return np.full((te_indices.size, 1), 0.5, dtype=np.float32), y_pairs[te_indices].reshape(-1, 1)


    init_neg = np.random.choice(neg_tr, size=n_pos, replace=False)
    used_neg = set(init_neg.tolist())
    unused_neg = set(neg_tr.tolist()) - used_neg

    sampled = np.concatenate([pos_tr, init_neg])
    np.random.shuffle(sampled)


    d = z_sm.shape[1]
    in_dim = d * (4 if four_d else 2)
    model = _build_model(in_dim)

    # —— train —— #
    for epoch in range(total_epochs):
        if (epoch + 1) % 10 == 0 or epoch == 0:
            print(f"Epoch {epoch+1}/{total_epochs} (train size: {len(sampled)})")

        for chunk in _iter_minibatches(sampled, batch_size):
            Xb, yb = _make_pair_batch(chunk, z_sm, z_mi, y_pairs, four_d=four_d)
            w = np.where(yb.reshape(-1) == 1, float(pos_weight), 1.0).astype(np.float32)
            model.fit(Xb, yb, epochs=1, batch_size=batch_size, verbose=0, sample_weight=w)

        # Dynamic Hard Negative Mining（top-k）
        if (epoch + 1) > warmup_epochs and (epoch + 1) % dns_interval == 0 and len(unused_neg) > 0:
            unused_list = np.array(list(unused_neg), dtype=np.int64)
            scores = _predict_scores_on_indices(model, unused_list, z_sm, z_mi, y_pairs,
                                                batch_size=predict_batch, four_d=four_d)
            k = int(hard_neg_ratio * n_pos)
            k = min(k, unused_list.size)
            if k > 0:
                hard_pick = unused_list[np.argsort(-scores)[:k]]
                sampled = np.concatenate([sampled, hard_pick])
                used_neg.update(hard_pick.tolist())
                unused_neg -= set(hard_pick.tolist())
                print(f"  +Hard sample {k}  -> train size={len(sampled)}")

    y_te = y_pairs[te_indices]
    pos_te = te_indices[y_te == 1]
    neg_te = te_indices[y_te == 0]
    if test_balance and len(pos_te) > 0 and len(neg_te) > 0:
        neg_pick = np.random.choice(neg_te, size=len(pos_te), replace=False)
        sel = np.concatenate([pos_te, neg_pick])
        np.random.shuffle(sel)
    else:
        sel = te_indices

    y_prob = _predict_scores_on_indices(model, sel, z_sm, z_mi, y_pairs,
                                        batch_size=predict_batch, four_d=four_d).reshape(-1, 1)
    y_true = y_pairs[sel].reshape(-1, 1).astype(np.int32)

    # Cleanup
    del model; K.clear_session(); gc.collect()
    return y_prob, y_true