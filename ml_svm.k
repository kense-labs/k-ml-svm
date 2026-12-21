namespace ml_svm;

import std;
import math;
import .internal.ml_svm_core;

struct SvmMargin {
    ok:          bool = false,
    rc:          i64  = 0,
    score:       f64  = 0.0,
    geom_margin: f64  = 0.0,
    hinge_loss:  f64  = 0.0,
    pred_label:  i64  = 0,
}

inline fn svm_diagnostic(rc: i64) -> const u8[:] {
    if rc == 0 { return "ok"; }
    if rc == 1 { return "invalid feature dimensions or label not in {-1, +1}"; }
    return "zero weight vector norm";
}

inline fn classify_margin(w: const f64[:], x: const f64[:], bias: f64, true_label: i64) -> SvmMargin {
    let n = w.len;
    if n < 1 || x.len != n || (true_label != -1 && true_label != 1) {
        return SvmMargin { ok: false, rc: 1, .. };
    }
    let norm_w = ml_svm_core::vec_norm(w, n);
    if norm_w <= 1.0e-12 {
        return SvmMargin { ok: false, rc: 2, .. };
    }
    var sc = bias;
    for i in 0..n { sc += w[i] * x[i]; }
    let yf = (true_label * 1.0) * sc;
    let hinge = if 1.0 - yf > 0.0 { 1.0 - yf } else { 0.0 };
    let pred: i64 = if sc >= 0.0 { 1 } else { -1 };
    return SvmMargin { ok: true, rc: 0, score: sc, geom_margin: yf / norm_w, hinge_loss: hinge, pred_label: pred };
}
