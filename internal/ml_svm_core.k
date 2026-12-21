namespace ml_svm_core;

import std;
import math;

inline fn vec_norm(w: const f64[:], n: i64) -> f64 {
    var s = 0.0;
    for i in 0..n { s += w[i] * w[i]; }
    return sqrt(s);
}
