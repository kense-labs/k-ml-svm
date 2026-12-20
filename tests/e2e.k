import std;
import math;
import ml_svm from "..";

fn main() {
    let w = [3.0, 4.0];
    let x = [1.0, 1.0];
    let r = ml_svm::classify_margin(w[..], x[..], 0.0, 1);
    assert(r.ok && abs(r.score - 7.0) < 1.0e-12 && abs(r.geom_margin - 1.4) < 1.0e-12 && abs(r.hinge_loss) < 1.0e-12 && r.pred_label == 1);

    let zw = [0.0, 0.0];
    let bad = ml_svm::classify_margin(zw[..], x[..], 0.0, 1);
    assert(!bad.ok && bad.rc == 2);
    assert(ml_svm::svm_diagnostic(bad.rc) == "zero weight vector norm");

    let b1 = ml_svm::classify_margin(w[..], x[..], 0.0, 0);
    assert(!b1.ok && b1.rc == 1);
    assert(ml_svm::svm_diagnostic(0) == "ok");
    assert(ml_svm::svm_diagnostic(1) == "invalid feature dimensions or label not in {-1, +1}");
    print("E2E OK");
}
