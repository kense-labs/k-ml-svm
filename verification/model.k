import std;
import ml_svm from "..";

fn law(index: i64, expected: bool, actual: bool, post: bool) {
    print(index, " ", if expected { 1 } else { 0 }, " ", if actual { 1 } else { 0 }, " ", if post { 1 } else { 0 });
}

fn main() {
    var idx: i64 = 0;
    let labels = [-1, 0, 1];
    for w_zero in 0..2 {
        let w = if w_zero == 1 { [0.0, 0.0] } else { [1.0, 0.0] };
        for li in 0..3 {
            let lbl = labels[li];
            for xv in -1..2 {
                let x = [(xv * 2) * 1.0, 0.0];
                let res = ml_svm::classify_margin(w[..], x[..], 0.0, lbl);
                let expected = w_zero == 0 && (lbl == -1 || lbl == 1);
                let post = if expected {
                    res.rc == 0 && res.hinge_loss >= 0.0 && (res.pred_label == 1 || res.pred_label == -1)
                } else {
                    res.rc > 0
                };
                law(idx, expected, res.ok, post);
                idx += 1;
            }
        }
    }
}
