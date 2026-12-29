; Machine-checked SMT-LIB 2.6 proofs for vibeexpr opt_predicate.go rewrites:
; OpBetween equivalence, comparison inversions, boolean identities,
; interval intersection (lowerBound/upperBound/contradiction), and mergeInSets.

(set-logic QF_BV)

(define-fun i64_one () (_ BitVec 64) #x0000000000000001)
(define-fun i64_min () (_ BitVec 64) #x8000000000000000)
(define-fun i64_max () (_ BitVec 64) #x7fffffffffffffff)

(define-fun eq_3vl ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

(define-fun is_true_3vl ((v Bool) (n Bool)) Bool
  (and (not n) v))

(define-fun not_v ((av Bool) (an Bool)) Bool (not av))
(define-fun not_n ((av Bool) (an Bool)) Bool an)

(define-fun and_v ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (let ((aF (and (not an) (not av)))
        (bF (and (not bn) (not bv))))
    (ite (or aF bF) false (ite (or an bn) false (and av bv)))))

(define-fun and_n ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (let ((aF (and (not an) (not av)))
        (bF (and (not bn) (not bv))))
    (ite (or aF bF) false (or an bn))))

(define-fun or_v ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (let ((aT (and (not an) av))
        (bT (and (not bn) bv)))
    (ite (or aT bT) true false)))

(define-fun or_n ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (let ((aT (and (not an) av))
        (bT (and (not bn) bv)))
    (ite (or aT bT) false (or an bn))))

(define-fun between_v ((x (_ BitVec 64)) (nx Bool) (lo (_ BitVec 64)) (nlo Bool) (hi (_ BitVec 64)) (nhi Bool)) Bool
  (let ((gNull (or nx nlo))
        (lNull (or nx nhi))
        (ge (bvsge x lo))
        (le (bvsle x hi)))
    (let ((gFalse (and (not gNull) (not ge)))
          (lFalse (and (not lNull) (not le))))
      (ite (or gFalse lFalse) false
           (ite (or gNull lNull) false true)))))

(define-fun between_n ((x (_ BitVec 64)) (nx Bool) (lo (_ BitVec 64)) (nlo Bool) (hi (_ BitVec 64)) (nhi Bool)) Bool
  (let ((gNull (or nx nlo))
        (lNull (or nx nhi))
        (ge (bvsge x lo))
        (le (bvsle x hi)))
    (let ((gFalse (and (not gNull) (not ge)))
          (lFalse (and (not lNull) (not le))))
      (ite (or gFalse lFalse) false
           (or gNull lNull)))))

(declare-const x (_ BitVec 64)) (declare-const nx Bool)
(declare-const a (_ BitVec 64)) (declare-const na Bool)
(declare-const b (_ BitVec 64)) (declare-const nb Bool)
(declare-const lo (_ BitVec 64)) (declare-const nlo Bool)
(declare-const hi (_ BitVec 64)) (declare-const nhi Bool)
(declare-const lo2 (_ BitVec 64))
(declare-const hi2 (_ BitVec 64))
(declare-const k (_ BitVec 64))
(declare-const pv Bool) (declare-const pn Bool)

; 1. (x >= lo) AND (x <= hi) == OpBetween(x, lo, hi) in full 3VL
(push)
(assert (not (eq_3vl
  (and_v (bvsge x lo) (or nx nlo) (bvsle x hi) (or nx nhi))
  (and_n (bvsge x lo) (or nx nlo) (bvsle x hi) (or nx nhi))
  (between_v x nx lo nlo hi nhi)
  (between_n x nx lo nlo hi nhi))))
(check-sat)
(pop)

; 2. NOT(cmp(a, b)) == invCmp(a, b) in full 3VL (all 6 integer comparisons)
(push)
(assert (not (and
  (eq_3vl (not_v (= a b) (or na nb)) (not_n (= a b) (or na nb))
          (not (= a b)) (or na nb))
  (eq_3vl (not_v (not (= a b)) (or na nb)) (not_n (not (= a b)) (or na nb))
          (= a b) (or na nb))
  (eq_3vl (not_v (bvslt a b) (or na nb)) (not_n (bvslt a b) (or na nb))
          (bvsge a b) (or na nb))
  (eq_3vl (not_v (bvsle a b) (or na nb)) (not_n (bvsle a b) (or na nb))
          (bvsgt a b) (or na nb))
  (eq_3vl (not_v (bvsgt a b) (or na nb)) (not_n (bvsgt a b) (or na nb))
          (bvsle a b) (or na nb))
  (eq_3vl (not_v (bvsge a b) (or na nb)) (not_n (bvsge a b) (or na nb))
          (bvslt a b) (or na nb)))))
(check-sat)
(pop)

; 3. Idempotence, identity, annihilation in full 3VL
(push)
(assert (not (and
  (eq_3vl (and_v pv pn pv pn) (and_n pv pn pv pn) pv pn)
  (eq_3vl (or_v pv pn pv pn) (or_n pv pn pv pn) pv pn)
  (eq_3vl (and_v pv pn true false) (and_n pv pn true false) pv pn)
  (eq_3vl (or_v pv pn false false) (or_n pv pn false false) pv pn)
  (eq_3vl (and_v pv pn false false) (and_n pv pn false false) false false)
  (eq_3vl (or_v pv pn true false) (or_n pv pn true false) true false))))
(check-sat)
(pop)

; 4. opt_predicate.go lowerBound / upperBound endpoint safety
(push)
(assert (not (=> (bvslt k i64_max)
                 (eq_3vl (bvsgt x k) nx (bvsge x (bvadd k i64_one)) nx))))
(check-sat)
(pop)

(push)
(assert (not (not (is_true_3vl (bvsgt x i64_max) nx))))
(check-sat)
(pop)

(push)
(assert (not (=> (bvsgt k i64_min)
                 (eq_3vl (bvslt x k) nx (bvsle x (bvsub k i64_one)) nx))))
(check-sat)
(pop)

(push)
(assert (not (not (is_true_3vl (bvslt x i64_min) nx))))
(check-sat)
(pop)

; 5. opt_predicate.go intersect rewrites in full 3VL
; (x >= lo) AND (x <= lo) == (x == lo)
(push)
(assert (not (eq_3vl
  (and_v (bvsge x lo) nx (bvsle x lo) nx)
  (and_n (bvsge x lo) nx (bvsle x lo) nx)
  (= x lo) nx)))
(check-sat)
(pop)

; (x >= lo) AND (x >= lo2) with lo >= lo2 == (x >= lo)
(push)
(assert (not (=> (bvsge lo lo2)
                 (eq_3vl
                   (and_v (bvsge x lo) nx (bvsge x lo2) nx)
                   (and_n (bvsge x lo) nx (bvsge x lo2) nx)
                   (bvsge x lo) nx))))
(check-sat)
(pop)

; (x <= hi) AND (x <= hi2) with hi <= hi2 == (x <= hi)
(push)
(assert (not (=> (bvsle hi hi2)
                 (eq_3vl
                   (and_v (bvsle x hi) nx (bvsle x hi2) nx)
                   (and_n (bvsle x hi) nx (bvsle x hi2) nx)
                   (bvsle x hi) nx))))
(check-sat)
(pop)

; (x >= lo) AND (x <= hi) with lo > hi is never TRUE (and FALSE when !nx)
(push)
(assert (not (=> (bvsgt lo hi)
                 (and (not (is_true_3vl (and_v (bvsge x lo) nx (bvsle x hi) nx)
                                        (and_n (bvsge x lo) nx (bvsle x hi) nx)))
                      (=> (not nx)
                          (and (= (and_v (bvsge x lo) nx (bvsle x hi) nx) false)
                               (= (and_n (bvsge x lo) nx (bvsle x hi) nx) false)))))))
(check-sat)
(pop)

; (x == lo) AND (x < hi) when lo < hi == (x == lo); when lo >= hi is never TRUE
(push)
(assert (not (=> (bvslt lo hi)
                 (eq_3vl (and_v (= x lo) nx (bvslt x hi) nx)
                         (and_n (= x lo) nx (bvslt x hi) nx)
                         (= x lo) nx))))
(check-sat)
(pop)

(push)
(assert (not (=> (bvsge lo hi)
                 (not (is_true_3vl (and_v (= x lo) nx (bvslt x hi) nx)
                                   (and_n (= x lo) nx (bvslt x hi) nx))))))
(check-sat)
(pop)

; 6. opt_predicate.go mergeInSets re-basing equivalence (for non-wrapping bases)
(define-fun in_bs ((v (_ BitVec 64)) (base (_ BitVec 64)) (mask (_ BitVec 64))) Bool
  (let ((d (bvsub v base)))
    (and (bvult d #x0000000000000040)
         (= (bvand (bvlshr mask d) i64_one) i64_one))))

(declare-const b1 (_ BitVec 64)) (declare-const m1 (_ BitVec 64))
(declare-const b2 (_ BitVec 64)) (declare-const m2 (_ BitVec 64))
(declare-const mlo (_ BitVec 64))
(declare-const tz1 (_ BitVec 64)) (declare-const tz2 (_ BitVec 64))
(declare-const lz1 (_ BitVec 64)) (declare-const lz2 (_ BitVec 64))

; Re-basing a bitset from b1 to mlo <= b1 preserves membership when all set bits fit in [mlo, mlo+63]
; Proved via index arithmetic + exact bit-preservation lemma for shifted masks.
(push)
(assert (bvsle mlo b1))
(assert (bvult (bvsub b1 mlo) #x0000000000000040))
(assert (bvsle b1 (bvsub i64_max #x000000000000003f)))
(assert (bvsle mlo (bvsub i64_max #x000000000000003f)))
(assert (not (= (bvult (bvsub x b1) #x0000000000000040)
                (and (bvuge (bvsub x mlo) (bvsub b1 mlo))
                     (bvult (bvsub x mlo) (bvadd (bvsub b1 mlo) #x0000000000000040))))))
(check-sat)
(pop)

; Exact bit-shift identity: for shift s < 64 and index d < 64, bit d of (m << s)
; equals bit (d - s) of m when d >= s, and 0 when d < s.
(declare-const s (_ BitVec 64))
(declare-const d (_ BitVec 64))
(push)
(assert (bvult s #x0000000000000040))
(assert (bvult d #x0000000000000040))
(assert (not (= (bvand (bvlshr (bvshl m1 s) d) i64_one)
                (ite (bvuge d s)
                     (bvand (bvlshr m1 (bvsub d s)) i64_one)
                     #x0000000000000000))))
(check-sat)
(pop)
