; Machine-checked SMT-LIB 2.6 proofs for vibeexpr zone-map BlockSkip (alwaysFN)
; and BlockAllMatch soundness across full 64-bit signed domain with NULLs.
; Models exact conditions from opt_predicate.go (foldCompare, foldPredicate,
; foldAnd, foldOr) and opt.go (inSetRange).

(set-logic QF_BV)

(define-fun i64_one () (_ BitVec 64) #x0000000000000001)
(define-fun i64_max () (_ BitVec 64) #x7fffffffffffffff)
(define-fun i64_63  () (_ BitVec 64) #x000000000000003f)
(define-fun i64_64  () (_ BitVec 64) #x0000000000000040)

(define-fun is_true ((v Bool) (n Bool)) Bool (and (not n) v))
(define-fun not_true ((v Bool) (n Bool)) Bool (or n (not v)))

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

(declare-const a (_ BitVec 64)) (declare-const na Bool)
(declare-const b (_ BitVec 64)) (declare-const nb Bool)
(declare-const c (_ BitVec 64)) (declare-const nc Bool)
(declare-const a_lo (_ BitVec 64)) (declare-const a_hi (_ BitVec 64))
(declare-const b_lo (_ BitVec 64)) (declare-const b_hi (_ BitVec 64))
(declare-const c_lo (_ BitVec 64)) (declare-const c_hi (_ BitVec 64))
(declare-const base (_ BitVec 64)) (declare-const mask (_ BitVec 64))
(declare-const pv Bool) (declare-const pn Bool)
(declare-const qv Bool) (declare-const qn Bool)

(define-fun in_range ((v (_ BitVec 64)) (lo (_ BitVec 64)) (hi (_ BitVec 64))) Bool
  (and (bvsle lo v) (bvsle v hi)))

; 1. OpEq zone-map BlockSkip (arbitrary nulls) & BlockAllMatch (!na && !nb)
(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (or (bvslt a_hi b_lo) (bvslt b_hi a_lo)))
                 (not_true (= a b) (or na nb)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (= a_lo a_hi) (= b_lo b_hi) (= a_lo b_lo)
                      (not na) (not nb))
                 (is_true (= a b) (or na nb)))))
(check-sat)
(pop)

; 2. OpNe zone-map BlockSkip & BlockAllMatch
(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (= a_lo a_hi) (= b_lo b_hi) (= a_lo b_lo))
                 (not_true (not (= a b)) (or na nb)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (or (bvslt a_hi b_lo) (bvslt b_hi a_lo))
                      (not na) (not nb))
                 (is_true (not (= a b)) (or na nb)))))
(check-sat)
(pop)

; 3. OpLt zone-map BlockSkip & BlockAllMatch
(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (bvsge a_lo b_hi))
                 (not_true (bvslt a b) (or na nb)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (bvslt a_hi b_lo)
                      (not na) (not nb))
                 (is_true (bvslt a b) (or na nb)))))
(check-sat)
(pop)

; 4. OpLe zone-map BlockSkip & BlockAllMatch
(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (bvsgt a_lo b_hi))
                 (not_true (bvsle a b) (or na nb)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (bvsle a_hi b_lo)
                      (not na) (not nb))
                 (is_true (bvsle a b) (or na nb)))))
(check-sat)
(pop)

; 5. OpGt zone-map BlockSkip & BlockAllMatch
(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (bvsle a_hi b_lo))
                 (not_true (bvsgt a b) (or na nb)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (bvsgt a_lo b_hi)
                      (not na) (not nb))
                 (is_true (bvsgt a b) (or na nb)))))
(check-sat)
(pop)

; 6. OpGe zone-map BlockSkip & BlockAllMatch
(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (bvslt a_hi b_lo))
                 (not_true (bvsge a b) (or na nb)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi)
                      (bvsge a_lo b_hi)
                      (not na) (not nb))
                 (is_true (bvsge a b) (or na nb)))))
(check-sat)
(pop)

; 7. OpBetween zone-map BlockSkip & BlockAllMatch
(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi) (in_range c c_lo c_hi)
                      (or (bvslt a_hi b_lo) (bvsgt a_lo c_hi) (bvsgt b_lo c_hi)))
                 (not_true (between_v a na b nb c nc) (between_n a na b nb c nc)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (in_range a a_lo a_hi) (in_range b b_lo b_hi) (in_range c c_lo c_hi)
                      (bvsge a_lo b_hi) (bvsle a_hi c_lo)
                      (not na) (not nb) (not nc))
                 (is_true (between_v a na b nb c nc) (between_n a na b nb c nc)))))
(check-sat)
(pop)

; 8. Logical combinator alwaysFN propagation (foldAnd / foldOr in opt_predicate.go)
(push)
(assert (not (=> (or (not_true pv pn) (not_true qv qn))
                 (not_true (and_v pv pn qv qn) (and_n pv pn qv qn)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (not_true pv pn) (not_true qv qn))
                 (not_true (or_v pv pn qv qn) (or_n pv pn qv qn)))))
(check-sat)
(pop)

; 9. OpInBitset64 zone-map BlockSkip (disjoint range outside [base, base+63])
(define-fun in_bs ((v (_ BitVec 64)) (bs (_ BitVec 64)) (m (_ BitVec 64))) Bool
  (let ((d (bvsub v bs)))
    (and (bvult d i64_64)
         (= (bvand (bvlshr m d) i64_one) i64_one))))

(push)
(assert (not (=> (and (in_range a a_lo a_hi)
                      (bvsle base (bvsub i64_max i64_63))
                      (or (bvslt a_hi base) (bvsgt a_lo (bvadd base i64_63))))
                 (not_true (in_bs a base mask) na))))
(check-sat)
(pop)

; OpInBitset64 sub-mask empty => BlockSkip
; For d = a - base in [d_lo, d_hi] with w = d_hi - d_lo + 1 <= 64, bit d of sub-mask is 1.
(declare-const d_lo (_ BitVec 64))
(declare-const d_hi (_ BitVec 64))
(declare-const d (_ BitVec 64))
(push)
(assert (bvsle base (bvsub i64_max i64_63)))
(assert (bvule d_lo d))
(assert (bvule d d_hi))
(assert (bvult d_hi i64_64))
(assert (not (let ((w (bvadd (bvsub d_hi d_lo) i64_one)))
               (let ((sub (ite (= w i64_64)
                               #xffffffffffffffff
                               (bvshl (bvsub (bvshl i64_one w) i64_one) d_lo))))
                 (= (bvand (bvlshr sub d) i64_one) i64_one)))))
(check-sat)
(pop)

; If bit d of sub is 1 and (mask & sub) == 0, then bit d of mask must be 0 (BlockSkip sound).
(declare-const sub_mask (_ BitVec 64))
(push)
(assert (= (bvand mask sub_mask) #x0000000000000000))
(assert (= (bvand (bvlshr sub_mask d) i64_one) i64_one))
(assert (not (= (bvand (bvlshr mask d) i64_one) #x0000000000000000)))
(check-sat)
(pop)

; 10. OpIsNull / OpIsNotNull zone-map when !na
(push)
(assert (not (=> (not na)
                 (and (not_true na false)
                      (is_true (not na) false)))))
(check-sat)
(pop)
