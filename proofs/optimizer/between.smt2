; Machine-checked SMT-LIB 2.6 proofs for vibeexpr OpBetween across full 64-bit
; signed domain and SQL 3-valued NULL tags.

(set-logic QF_BV)

(define-fun eq_3vl ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

(define-fun is_true_3vl ((v Bool) (n Bool)) Bool
  (and (not n) v))

; Exact Kleene 3VL AND from interp.go
(define-fun and_v ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (let ((aF (and (not an) (not av)))
        (bF (and (not bn) (not bv))))
    (ite (or aF bF) false (ite (or an bn) false (and av bv)))))

(define-fun and_n ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (let ((aF (and (not an) (not av)))
        (bF (and (not bn) (not bv))))
    (ite (or aF bF) false (or an bn))))

; Exact OpBetween from interp.go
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

; Naive fast path used when !nullLo && !nullHi && lo <= hi (and SIMD masks where nOut = nx | nlo | nhi)
(define-fun between_fast_v ((x (_ BitVec 64)) (lo (_ BitVec 64)) (hi (_ BitVec 64))) Bool
  (and (bvsge x lo) (bvsle x hi)))

(declare-const x (_ BitVec 64)) (declare-const nx Bool)
(declare-const lo (_ BitVec 64)) (declare-const nlo Bool)
(declare-const hi (_ BitVec 64)) (declare-const nhi Bool)

(declare-const a_lo (_ BitVec 64)) (declare-const a_hi (_ BitVec 64))
(declare-const b_lo (_ BitVec 64)) (declare-const b_hi (_ BitVec 64))
(declare-const c_lo (_ BitVec 64)) (declare-const c_hi (_ BitVec 64))

; 1. SQL 3VL BETWEEN(x, lo, hi) == (x >= lo) AND (x <= hi)
(push)
(assert (not (eq_3vl
  (between_v x nx lo nlo hi nhi)
  (between_n x nx lo nlo hi nhi)
  (and_v (bvsge x lo) (or nx nlo) (bvsle x hi) (or nx nhi))
  (and_n (bvsge x lo) (or nx nlo) (bvsle x hi) (or nx nhi)))))
(check-sat)
(pop)

; 2. Fast path (!nlo && !nhi) equals SQL 3VL BETWEEN (when !nx, or under 3VL equivalence)
(push)
(assert (not (=> (and (not nlo) (not nhi))
                 (eq_3vl
                   (between_fast_v x lo hi) nx
                   (between_v x nx lo nlo hi nhi) (between_n x nx lo nlo hi nhi)))))
(check-sat)
(pop)

; 3. Unsigned range trick: (x - lo) <=u (hi - lo) equals SQL 3VL BETWEEN under lo <= hi && !nlo && !nhi
(push)
(assert (bvsle lo hi))
(assert (not nlo))
(assert (not nhi))
(assert (not (eq_3vl
               (bvule (bvsub x lo) (bvsub hi lo)) nx
               (between_v x nx lo nlo hi nhi) (between_n x nx lo nlo hi nhi))))
(check-sat)
(pop)

; 4. Singleton equality: lo == hi && !nlo && !nhi => BETWEEN(x, lo, hi) == (x == lo)
(push)
(assert (not (=> (and (= lo hi) (not nlo) (not nhi))
                 (eq_3vl
                   (between_v x nx lo nlo hi nhi) (between_n x nx lo nlo hi nhi)
                   (= x lo) nx))))
(check-sat)
(pop)

; 5. Partial-bound fold: rA.hi < rB.lo && !nx && !nlo => FALSE (arbitrary nhi!)
(push)
(assert (not (=> (and (bvsle a_lo x) (bvsle x a_hi)
                      (bvsle b_lo lo) (bvsle lo b_hi)
                      (bvslt a_hi b_lo)
                      (not nx) (not nlo))
                 (and (= (between_v x nx lo nlo hi nhi) false)
                      (= (between_n x nx lo nlo hi nhi) false)))))
(check-sat)
(pop)

; 6. Partial-bound fold: rA.lo > rC.hi && !nx && !nhi => FALSE (arbitrary nlo!)
(push)
(assert (not (=> (and (bvsle a_lo x) (bvsle x a_hi)
                      (bvsle c_lo hi) (bvsle hi c_hi)
                      (bvsgt a_lo c_hi)
                      (not nx) (not nhi))
                 (and (= (between_v x nx lo nlo hi nhi) false)
                      (= (between_n x nx lo nlo hi nhi) false)))))
(check-sat)
(pop)

; 7. Partial-bound fold: rB.lo > rC.hi => (BETWEEN != TRUE) (safe for BlockSkip, arbitrary nulls)
(push)
(assert (not (=> (and (bvsle b_lo lo) (bvsle lo b_hi)
                      (bvsle c_lo hi) (bvsle hi c_hi)
                      (bvsgt b_lo c_hi))
                 (not (is_true_3vl (between_v x nx lo nlo hi nhi)
                                   (between_n x nx lo nlo hi nhi))))))
(check-sat)
(pop)

; 8. Partial-bound fold: rB.lo > rC.hi && !nx && !nlo && !nhi => FALSE
(push)
(assert (not (=> (and (bvsle b_lo lo) (bvsle lo b_hi)
                      (bvsle c_lo hi) (bvsle hi c_hi)
                      (bvsgt b_lo c_hi)
                      (not nx) (not nlo) (not nhi))
                 (and (= (between_v x nx lo nlo hi nhi) false)
                      (= (between_n x nx lo nlo hi nhi) false)))))
(check-sat)
(pop)

; 9. Always-TRUE fold: rA.lo >= rB.hi && rA.hi <= rC.lo && !nx && !nlo && !nhi => TRUE
(push)
(assert (not (=> (and (bvsle a_lo x) (bvsle x a_hi)
                      (bvsle b_lo lo) (bvsle lo b_hi)
                      (bvsle c_lo hi) (bvsle hi c_hi)
                      (bvsge a_lo b_hi) (bvsle a_hi c_lo)
                      (not nx) (not nlo) (not nhi))
                 (and (= (between_v x nx lo nlo hi nhi) true)
                      (= (between_n x nx lo nlo hi nhi) false)))))
(check-sat)
(pop)
