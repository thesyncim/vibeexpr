; Machine-checked SMT-LIB 2.6 proofs for vibeexpr boolean normalization,
; double negation, comparison inversions, and De Morgan laws WITH NULLs.

(set-logic QF_BV)

(define-fun eq_3vl ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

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

(define-fun norm_b64 ((x (_ BitVec 64))) (_ BitVec 64)
  (ite (= x #x0000000000000000) #x0000000000000000 #x0000000000000001))

(define-fun norm_mask64 ((x (_ BitVec 64))) (_ BitVec 64)
  (ite (= x #x0000000000000000) #x0000000000000000 #xffffffffffffffff))

(declare-const x (_ BitVec 64))
(declare-const a (_ BitVec 64)) (declare-const na Bool)
(declare-const b (_ BitVec 64)) (declare-const nb Bool)
(declare-const pv Bool) (declare-const pn Bool)
(declare-const qv Bool) (declare-const qn Bool)

; 1. Boolean normalization idempotence & mask equivalence
(push)
(assert (not (= (norm_b64 (norm_b64 x)) (norm_b64 x))))
(check-sat)
(pop)

(push)
(assert (not (= (not (= (norm_b64 x) #x0000000000000000))
                (not (= (norm_mask64 x) #x0000000000000000)))))
(check-sat)
(pop)

; 2. Double negation WITH NULLs
(push)
(assert (not (eq_3vl (not_v (not_v pv pn) (not_n pv pn))
                     (not_n (not_v pv pn) (not_n pv pn))
                     pv pn)))
(check-sat)
(pop)

; interp.go OpNot uses (val ^ 1) on canonical {0, 1} booleans
(push)
(assert (not (=> (or (= x #x0000000000000000) (= x #x0000000000000001))
                 (= (bvxor (bvxor x #x0000000000000001) #x0000000000000001) x))))
(check-sat)
(pop)

; 3. Comparison inversions WITH NULLs (exact invertCmpOp from opt.go)
(define-fun cmp_n ((n1 Bool) (n2 Bool)) Bool (or n1 n2))

(push)
(assert (not (eq_3vl (not_v (= a b) (cmp_n na nb)) (not_n (= a b) (cmp_n na nb))
                     (not (= a b)) (cmp_n na nb))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (not_v (not (= a b)) (cmp_n na nb)) (not_n (not (= a b)) (cmp_n na nb))
                     (= a b) (cmp_n na nb))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (not_v (bvslt a b) (cmp_n na nb)) (not_n (bvslt a b) (cmp_n na nb))
                     (bvsge a b) (cmp_n na nb))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (not_v (bvsle a b) (cmp_n na nb)) (not_n (bvsle a b) (cmp_n na nb))
                     (bvsgt a b) (cmp_n na nb))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (not_v (bvsgt a b) (cmp_n na nb)) (not_n (bvsgt a b) (cmp_n na nb))
                     (bvsle a b) (cmp_n na nb))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (not_v (bvsge a b) (cmp_n na nb)) (not_n (bvsge a b) (cmp_n na nb))
                     (bvslt a b) (cmp_n na nb))))
(check-sat)
(pop)

; 4. Comparison operand swap WITH NULLs (exact swapCmpOp from opt.go)
(push)
(assert (not (and (eq_3vl (bvslt a b) (cmp_n na nb) (bvsgt b a) (cmp_n nb na))
                  (eq_3vl (bvsle a b) (cmp_n na nb) (bvsge b a) (cmp_n nb na))
                  (eq_3vl (= a b) (cmp_n na nb) (= b a) (cmp_n nb na))
                  (eq_3vl (not (= a b)) (cmp_n na nb) (not (= b a)) (cmp_n nb na)))))
(check-sat)
(pop)

; 5. De Morgan canonicalizations from opt_predicate.go WITH NULLs
; (!p) && (!q) == !(p || q)
(push)
(assert (not (eq_3vl
  (and_v (not_v pv pn) (not_n pv pn) (not_v qv qn) (not_n qv qn))
  (and_n (not_v pv pn) (not_n pv pn) (not_v qv qn) (not_n qv qn))
  (not_v (or_v pv pn qv qn) (or_n pv pn qv qn))
  (not_n (or_v pv pn qv qn) (or_n pv pn qv qn)))))
(check-sat)
(pop)

; (!p) || (!q) == !(p && q)
(push)
(assert (not (eq_3vl
  (or_v (not_v pv pn) (not_n pv pn) (not_v qv qn) (not_n qv qn))
  (or_n (not_v pv pn) (not_n pv pn) (not_v qv qn) (not_n qv qn))
  (not_v (and_v pv pn qv qn) (and_n pv pn qv qn))
  (not_n (and_v pv pn qv qn) (and_n pv pn qv qn)))))
(check-sat)
(pop)

; 6. Complement laws (non-null exact; nullable always-false-or-null)
(push)
(assert (not (=> (not pn)
                 (and (eq_3vl (and_v pv pn (not_v pv pn) (not_n pv pn))
                              (and_n pv pn (not_v pv pn) (not_n pv pn))
                              false false)
                      (eq_3vl (or_v pv pn (not_v pv pn) (not_n pv pn))
                              (or_n pv pn (not_v pv pn) (not_n pv pn))
                              true false)))))
(check-sat)
(pop)

; Nullable p && !p is never TRUE (sound for alwaysFN / BlockSkip)
(push)
(assert (not (not (and (not (and_n pv pn (not_v pv pn) (not_n pv pn)))
                       (and_v pv pn (not_v pv pn) (not_n pv pn))))))
(check-sat)
(pop)

; 7. IS NULL / IS NOT NULL laws
(push)
(assert (not (= (not pn) (not (= pn true)))))
(check-sat)
(pop)
