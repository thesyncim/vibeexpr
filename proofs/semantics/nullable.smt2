; Machine-checked SMT-LIB 2.6 proofs for vibeexpr SQL 3-valued NULL semantics.
; Models exact interp.go formulas for Kleene 3VL AND/OR/NOT, COALESCE, NULLIF,
; IS DISTINCT FROM, and SELECT over (value, isNull) representations.

(set-logic QF_BV)

; 3VL equality: two values are equal iff both NULL, or neither NULL with equal payload.
(define-fun eq_3vl ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

(define-fun eq_i64_3vl ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

; Exact interp.go Kleene 3VL boolean operators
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

; Exact interp.go COALESCE(a, b)
(define-fun coal_v ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) (_ BitVec 64)
  (ite (not an) av bv))
(define-fun coal_n ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) Bool
  (ite (not an) false bn))

; Exact interp.go NULLIF(a, b)
(define-fun nullif_v ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) (_ BitVec 64)
  (ite (and (not an) (not bn) (= av bv)) #x0000000000000000 av))
(define-fun nullif_n ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) Bool
  (ite (and (not an) (not bn) (= av bv)) true an))

; Exact interp.go IS DISTINCT FROM(a, b) -> always non-null Bool
(define-fun idf_v ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) Bool
  (ite (and an bn) false (or (not (= an bn)) (not (= av bv)))))

; Exact interp.go SELECT(cond, b, c)
(define-fun sel_v ((cv Bool) (cn Bool) (bv (_ BitVec 64)) (bn Bool) (kv (_ BitVec 64)) (kn Bool)) (_ BitVec 64)
  (ite (and (not cn) cv) bv kv))
(define-fun sel_n ((cv Bool) (cn Bool) (bv (_ BitVec 64)) (bn Bool) (kv (_ BitVec 64)) (kn Bool)) Bool
  (ite (and (not cn) cv) bn kn))

(declare-const av Bool) (declare-const an Bool)
(declare-const bv Bool) (declare-const bn Bool)
(declare-const cv Bool) (declare-const cn Bool)

(declare-const xa (_ BitVec 64)) (declare-const na Bool)
(declare-const xb (_ BitVec 64)) (declare-const nb Bool)
(declare-const xc (_ BitVec 64)) (declare-const nc Bool)

; 1. Commutativity
(push)
(assert (not (eq_3vl (and_v av an bv bn) (and_n av an bv bn)
                     (and_v bv bn av an) (and_n bv bn av an))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (or_v av an bv bn) (or_n av an bv bn)
                     (or_v bv bn av an) (or_n bv bn av an))))
(check-sat)
(pop)

; 2. Associativity
(push)
(assert (not (eq_3vl
  (and_v (and_v av an bv bn) (and_n av an bv bn) cv cn)
  (and_n (and_v av an bv bn) (and_n av an bv bn) cv cn)
  (and_v av an (and_v bv bn cv cn) (and_n bv bn cv cn))
  (and_n av an (and_v bv bn cv cn) (and_n bv bn cv cn)))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl
  (or_v (or_v av an bv bn) (or_n av an bv bn) cv cn)
  (or_n (or_v av an bv bn) (or_n av an bv bn) cv cn)
  (or_v av an (or_v bv bn cv cn) (or_n bv bn cv cn))
  (or_n av an (or_v bv bn cv cn) (or_n bv bn cv cn)))))
(check-sat)
(pop)

; 3. Distributivity
(push)
(assert (not (eq_3vl
  (and_v av an (or_v bv bn cv cn) (or_n bv bn cv cn))
  (and_n av an (or_v bv bn cv cn) (or_n bv bn cv cn))
  (or_v (and_v av an bv bn) (and_n av an bv bn)
        (and_v av an cv cn) (and_n av an cv cn))
  (or_n (and_v av an bv bn) (and_n av an bv bn)
        (and_v av an cv cn) (and_n av an cv cn)))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl
  (or_v av an (and_v bv bn cv cn) (and_n bv bn cv cn))
  (or_n av an (and_v bv bn cv cn) (and_n bv bn cv cn))
  (and_v (or_v av an bv bn) (or_n av an bv bn)
         (or_v av an cv cn) (or_n av an cv cn))
  (and_n (or_v av an bv bn) (or_n av an bv bn)
         (or_v av an cv cn) (or_n av an cv cn)))))
(check-sat)
(pop)

; 4. De Morgan laws
(push)
(assert (not (eq_3vl
  (not_v (and_v av an bv bn) (and_n av an bv bn))
  (not_n (and_v av an bv bn) (and_n av an bv bn))
  (or_v (not_v av an) (not_n av an) (not_v bv bn) (not_n bv bn))
  (or_n (not_v av an) (not_n av an) (not_v bv bn) (not_n bv bn)))))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl
  (not_v (or_v av an bv bn) (or_n av an bv bn))
  (not_n (or_v av an bv bn) (or_n av an bv bn))
  (and_v (not_v av an) (not_n av an) (not_v bv bn) (not_n bv bn))
  (and_n (not_v av an) (not_n av an) (not_v bv bn) (not_n bv bn)))))
(check-sat)
(pop)

; 5. Absorption and annihilation with NULL
(push)
(assert (not (eq_3vl (and_v false false false true) (and_n false false false true)
                     false false)))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (and_v false true false false) (and_n false true false false)
                     false false)))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (or_v true false false true) (or_n true false false true)
                     true false)))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl (or_v false true true false) (or_n false true true false)
                     true false)))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl
  (and_v av an (or_v av an bv bn) (or_n av an bv bn))
  (and_n av an (or_v av an bv bn) (or_n av an bv bn))
  av an)))
(check-sat)
(pop)

(push)
(assert (not (eq_3vl
  (or_v av an (and_v av an bv bn) (and_n av an bv bn))
  (or_n av an (and_v av an bv bn) (and_n av an bv bn))
  av an)))
(check-sat)
(pop)

; 6. Identity & idempotence
(push)
(assert (not (and (eq_3vl (and_v av an true false) (and_n av an true false) av an)
                  (eq_3vl (or_v av an false false) (or_n av an false false) av an)
                  (eq_3vl (and_v av an av an) (and_n av an av an) av an)
                  (eq_3vl (or_v av an av an) (or_n av an av an) av an))))
(check-sat)
(pop)

; 7. COALESCE laws
(push)
(assert (not (=> (not na)
                 (eq_i64_3vl (coal_v xa na xb nb) (coal_n xa na xb nb) xa na))))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (coal_v xa true xb nb) (coal_n xa true xb nb) xb nb)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (coal_v xa na xa na) (coal_n xa na xa na) xa na)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl
  (coal_v (coal_v xa na xb nb) (coal_n xa na xb nb) xc nc)
  (coal_n (coal_v xa na xb nb) (coal_n xa na xb nb) xc nc)
  (coal_v xa na (coal_v xb nb xc nc) (coal_n xb nb xc nc))
  (coal_n xa na (coal_v xb nb xc nc) (coal_n xb nb xc nc)))))
(check-sat)
(pop)

; 8. NULLIF laws
(push)
(assert (not (= (nullif_n xa na xa na) true)))
(check-sat)
(pop)

(push)
(assert (not (= (nullif_n xa true xb nb) true)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (nullif_v xa na xb true) (nullif_n xa na xb true) xa na)))
(check-sat)
(pop)

(push)
(assert (not (=> (not (= xa xb))
                 (eq_i64_3vl (nullif_v xa na xb nb) (nullif_n xa na xb nb) xa na))))
(check-sat)
(pop)

; 9. IS DISTINCT FROM laws
(push)
(assert (not (= (idf_v xa true xb true) false)))
(check-sat)
(pop)

(push)
(assert (not (=> (not nb) (= (idf_v xa true xb nb) true))))
(check-sat)
(pop)

(push)
(assert (not (=> (not na) (= (idf_v xa na xb true) true))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (not na) (not nb))
                 (= (idf_v xa na xb nb) (not (= xa xb))))))
(check-sat)
(pop)

(push)
(assert (not (= (idf_v xa na xb nb) (idf_v xb nb xa na))))
(check-sat)
(pop)

(push)
(assert (not (= (idf_v xa na xa na) false)))
(check-sat)
(pop)

; 10. SELECT laws
(push)
(assert (not (eq_i64_3vl (sel_v true false xb nb xc nc) (sel_n true false xb nb xc nc) xb nb)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (sel_v false false xb nb xc nc) (sel_n false false xb nb xc nc) xc nc)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (sel_v true true xb nb xc nc) (sel_n true true xb nb xc nc) xc nc)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (sel_v av an xb nb xb nb) (sel_n av an xb nb xb nb) xb nb)))
(check-sat)
(pop)

(push)
(assert (not (=> (and (not nb) (not nc))
                 (= (sel_n av an xb nb xc nc) false))))
(check-sat)
(pop)
