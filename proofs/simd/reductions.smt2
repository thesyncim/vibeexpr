; Machine-checked SMT-LIB 2.6 proofs for vibeexpr 2-lane (NEON) and 4-lane (AVX2)
; masked integer reductions (SUM, COUNT, MIN, MAX) vs sequential row-by-row
; accumulation (interp.go applyRowSink).

(set-logic QF_BV)

(define-fun m0 () (_ BitVec 64) #x0000000000000000)
(define-fun m1 () (_ BitVec 64) #xffffffffffffffff)
(define-fun i64_one () (_ BitVec 64) #x0000000000000001)
(define-fun i64_min () (_ BitVec 64) #x8000000000000000)
(define-fun i64_max () (_ BitVec 64) #x7fffffffffffffff)

(define-fun is_mask ((x (_ BitVec 64))) Bool (or (= x m0) (= x m1)))
(define-fun m2b ((x (_ BitVec 64))) Bool (= x m1))

(define-fun bsl ((sel (_ BitVec 64)) (t (_ BitVec 64)) (f (_ BitVec 64))) (_ BitVec 64)
  (bvor (bvand sel t) (bvand (bvnot sel) f)))

(define-fun b2m ((b Bool)) (_ BitVec 64) (ite b m1 m0))

; Sequential step helpers (matching interp.go)
(define-fun seq_sum ((acc (_ BitVec 64)) (v (_ BitVec 64)) (act Bool)) (_ BitVec 64)
  (ite act (bvadd acc v) acc))

(define-fun seq_cnt ((acc (_ BitVec 64)) (act Bool)) (_ BitVec 64)
  (ite act (bvadd acc i64_one) acc))

(define-fun seq_min_v ((acc (_ BitVec 64)) (has Bool) (v (_ BitVec 64)) (act Bool)) (_ BitVec 64)
  (ite act (ite (not has) v (ite (bvslt v acc) v acc)) acc))

(define-fun seq_min_h ((has Bool) (act Bool)) Bool (or has act))

(define-fun seq_max_v ((acc (_ BitVec 64)) (has Bool) (v (_ BitVec 64)) (act Bool)) (_ BitVec 64)
  (ite act (ite (not has) v (ite (bvsgt v acc) v acc)) acc))

; SIMD lane update helpers (matching arm64_neon_null.go)
(define-fun lane_min ((cur (_ BitVec 64)) (v (_ BitVec 64)) (act (_ BitVec 64))) (_ BitVec 64)
  (bsl (bvand (b2m (bvsgt cur v)) act) v cur))

(define-fun lane_max ((cur (_ BitVec 64)) (v (_ BitVec 64)) (act (_ BitVec 64))) (_ BitVec 64)
  (bsl (bvand (b2m (bvsgt v cur)) act) v cur))

(define-fun i64_min2 ((a (_ BitVec 64)) (b (_ BitVec 64))) (_ BitVec 64)
  (ite (bvslt a b) a b))

(define-fun i64_max2 ((a (_ BitVec 64)) (b (_ BitVec 64))) (_ BitVec 64)
  (ite (bvsgt a b) a b))

(declare-const v0 (_ BitVec 64)) (declare-const a0 (_ BitVec 64))
(declare-const v1 (_ BitVec 64)) (declare-const a1 (_ BitVec 64))
(declare-const v2 (_ BitVec 64)) (declare-const a2 (_ BitVec 64))
(declare-const v3 (_ BitVec 64)) (declare-const a3 (_ BitVec 64))
(declare-const w0 (_ BitVec 64)) (declare-const w1 (_ BitVec 64))
(declare-const w2 (_ BitVec 64)) (declare-const w3 (_ BitVec 64))

(declare-const s_init (_ BitVec 64))
(declare-const c_init (_ BitVec 64))

; 0. Per-lane masking lemmas connecting SIMD bitmasks to scalar conditional steps
(push)
(assert (is_mask a0))
(assert (not (= (bvand a0 v0) (ite (m2b a0) v0 m0))))
(check-sat)
(pop)

(push)
(assert (is_mask a0))
(assert (not (= (bvsub m0 a0) (ite (m2b a0) i64_one m0))))
(check-sat)
(pop)

; 1. 2-lane NEON SUM reduction equals sequential row-by-row SUM
(push)
(assert (and (is_mask a0) (is_mask a1)))
(assert (not (= (bvadd (bvadd s_init (bvand a0 v0)) (bvand a1 v1))
                (seq_sum (seq_sum s_init v0 (m2b a0)) v1 (m2b a1)))))
(check-sat)
(pop)

; 2. 4-lane AVX2 SUM tree reduction equals sequential row-by-row SUM
;    (with w_i = a_i & v_i = ite(act_i, v_i, 0) by Lemma 0)
(push)
(assert (not (= (bvadd s_init (bvadd (bvadd w0 w2) (bvadd w1 w3)))
                (bvadd (bvadd (bvadd (bvadd s_init w0) w1) w2) w3))))
(check-sat)
(pop)

; 3. 2-lane NEON COUNT reduction (vCnt -= vAct where active = -1)
(push)
(assert (and (is_mask a0) (is_mask a1)))
(assert (not (= (bvadd c_init (bvadd (bvsub m0 a0) (bvsub m0 a1)))
                (seq_cnt (seq_cnt c_init (m2b a0)) (m2b a1)))))
(check-sat)
(pop)

; 4. 4-lane AVX2 COUNT tree reduction
;    (with w_i = 0 - a_i = ite(act_i, 1, 0) by Lemma 0)
(push)
(assert (not (= (bvadd c_init (bvadd (bvadd w0 w2) (bvadd w1 w3)))
                (bvadd (bvadd (bvadd (bvadd c_init w0) w1) w2) w3))))
(check-sat)
(pop)

; 5. 2-lane NEON MIN reduction (with sentinel MaxInt64 and hasMin = (count > 0))
(push)
(assert (and (is_mask a0) (is_mask a1)))
(assert (not (let ((l0 (lane_min i64_max v0 a0))
                   (l1 (lane_min i64_max v1 a1))
                   (cnt (bvadd (bvsub m0 a0) (bvsub m0 a1)))
                   (sv0 (seq_min_v m0 false v0 (m2b a0)))
                   (sh0 (seq_min_h false (m2b a0))))
               (let ((sv1 (seq_min_v sv0 sh0 v1 (m2b a1)))
                     (sh1 (seq_min_h sh0 (m2b a1))))
                 (and (= (not (= cnt m0)) sh1)
                      (=> sh1 (= (i64_min2 l0 l1) sv1)))))))
(check-sat)
(pop)

; 6. 4-lane AVX2 MIN reduction (including all-MaxInt64 edge case)
;    Per-lane step equivalence + associative horizontal combine.
(push)
(assert (is_mask a0))
(assert (not (= (lane_min w0 v0 a0) (ite (m2b a0) (i64_min2 w0 v0) w0))))
(check-sat)
(pop)

(push)
(assert (not (= (i64_min2 (i64_min2 (i64_min2 i64_max w0) w2)
                          (i64_min2 (i64_min2 i64_max w1) w3))
                (i64_min2 (i64_min2 (i64_min2 w0 w1) w2) w3))))
(check-sat)
(pop)

; 7. 2-lane NEON MAX reduction (with sentinel MinInt64 and hasMax = (count > 0))
(push)
(assert (and (is_mask a0) (is_mask a1)))
(assert (not (let ((l0 (lane_max i64_min v0 a0))
                   (l1 (lane_max i64_min v1 a1))
                   (cnt (bvadd (bvsub m0 a0) (bvsub m0 a1)))
                   (sv0 (seq_max_v m0 false v0 (m2b a0)))
                   (sh0 (seq_min_h false (m2b a0))))
               (let ((sv1 (seq_max_v sv0 sh0 v1 (m2b a1)))
                     (sh1 (seq_min_h sh0 (m2b a1))))
                 (and (= (not (= cnt m0)) sh1)
                      (=> sh1 (= (i64_max2 l0 l1) sv1)))))))
(check-sat)
(pop)

; 8. 4-lane AVX2 MAX reduction (including all-MinInt64 edge case)
;    Per-lane step equivalence + associative horizontal combine.
(push)
(assert (is_mask a0))
(assert (not (= (lane_max w0 v0 a0) (ite (m2b a0) (i64_max2 w0 v0) w0))))
(check-sat)
(pop)

(push)
(assert (not (= (i64_max2 (i64_max2 (i64_max2 i64_min w0) w2)
                          (i64_max2 (i64_max2 i64_min w1) w3))
                (i64_max2 (i64_max2 (i64_max2 w0 w1) w2) w3))))
(check-sat)
(pop)
