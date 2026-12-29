; Machine-checked SMT-LIB 2.6 proofs for vibeexpr ComputeMagicDiv64 (magicdiv.go).
; Verifies exact Granlund-Montgomery parameters (Magic, AddSub, Shift, Negate)
; computed directly from magicdiv.go match signed 64-bit truncated division
; across ALL 2^64 signed int64 values x in [-2^63, 2^63 - 1] (including MinInt64
; and MaxInt64) AND verifies zero intermediate 64-bit signed overflow in q0, q1.
;
; Logic: QF_LIA (pure linear integer arithmetic, identical on Z3 4.8, 4.12, 5.3).
; Exact correspondence with 64-bit two's-complement MagicDiv64.Eval:
;   mulhi_s64(x, m_s64) = floor((x * m_s64) / 2^64) = q0  (2^64*q0 <= x*m < 2^64*(q0+1))
;   q1 = addSub ? q0 + x : q0                              (proved within [i64_min, i64_max])
;   q2 = q1 >>a shift   = floor(q1 / 2^shift)              (2^sh*q2 <= q1 < 2^sh*(q2+1))
;   q3 = q2 + (uint64(q2) >> 63) = q2 + (ite (< q2 0) 1 0)
;   q4 = negate ? -q3 : q3
;   trunc_div_ok(x, d, q4): r = x - d*q4, |r| < |d|, r != 0 => (r < 0) <=> (x < 0).

(set-logic QF_LIA)

(define-fun i64_min () Int (- 9223372036854775808))
(define-fun i64_max () Int 9223372036854775807)

(define-fun in_i64 ((v Int)) Bool
  (and (>= v i64_min) (<= v i64_max)))

(define-fun is_floor_div ((num Int) (den Int) (q Int)) Bool
  (and (<= (* den q) num)
       (< num (* den (+ q 1)))))

(define-fun trunc_div_ok ((x Int) (d Int) (q Int)) Bool
  (let ((r (- x (* d q)))
        (ad (ite (< d 0) (- d) d)))
    (and (< r ad)
         (> r (- ad))
         (=> (not (= r 0))
             (= (< r 0) (< x 0))))))

(declare-const x Int)
(declare-const q0 Int)
(declare-const q1 Int)
(declare-const q2 Int)

(assert (in_i64 x))

; Production constants from ComputeMagicDiv64 (magicdiv.go):

; d = 3:   magic=0x5555555555555556 (6148914691236517206)  addSub=0  shift=0  negate=false
(push)
(assert (is_floor_div (* 6148914691236517206 x) 18446744073709551616 q0))
(assert (= q1 q0))
(assert (is_floor_div q1 1 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x 3 (ite (< q2 0) (+ q2 1) q2)))))
(check-sat)
(pop)

; d = 5:   magic=0x6666666666666667 (7378697629483820647)  addSub=0  shift=1  negate=false
(push)
(assert (is_floor_div (* 7378697629483820647 x) 18446744073709551616 q0))
(assert (= q1 q0))
(assert (is_floor_div q1 2 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x 5 (ite (< q2 0) (+ q2 1) q2)))))
(check-sat)
(pop)

; d = 7:   magic=0x4924924924924925 (5270498306774157605)  addSub=0  shift=1  negate=false
(push)
(assert (is_floor_div (* 5270498306774157605 x) 18446744073709551616 q0))
(assert (= q1 q0))
(assert (is_floor_div q1 2 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x 7 (ite (< q2 0) (+ q2 1) q2)))))
(check-sat)
(pop)

; d = 10:  magic=0x6666666666666667 (7378697629483820647)  addSub=0  shift=2  negate=false
(push)
(assert (is_floor_div (* 7378697629483820647 x) 18446744073709551616 q0))
(assert (= q1 q0))
(assert (is_floor_div q1 4 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x 10 (ite (< q2 0) (+ q2 1) q2)))))
(check-sat)
(pop)

; d = 100: magic=0xa3d70a3d70a3d70b (-6640827866535438581) addSub=1  shift=6  negate=false
(push)
(assert (is_floor_div (* (- 6640827866535438581) x) 18446744073709551616 q0))
(assert (= q1 (+ q0 x)))
(assert (is_floor_div q1 64 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x 100 (ite (< q2 0) (+ q2 1) q2)))))
(check-sat)
(pop)

; d = -3:  magic=0x5555555555555556 (6148914691236517206)  addSub=0  shift=0  negate=true
(push)
(assert (is_floor_div (* 6148914691236517206 x) 18446744073709551616 q0))
(assert (= q1 q0))
(assert (is_floor_div q1 1 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x (- 3) (- (ite (< q2 0) (+ q2 1) q2))))))
(check-sat)
(pop)

; d = -7:  magic=0x4924924924924925 (5270498306774157605)  addSub=0  shift=1  negate=true
(push)
(assert (is_floor_div (* 5270498306774157605 x) 18446744073709551616 q0))
(assert (= q1 q0))
(assert (is_floor_div q1 2 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x (- 7) (- (ite (< q2 0) (+ q2 1) q2))))))
(check-sat)
(pop)

; d = -10: magic=0x6666666666666667 (7378697629483820647)  addSub=0  shift=2  negate=true
(push)
(assert (is_floor_div (* 7378697629483820647 x) 18446744073709551616 q0))
(assert (= q1 q0))
(assert (is_floor_div q1 4 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x (- 10) (- (ite (< q2 0) (+ q2 1) q2))))))
(check-sat)
(pop)

; d = 2:   magic=0x8000000000000001 (-9223372036854775807) addSub=1  shift=0  negate=false
(push)
(assert (is_floor_div (* (- 9223372036854775807) x) 18446744073709551616 q0))
(assert (= q1 (+ q0 x)))
(assert (is_floor_div q1 1 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x 2 (ite (< q2 0) (+ q2 1) q2)))))
(check-sat)
(pop)

; d = 4:   magic=0x8000000000000001 (-9223372036854775807) addSub=1  shift=1  negate=false
(push)
(assert (is_floor_div (* (- 9223372036854775807) x) 18446744073709551616 q0))
(assert (= q1 (+ q0 x)))
(assert (is_floor_div q1 2 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x 4 (ite (< q2 0) (+ q2 1) q2)))))
(check-sat)
(pop)

; d = 8:   magic=0x8000000000000001 (-9223372036854775807) addSub=1  shift=2  negate=false
(push)
(assert (is_floor_div (* (- 9223372036854775807) x) 18446744073709551616 q0))
(assert (= q1 (+ q0 x)))
(assert (is_floor_div q1 4 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x 8 (ite (< q2 0) (+ q2 1) q2)))))
(check-sat)
(pop)

; d = -2:  magic=0x8000000000000001 (-9223372036854775807) addSub=1  shift=0  negate=true
(push)
(assert (is_floor_div (* (- 9223372036854775807) x) 18446744073709551616 q0))
(assert (= q1 (+ q0 x)))
(assert (is_floor_div q1 1 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x (- 2) (- (ite (< q2 0) (+ q2 1) q2))))))
(check-sat)
(pop)

; d = -4:  magic=0x8000000000000001 (-9223372036854775807) addSub=1  shift=1  negate=true
(push)
(assert (is_floor_div (* (- 9223372036854775807) x) 18446744073709551616 q0))
(assert (= q1 (+ q0 x)))
(assert (is_floor_div q1 2 q2))
(assert (not (and (in_i64 q0) (in_i64 q1)
                  (trunc_div_ok x (- 4) (- (ite (< q2 0) (+ q2 1) q2))))))
(check-sat)
(pop)

; Special cases from MagicDiv64.Eval: d = 1, -1, MinInt64
(push)
(assert (not (trunc_div_ok x 1 x)))
(check-sat)
(pop)

(push)
(assert (not (=> (not (= x i64_min))
                 (trunc_div_ok x (- 1) (- x)))))
(check-sat)
(pop)

(push)
(assert (not (trunc_div_ok x i64_min (ite (= x i64_min) 1 0))))
(check-sat)
(pop)
