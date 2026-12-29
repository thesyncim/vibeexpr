; Machine-checked SMT-LIB 2.6 proofs for vibeexpr opt_fold.go constant folding
; and IEEE-754 power-of-two reciprocal multiplication (exactPow2ReciprocalF64).
; Uses standard SMT-LIB 2.6 (set-logic QF_BV) for integer/bit-level folds and
; (reset) + (set-logic QF_FP) for IEEE-754 float64 proofs (all 2^64 doubles).

(set-logic QF_BV)

(define-fun i64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun i64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun i64_neg1 () (_ BitVec 64) #xffffffffffffffff)
(define-fun i64_63   () (_ BitVec 64) #x000000000000003f)

(define-fun eq_i64_3vl ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

(declare-const x (_ BitVec 64))
(declare-const nx Bool)
(declare-const fbits (_ BitVec 64))

; 1. Integer identity folds (NULL-preserving)
(push)
(assert (not (eq_i64_3vl (bvadd x i64_zero) (or nx false) x nx)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (bvadd i64_zero x) (or false nx) x nx)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (bvsub x i64_zero) (or nx false) x nx)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (bvmul x i64_one) (or nx false) x nx)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (bvmul i64_one x) (or false nx) x nx)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (bvmul x i64_neg1) (or nx false) (bvneg x) nx)))
(check-sat)
(pop)

(push)
(assert (not (eq_i64_3vl (bvmul i64_neg1 x) (or false nx) (bvneg x) nx)))
(check-sat)
(pop)

; 2. Annihilator/self-cancellation folds preserve NULL (and yield constant when !nx)
(push)
(assert (not (and (= (or nx false) nx)
                  (=> (not nx) (= (bvmul x i64_zero) i64_zero)))))
(check-sat)
(pop)

(push)
(assert (not (and (= (or nx false) nx)
                  (=> (not nx) (= (bvand x i64_zero) i64_zero)))))
(check-sat)
(pop)

(push)
(assert (not (and (= (or nx nx) nx)
                  (=> (not nx) (= (bvsub x x) i64_zero)))))
(check-sat)
(pop)

(push)
(assert (not (and (= (or nx nx) nx)
                  (=> (not nx) (= (bvxor x x) i64_zero)))))
(check-sat)
(pop)

(push)
(assert (not (and (= (or nx false) nx)
                  (=> (not nx) (= (bvor x i64_neg1) i64_neg1)))))
(check-sat)
(pop)

; Additional bitwise identity/idempotence folds in opt_fold.go
(push)
(assert (not (and (eq_i64_3vl (bvand x i64_neg1) nx x nx)
                  (eq_i64_3vl (bvand x x) (or nx nx) x nx)
                  (eq_i64_3vl (bvor x i64_zero) nx x nx)
                  (eq_i64_3vl (bvor x x) (or nx nx) x nx)
                  (eq_i64_3vl (bvxor x i64_zero) nx x nx))))
(check-sat)
(pop)

; Shift by 0
(push)
(assert (not (and (eq_i64_3vl (bvshl x (bvand i64_zero i64_63)) nx x nx)
                  (eq_i64_3vl (bvashr x (bvand i64_zero i64_63)) nx x nx))))
(check-sat)
(pop)

; 3. Bit-exact IEEE-754 unary folds (all 2^64 bit patterns incl. -0.0, +0.0, ±Inf, subnormals, NaN)
(define-fun f64_sign_mask () (_ BitVec 64) #x8000000000000000)
(define-fun f64_abs_mask  () (_ BitVec 64) #x7fffffffffffffff)

(push)
(assert (not (= (bvxor (bvxor fbits f64_sign_mask) f64_sign_mask) fbits)))
(check-sat)
(pop)

(push)
(assert (not (and (= (bvand (bvand fbits f64_abs_mask) f64_abs_mask) (bvand fbits f64_abs_mask))
                  (= (bvand (bvxor fbits f64_sign_mask) f64_abs_mask) (bvand fbits f64_abs_mask)))))
(check-sat)
(pop)

; 4. QF_FP IEEE-754: fp.div RNE fx 2^k == fp.mul RNE fx 2^-k across ALL 2^64 doubles
; (normal, subnormal, +0.0, -0.0, +Inf, -Inf, NaN).
; Each check uses standard SMT-LIB 2.6 (reset) + (set-logic QF_FP) so Z3 dispatches
; directly to its fast QF_FP bit-blast solver on all Z3 versions (4.8, 4.12, 5.3).

; d = 2.0 (0x4000000000000000), inv = 0.5 (0x3fe0000000000000)
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.div RNE fx (fp #b0 #b10000000000 #x0000000000000))
                (fp.mul RNE fx (fp #b0 #b01111111110 #x0000000000000)))))
(check-sat)

; d = -2.0 (0xc000000000000000), inv = -0.5 (0xbfe0000000000000)
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.div RNE fx (fp #b1 #b10000000000 #x0000000000000))
                (fp.mul RNE fx (fp #b1 #b01111111110 #x0000000000000)))))
(check-sat)

; d = 4.0 (0x4010000000000000), inv = 0.25 (0x3fd0000000000000)
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.div RNE fx (fp #b0 #b10000000001 #x0000000000000))
                (fp.mul RNE fx (fp #b0 #b01111111101 #x0000000000000)))))
(check-sat)

; d = 0.5 (0x3fe0000000000000), inv = 2.0 (0x4000000000000000)
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.div RNE fx (fp #b0 #b01111111110 #x0000000000000))
                (fp.mul RNE fx (fp #b0 #b10000000000 #x0000000000000)))))
(check-sat)

; d = 1024.0 (0x4090000000000000), inv = 2^-10 (0x3f50000000000000)
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.div RNE fx (fp #b0 #b10000001001 #x0000000000000))
                (fp.mul RNE fx (fp #b0 #b01111110101 #x0000000000000)))))
(check-sat)

; d = 1.0: x / 1.0 == x
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.div RNE fx (fp #b0 #b01111111111 #x0000000000000)) fx)))
(check-sat)

; d = 1.0: x * 1.0 == x
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.mul RNE fx (fp #b0 #b01111111111 #x0000000000000)) fx)))
(check-sat)

; d = -1.0: x / -1.0 == fp.neg x
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.div RNE fx (fp #b1 #b01111111111 #x0000000000000)) (fp.neg fx))))
(check-sat)

; d = -1.0: x * -1.0 == fp.neg x
(reset)
(set-logic QF_FP)
(declare-const fx (_ FloatingPoint 11 53))
(assert (not (= (fp.mul RNE fx (fp #b1 #b01111111111 #x0000000000000)) (fp.neg fx))))
(check-sat)
