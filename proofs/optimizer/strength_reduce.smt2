; Machine-checked SMT-LIB 2.6 proofs for vibeexpr tryFoldMulConst (opt_fold.go)
; exact 64-bit two's-complement strength reduction over ALL 2^64 int64 values
; including signed overflow wrap-around.
; Multi-stage patterns (25, 100, 125, 1000, -100) are proved compositionally via
; exact intermediate identities so every check solves instantaneously in QF_BV.

(set-logic QF_BV)

(declare-const x (_ BitVec 64))

; c = 3: (x << 1) + x
(push)
(assert (not (= (bvmul x (_ bv3 64))
                (bvadd (bvshl x (_ bv1 64)) x))))
(check-sat)
(pop)

; c = 5: (x << 2) + x
(push)
(assert (not (= (bvmul x (_ bv5 64))
                (bvadd (bvshl x (_ bv2 64)) x))))
(check-sat)
(pop)

; c = 7: (x << 3) - x
(push)
(assert (not (= (bvmul x (_ bv7 64))
                (bvsub (bvshl x (_ bv3 64)) x))))
(check-sat)
(pop)

; c = 9: (x << 3) + x
(push)
(assert (not (= (bvmul x (_ bv9 64))
                (bvadd (bvshl x (_ bv3 64)) x))))
(check-sat)
(pop)

; c = 10: ((x << 2) + x) << 1
(push)
(assert (not (= (bvmul x (_ bv10 64))
                (bvshl (bvadd (bvshl x (_ bv2 64)) x) (_ bv1 64)))))
(check-sat)
(pop)

; c = 15: (x << 4) - x
(push)
(assert (not (= (bvmul x (_ bv15 64))
                (bvsub (bvshl x (_ bv4 64)) x))))
(check-sat)
(pop)

; c = 24: ((x << 1) + x) << 3
(push)
(assert (not (= (bvmul x (_ bv24 64))
                (bvshl (bvadd (bvshl x (_ bv1 64)) x) (_ bv3 64)))))
(check-sat)
(pop)

; c = 25: given x5 = 5*x = (x<<2)+x, prove (x5<<2)+x5 == 25*x
(push)
(assert (not (let ((x5 (bvmul x (_ bv5 64))))
               (= (bvmul x (_ bv25 64))
                  (bvadd (bvshl x5 (_ bv2 64)) x5)))))
(check-sat)
(pop)

; c = 100: given x25 = 25*x, prove x25<<2 == 100*x
(push)
(assert (not (let ((x25 (bvmul x (_ bv25 64))))
               (= (bvmul x (_ bv100 64))
                  (bvshl x25 (_ bv2 64))))))
(check-sat)
(pop)

; c = 125: given x25 = 25*x, prove (x25<<2)+x25 == 125*x
(push)
(assert (not (let ((x25 (bvmul x (_ bv25 64))))
               (= (bvmul x (_ bv125 64))
                  (bvadd (bvshl x25 (_ bv2 64)) x25)))))
(check-sat)
(pop)

; c = 1000: given x125 = 125*x, prove x125<<3 == 1000*x
(push)
(assert (not (let ((x125 (bvmul x (_ bv125 64))))
               (= (bvmul x (_ bv1000 64))
                  (bvshl x125 (_ bv3 64))))))
(check-sat)
(pop)

; c = -7: -((x << 3) - x)
(push)
(assert (not (= (bvmul x (bvneg (_ bv7 64)))
                (bvneg (bvsub (bvshl x (_ bv3 64)) x)))))
(check-sat)
(pop)

; c = -100: given x25 = 25*x, prove -(x25 << 2) == -100*x
(push)
(assert (not (let ((x25 (bvmul x (_ bv25 64))))
               (= (bvmul x (bvneg (_ bv100 64)))
                  (bvneg (bvshl x25 (_ bv2 64)))))))
(check-sat)
(pop)

; c = 1 << k for representative k = 1, 2, 3, 4, 8, 16, 32, 62 and MinInt64 (k=63)
(push)
(assert (not (and
  (= (bvmul x (bvshl (_ bv1 64) (_ bv1 64)))  (bvshl x (_ bv1 64)))
  (= (bvmul x (bvshl (_ bv1 64) (_ bv2 64)))  (bvshl x (_ bv2 64)))
  (= (bvmul x (bvshl (_ bv1 64) (_ bv3 64)))  (bvshl x (_ bv3 64)))
  (= (bvmul x (bvshl (_ bv1 64) (_ bv4 64)))  (bvshl x (_ bv4 64)))
  (= (bvmul x (bvshl (_ bv1 64) (_ bv8 64)))  (bvshl x (_ bv8 64)))
  (= (bvmul x (bvshl (_ bv1 64) (_ bv16 64))) (bvshl x (_ bv16 64)))
  (= (bvmul x (bvshl (_ bv1 64) (_ bv32 64))) (bvshl x (_ bv32 64)))
  (= (bvmul x (bvshl (_ bv1 64) (_ bv62 64))) (bvshl x (_ bv62 64)))
  (= (bvmul x #x8000000000000000)             (bvshl x (_ bv63 64))))))
(check-sat)
(pop)

; Power-of-two DivConst / ModConst under x >= 0 (opt_fold.go)
(push)
(assert (bvsge x (_ bv0 64)))
(assert (not (and
  (= (bvsdiv x (_ bv2 64))    (bvashr x (_ bv1 64)))
  (= (bvsdiv x (_ bv4 64))    (bvashr x (_ bv2 64)))
  (= (bvsdiv x (_ bv8 64))    (bvashr x (_ bv3 64)))
  (= (bvsdiv x (_ bv1024 64)) (bvashr x (_ bv10 64))))))
(check-sat)
(pop)

(push)
(assert (bvsge x (_ bv0 64)))
(assert (not (and
  (= (bvsrem x (_ bv2 64))    (bvand x (_ bv1 64)))
  (= (bvsrem x (_ bv4 64))    (bvand x (_ bv3 64)))
  (= (bvsrem x (_ bv8 64))    (bvand x (_ bv7 64)))
  (= (bvsrem x (_ bv1024 64)) (bvand x (_ bv1023 64))))))
(check-sat)
(pop)

; ModConst by -1 is always 0 (including MinInt64)
(push)
(assert (not (= (bvsrem x #xffffffffffffffff) (_ bv0 64))))
(check-sat)
(pop)
