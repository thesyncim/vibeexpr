; Machine-checked SMT-LIB 2.6 proofs for vibeexpr compressed column opcodes
; (OpColRefBitPacked, OpColRefZigZagW, OpColRefFOR) from ir.go and interp.go:
;   - Exact unsigned value-range bounds for widths {2, 4, 8, 16, 32}
;   - Zero-extension exactness for OpColRefBitPacked(w=32)
;   - Exact signed value-range bounds and bijection for OpColRefZigZagW
;   - Non-overflow condition and monotonicity for OpColRefFOR
;   - 3VL-safe predicate elimination rules and NULL-propagation counterexamples

(set-logic QF_BV)

(define-fun i64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun i64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun i64_max  () (_ BitVec 64) #x7fffffffffffffff)
(define-fun i64_min  () (_ BitVec 64) #x8000000000000000)
(define-fun i64_63   () (_ BitVec 64) #x000000000000003f)

(define-fun mask_2   () (_ BitVec 64) #x0000000000000003)
(define-fun mask_4   () (_ BitVec 64) #x000000000000000f)
(define-fun mask_8   () (_ BitVec 64) #x00000000000000ff)
(define-fun mask_16  () (_ BitVec 64) #x000000000000ffff)
(define-fun mask_32  () (_ BitVec 64) #x00000000ffffffff)

(define-fun zz_lo_2  () (_ BitVec 64) #xfffffffffffffffe) ; -2
(define-fun zz_hi_2  () (_ BitVec 64) #x0000000000000001) ;  1
(define-fun zz_lo_4  () (_ BitVec 64) #xfffffffffffffff8) ; -8
(define-fun zz_hi_4  () (_ BitVec 64) #x0000000000000007) ;  7
(define-fun zz_lo_8  () (_ BitVec 64) #xffffffffffffff80) ; -128
(define-fun zz_hi_8  () (_ BitVec 64) #x000000000000007f) ;  127
(define-fun zz_lo_16 () (_ BitVec 64) #xffffffffffff8000) ; -32768
(define-fun zz_hi_16 () (_ BitVec 64) #x0000000000007fff) ;  32767
(define-fun zz_lo_32 () (_ BitVec 64) #xffffffff80000000) ; -2147483648
(define-fun zz_hi_32 () (_ BitVec 64) #x000000007fffffff) ;  2147483647

(define-fun zigzag_decode ((u (_ BitVec 64))) (_ BitVec 64)
  (bvxor (bvlshr u i64_one) (bvneg (bvand u i64_one))))

(define-fun zigzag_encode ((s (_ BitVec 64))) (_ BitVec 64)
  (bvxor (bvshl s i64_one) (bvashr s i64_63)))

; SQL 3VL helpers (matching zonemap.smt2 and predicate.smt2)
(define-fun eq_3vl ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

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

(declare-const r2  (_ BitVec 2))
(declare-const r4  (_ BitVec 4))
(declare-const r8  (_ BitVec 8))
(declare-const r16 (_ BitVec 16))
(declare-const r32 (_ BitVec 32))

(declare-const u    (_ BitVec 64))
(declare-const nu   Bool)
(declare-const s    (_ BitVec 64))
(declare-const base (_ BitVec 64))
(declare-const maxU (_ BitVec 64))
(declare-const nx   Bool)

; ---------------------------------------------------------------------------
; 1. OpColRefBitPacked exact unsigned value-range bounds (w in {2, 4, 8, 16, 32})
; ---------------------------------------------------------------------------

; w = 2: 0 <= u <= 3 and signed non-negative
(push)
(assert (not (let ((v ((_ zero_extend 62) r2)))
               (and (bvuge v i64_zero) (bvule v mask_2)
                    (bvsge v i64_zero) (bvsle v mask_2)))))
(check-sat)
(pop)

; w = 4: 0 <= u <= 15 and signed non-negative
(push)
(assert (not (let ((v ((_ zero_extend 60) r4)))
               (and (bvuge v i64_zero) (bvule v mask_4)
                    (bvsge v i64_zero) (bvsle v mask_4)))))
(check-sat)
(pop)

; w = 8: 0 <= u <= 255 and signed non-negative
(push)
(assert (not (let ((v ((_ zero_extend 56) r8)))
               (and (bvuge v i64_zero) (bvule v mask_8)
                    (bvsge v i64_zero) (bvsle v mask_8)))))
(check-sat)
(pop)

; w = 16: 0 <= u <= 65535 and signed non-negative
(push)
(assert (not (let ((v ((_ zero_extend 48) r16)))
               (and (bvuge v i64_zero) (bvule v mask_16)
                    (bvsge v i64_zero) (bvsle v mask_16)))))
(check-sat)
(pop)

; w = 32: 0 <= u <= 4294967295 and signed non-negative
(push)
(assert (not (let ((v ((_ zero_extend 32) r32)))
               (and (bvuge v i64_zero) (bvule v mask_32)
                    (bvsge v i64_zero) (bvsle v mask_32)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. OpColRefBitPacked(w=32) zero-extension exactness (upper 32 bits == 0)
; ---------------------------------------------------------------------------
(push)
(assert (not (let ((v ((_ zero_extend 32) r32)))
               (and (= ((_ extract 63 32) v) #x00000000)
                    (= ((_ extract 31 0) v) r32)
                    (= (bvand v mask_32) v)
                    (bvuge v i64_zero)
                    (bvule v mask_32)
                    (bvsge v i64_zero)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. OpColRefZigZagW signed value-range bounds (w in {2, 4, 8, 16, 32})
; ---------------------------------------------------------------------------

; w = 2: -2 <= decode(u) <= 1
(push)
(assert (bvule u mask_2))
(assert (not (let ((d (zigzag_decode u)))
               (and (bvsge d zz_lo_2) (bvsle d zz_hi_2)))))
(check-sat)
(pop)

; w = 4: -8 <= decode(u) <= 7
(push)
(assert (bvule u mask_4))
(assert (not (let ((d (zigzag_decode u)))
               (and (bvsge d zz_lo_4) (bvsle d zz_hi_4)))))
(check-sat)
(pop)

; w = 8: -128 <= decode(u) <= 127
(push)
(assert (bvule u mask_8))
(assert (not (let ((d (zigzag_decode u)))
               (and (bvsge d zz_lo_8) (bvsle d zz_hi_8)))))
(check-sat)
(pop)

; w = 16: -32768 <= decode(u) <= 32767
(push)
(assert (bvule u mask_16))
(assert (not (let ((d (zigzag_decode u)))
               (and (bvsge d zz_lo_16) (bvsle d zz_hi_16)))))
(check-sat)
(pop)

; w = 32: -2147483648 <= decode(u) <= 2147483647
(push)
(assert (bvule u mask_32))
(assert (not (let ((d (zigzag_decode u)))
               (and (bvsge d zz_lo_32) (bvsle d zz_hi_32)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 4. OpColRefZigZagW bijection: encode(decode(u)) == u AND decode(encode(s)) == s
; ---------------------------------------------------------------------------

; w = 2
(push)
(assert (not (and (=> (bvule u mask_2)
                      (= (zigzag_encode (zigzag_decode u)) u))
                  (=> (and (bvsge s zz_lo_2) (bvsle s zz_hi_2))
                      (and (= (zigzag_decode (zigzag_encode s)) s)
                           (bvule (zigzag_encode s) mask_2))))))
(check-sat)
(pop)

; w = 4
(push)
(assert (not (and (=> (bvule u mask_4)
                      (= (zigzag_encode (zigzag_decode u)) u))
                  (=> (and (bvsge s zz_lo_4) (bvsle s zz_hi_4))
                      (and (= (zigzag_decode (zigzag_encode s)) s)
                           (bvule (zigzag_encode s) mask_4))))))
(check-sat)
(pop)

; w = 8
(push)
(assert (not (and (=> (bvule u mask_8)
                      (= (zigzag_encode (zigzag_decode u)) u))
                  (=> (and (bvsge s zz_lo_8) (bvsle s zz_hi_8))
                      (and (= (zigzag_decode (zigzag_encode s)) s)
                           (bvule (zigzag_encode s) mask_8))))))
(check-sat)
(pop)

; w = 16
(push)
(assert (not (and (=> (bvule u mask_16)
                      (= (zigzag_encode (zigzag_decode u)) u))
                  (=> (and (bvsge s zz_lo_16) (bvsle s zz_hi_16))
                      (and (= (zigzag_decode (zigzag_encode s)) s)
                           (bvule (zigzag_encode s) mask_16))))))
(check-sat)
(pop)

; w = 32
(push)
(assert (not (and (=> (bvule u mask_32)
                      (= (zigzag_encode (zigzag_decode u)) u))
                  (=> (and (bvsge s zz_lo_32) (bvsle s zz_hi_32))
                      (and (= (zigzag_decode (zigzag_encode s)) s)
                           (bvule (zigzag_encode s) mask_32))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 5. OpColRefFOR exact non-overflow condition and monotonicity
; ---------------------------------------------------------------------------

; General: for 0 <= maxU <= INT64_MAX, 0 <= u <= maxU, base <= INT64_MAX - maxU,
; 64-bit bvadd equals exact 65-bit mathematical addition with zero wraparound,
; and base <= base + u <= base + maxU.
(push)
(assert (bvule maxU i64_max))
(assert (bvule u maxU))
(assert (bvsle base (bvsub i64_max maxU)))
(assert (not (let ((sum64 (bvadd base u))
                   (hi64  (bvadd base maxU))
                   (sum65 (bvadd ((_ sign_extend 1) base)
                                 ((_ zero_extend 1) u))))
               (and (= ((_ sign_extend 1) sum64) sum65)
                    (bvsle base sum64)
                    (bvsle sum64 hi64)))))
(check-sat)
(pop)

; Tightness: for any maxU in [1, INT64_MAX], base = (INT64_MAX - maxU) + 1
; strictly causes signed wraparound at u = maxU (base + maxU < base).
(push)
(assert (bvugt maxU i64_zero))
(assert (bvule maxU i64_max))
(assert (= base (bvadd (bvsub i64_max maxU) i64_one)))
(assert (not (bvslt (bvadd base maxU) base)))
(check-sat)
(pop)

; Width-specific FOR bounds across all 5 widths {2, 4, 8, 16, 32}
(push)
(assert (not (and
  (=> (and (bvule u mask_2)  (bvsle base (bvsub i64_max mask_2)))
      (and (bvsle base (bvadd base u)) (bvsle (bvadd base u) (bvadd base mask_2))))
  (=> (and (bvule u mask_4)  (bvsle base (bvsub i64_max mask_4)))
      (and (bvsle base (bvadd base u)) (bvsle (bvadd base u) (bvadd base mask_4))))
  (=> (and (bvule u mask_8)  (bvsle base (bvsub i64_max mask_8)))
      (and (bvsle base (bvadd base u)) (bvsle (bvadd base u) (bvadd base mask_8))))
  (=> (and (bvule u mask_16) (bvsle base (bvsub i64_max mask_16)))
      (and (bvsle base (bvadd base u)) (bvsle (bvadd base u) (bvadd base mask_16))))
  (=> (and (bvule u mask_32) (bvsle base (bvsub i64_max mask_32)))
      (and (bvsle base (bvadd base u)) (bvsle (bvadd base u) (bvadd base mask_32)))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 6. 3VL-safe predicate elimination rules for compressed columns
; ---------------------------------------------------------------------------

; BitPacked: u < 0 is never TRUE (always false or NULL); u >= 0 is TRUE when non-NULL.
(push)
(assert (bvule u mask_32))
(assert (not (and (not_true (bvslt u i64_zero) nu)
                  (=> (not nu)
                      (and (not (bvslt u i64_zero))
                           (is_true (bvsge u i64_zero) nu))))))
(check-sat)
(pop)

; BitPacked: u > maxU is never TRUE; u <= maxU is TRUE when non-NULL.
(push)
(assert (bvule maxU mask_32))
(assert (bvule u maxU))
(assert (not (and (not_true (bvsgt u maxU) nu)
                  (=> (not nu)
                      (and (not (bvsgt u maxU))
                           (is_true (bvsle u maxU) nu))))))
(check-sat)
(pop)

; FOR: x < base and x > base + maxU are never TRUE;
; (x >= base) AND (x <= base + maxU) is TRUE when non-NULL.
(push)
(assert (bvule maxU mask_32))
(assert (bvule u maxU))
(assert (bvsle base (bvsub i64_max maxU)))
(assert (not (let ((x  (bvadd base u))
                   (hi (bvadd base maxU)))
               (and (not_true (bvslt x base) nx)
                    (not_true (bvsgt x hi) nx)
                    (=> (not nx)
                        (is_true (and_v (bvsge x base) nx (bvsle x hi) nx)
                                 (and_n (bvsge x base) nx (bvsle x hi) nx)))))))
(check-sat)
(pop)

; ZigZagW (w=32): d < zz_lo_32 and d > zz_hi_32 are never TRUE;
; in-range predicate is TRUE when non-NULL.
(push)
(assert (bvule u mask_32))
(assert (not (let ((d (zigzag_decode u)))
               (and (not_true (bvslt d zz_lo_32) nu)
                    (not_true (bvsgt d zz_hi_32) nu)
                    (=> (not nu)
                        (is_true (and_v (bvsge d zz_lo_32) nu (bvsle d zz_hi_32) nu)
                                 (and_n (bvsge d zz_lo_32) nu (bvsle d zz_hi_32) nu)))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 7. 3VL counterexample sanity checks: dropping NULL propagation is WRONG
; ---------------------------------------------------------------------------

; On a nullable BitPacked column, when nu is true, (u >= 0) evaluates to NULL
; and is NEVER 3VL-equal to non-null TRUE (folding to constant TRUE is unsound).
(push)
(assert (bvule u mask_32))
(assert nu)
(assert (eq_3vl (bvsge u i64_zero) nu true false))
(check-sat)
(pop)

; On a nullable BitPacked column, when nu is true, NOT(u < 0) evaluates to NULL
; and is NEVER 3VL-equal to non-null TRUE (folding (u < 0) to non-null FALSE is
; unsound under negation or projection).
(push)
(assert (bvule u mask_32))
(assert nu)
(assert (eq_3vl (not (bvslt u i64_zero)) nu true false))
(check-sat)
(pop)
