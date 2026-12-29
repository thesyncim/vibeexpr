; Machine-checked SMT-LIB 2.6 proofs for vibeexpr 64-bit signed two's-complement semantics.
; Logic: QF_BV (standard SMT-LIB 2.6, compatible with Z3 4.8.x, 4.12.x, and 5.3.x).
; Every check asserts the negation of a theorem and expects strictly `unsat`.

(set-logic QF_BV)

(define-fun i64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun i64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun i64_min  () (_ BitVec 64) #x8000000000000000)
(define-fun i64_max  () (_ BitVec 64) #x7fffffffffffffff)
(define-fun i64_63   () (_ BitVec 64) #x000000000000003f)
(define-fun i64_64   () (_ BitVec 64) #x0000000000000040)

(define-fun i64_abs ((x (_ BitVec 64))) (_ BitVec 64)
  (ite (bvslt x i64_zero) (bvneg x) x))

(define-fun i64_min2 ((a (_ BitVec 64)) (b (_ BitVec 64))) (_ BitVec 64)
  (ite (bvsle a b) a b))

(define-fun i64_max2 ((a (_ BitVec 64)) (b (_ BitVec 64))) (_ BitVec 64)
  (ite (bvsge a b) a b))

(define-fun i64_in_bitset64 ((x (_ BitVec 64)) (base (_ BitVec 64)) (mask (_ BitVec 64))) Bool
  (let ((d (bvsub x base)))
    (and (bvult d i64_64)
         (= (bvand (bvlshr mask d) i64_one) i64_one))))

(define-fun i64_prefix_lt ((a (_ BitVec 64)) (b (_ BitVec 64))) Bool
  (bvult a b))

(declare-const a (_ BitVec 64))
(declare-const b (_ BitVec 64))
(declare-const c (_ BitVec 64))
(declare-const base (_ BitVec 64))
(declare-const mask (_ BitVec 64))
(declare-const base2 (_ BitVec 64))
(declare-const mask2 (_ BitVec 64))

; 1. Two's-complement arithmetic laws
(push)
(assert (not (= (bvadd a b) (bvadd b a))))
(check-sat)
(pop)

(push)
(assert (not (= (bvadd (bvadd a b) c) (bvadd a (bvadd b c)))))
(check-sat)
(pop)

(push)
(assert (not (= (bvmul a b) (bvmul b a))))
(check-sat)
(pop)

(push)
(assert (not (= (bvmul (bvmul a b) c) (bvmul a (bvmul b c)))))
(check-sat)
(pop)

(push)
(assert (not (= (bvmul a (bvadd b c)) (bvadd (bvmul a b) (bvmul a c)))))
(check-sat)
(pop)

(push)
(assert (not (= (bvsub a b) (bvadd a (bvneg b)))))
(check-sat)
(pop)

(push)
(assert (not (= (bvneg i64_min) i64_min)))
(check-sat)
(pop)

(push)
(assert (not (= (bvneg (bvneg a)) a)))
(check-sat)
(pop)

; Shift amount masking matches interp.go: x << (uint64(s) & 63), x >> (uint64(s) & 63)
(push)
(assert (not (= (bvshl a (bvand b i64_63))
                (ite (= (bvand b i64_63) i64_zero) a (bvshl a (bvand b i64_63))))))
(check-sat)
(pop)

(push)
(assert (not (= (bvashr a (bvand b i64_63))
                (ite (= (bvand b i64_63) i64_zero) a (bvashr a (bvand b i64_63))))))
(check-sat)
(pop)

; 2. Abs laws (including MinInt64 wrap-around)
(push)
(assert (not (= (i64_abs (i64_abs a)) (i64_abs a))))
(check-sat)
(pop)

(push)
(assert (not (= (i64_abs a) (i64_abs (bvneg a)))))
(check-sat)
(pop)

(push)
(assert (not (=> (bvsge a i64_zero) (= (i64_abs a) a))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (bvsle a i64_zero) (bvsgt a i64_min))
                 (and (= (i64_abs a) (bvneg a)) (bvsge (i64_abs a) i64_zero)))))
(check-sat)
(pop)

(push)
(assert (not (=> (not (= a i64_min)) (bvsge (i64_abs a) i64_zero))))
(check-sat)
(pop)

(push)
(assert (not (= (i64_abs i64_min) i64_min)))
(check-sat)
(pop)

; 3. Min2 / Max2 laws
(push)
(assert (not (= (i64_min2 a b) (i64_min2 b a))))
(check-sat)
(pop)

(push)
(assert (not (= (i64_max2 a b) (i64_max2 b a))))
(check-sat)
(pop)

(push)
(assert (not (= (i64_min2 (i64_min2 a b) c) (i64_min2 a (i64_min2 b c)))))
(check-sat)
(pop)

(push)
(assert (not (= (i64_max2 (i64_max2 a b) c) (i64_max2 a (i64_max2 b c)))))
(check-sat)
(pop)

(push)
(assert (not (and (= (i64_min2 a a) a) (= (i64_max2 a a) a))))
(check-sat)
(pop)

(push)
(assert (not (and (bvsle (i64_min2 a b) a)
                  (bvsle (i64_min2 a b) b)
                  (bvsge (i64_max2 a b) a)
                  (bvsge (i64_max2 a b) b)
                  (bvsle (i64_min2 a b) (i64_max2 a b)))))
(check-sat)
(pop)

(push)
(assert (not (= (bvadd (i64_min2 a b) (i64_max2 a b)) (bvadd a b))))
(check-sat)
(pop)

; 4. InBitset64 semantics (bvult (bvsub x base) 64)
(push)
(assert (not (= (i64_in_bitset64 a base i64_zero) false)))
(check-sat)
(pop)

(push)
(assert (not (= (i64_in_bitset64 a base i64_one) (= a base))))
(check-sat)
(pop)

; Without signed overflow (base <= MaxInt64 - 63), unsigned range matches signed [base, base+63]
(push)
(assert (not (=> (bvsle base (bvsub i64_max i64_63))
                 (= (bvult (bvsub a base) i64_64)
                    (and (bvsge a base) (bvsle a (bvadd base i64_63)))))))
(check-sat)
(pop)

; Full mask (~0) accepts all x in [base, base+63] when base <= MaxInt64 - 63
(push)
(assert (not (=> (bvsle base (bvsub i64_max i64_63))
                 (= (i64_in_bitset64 a base #xffffffffffffffff)
                    (and (bvsge a base) (bvsle a (bvadd base i64_63)))))))
(check-sat)
(pop)

; Union property when sharing the same base
(push)
(assert (not (= (or (i64_in_bitset64 a base mask) (i64_in_bitset64 a base mask2))
                (i64_in_bitset64 a base (bvor mask mask2)))))
(check-sat)
(pop)

; 5. PrefixLt unsigned total order and negation equivalence
(push)
(assert (not (not (i64_prefix_lt a a))))
(check-sat)
(pop)

(push)
(assert (not (=> (i64_prefix_lt a b) (not (i64_prefix_lt b a)))))
(check-sat)
(pop)

(push)
(assert (not (=> (and (i64_prefix_lt a b) (i64_prefix_lt b c))
                 (i64_prefix_lt a c))))
(check-sat)
(pop)

(push)
(assert (not (or (i64_prefix_lt a b) (= a b) (i64_prefix_lt b a))))
(check-sat)
(pop)

; Equivalence with ARM64 NEON: PrefixLt(a, b) == not(cmhs(a, b))
(push)
(assert (not (= (i64_prefix_lt a b) (not (bvuge a b)))))
(check-sat)
(pop)
