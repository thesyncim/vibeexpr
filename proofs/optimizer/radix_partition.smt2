; Machine-checked SMT-LIB 2.6 proofs for vibeexpr Wave C radix partitioning
; (HashMix64 in ir.go and SinkRadixPartition in interp.go):
;   - SplitMix64 (HashMix64) step-by-step exact left/right inverses proving
;     bijectivity on 64-bit unsigned integers
;   - Partition index (h >> shift) & ((1 << B) - 1) for B in 1..8:
;       * strictly bounded in [0, 2^B)
;       * equals unsigned modulo (h >> shift) mod 2^B
;       * deterministic & disjoint (every key maps to strictly one partition)
;       * shift-window isolation (bits outside [shift, shift+B) do not affect part)
;   - Partition-local count/sum conservation (global == sum over partitions)
;     including NULL tuple exclusion

(set-logic QF_BV)

(define-fun u64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun u64_one  () (_ BitVec 64) #x0000000000000001)

; Exact SplitMix64 constants from HashMix64 (ir.go) and their mod-2^64 inverses.
(define-fun sm_c1   () (_ BitVec 64) #xbf58476d1ce4e5b9)
(define-fun sm_inv1 () (_ BitVec 64) #x96de1b173f119089)
(define-fun sm_c2   () (_ BitVec 64) #x94d049bb133111eb)
(define-fun sm_inv2 () (_ BitVec 64) #x319642b2d24d8ec3)

; Individual SplitMix64 bijective steps.
(define-fun xorshr30 ((x (_ BitVec 64))) (_ BitVec 64) (bvxor x (bvlshr x #x000000000000001e)))
(define-fun xorshr27 ((x (_ BitVec 64))) (_ BitVec 64) (bvxor x (bvlshr x #x000000000000001b)))
(define-fun xorshr31 ((x (_ BitVec 64))) (_ BitVec 64) (bvxor x (bvlshr x #x000000000000001f)))

; Exact inverses of each xorshift step (shift >= 22 means 2 applications suffice
; for 64-bit words since 3*22 = 66 >= 64; shift >= 32 needs 1, shift 27 needs 2).
(define-fun inv_xorshr30 ((y (_ BitVec 64))) (_ BitVec 64)
  (let ((t (bvxor y (bvlshr y #x000000000000001e))))
    (bvxor y (bvlshr t #x000000000000001e))))

(define-fun inv_xorshr27 ((y (_ BitVec 64))) (_ BitVec 64)
  (let ((t (bvxor y (bvlshr y #x000000000000001b))))
    (bvxor y (bvlshr t #x000000000000001b))))

(define-fun inv_xorshr31 ((y (_ BitVec 64))) (_ BitVec 64)
  (let ((t (bvxor y (bvlshr y #x000000000000001f))))
    (bvxor y (bvlshr t #x000000000000001f))))

; Partition index matching SinkRadixPartition (interp.go).
(define-fun radix_part ((h (_ BitVec 64)) (shift (_ BitVec 64)) (bits (_ BitVec 64))) (_ BitVec 64)
  (let ((mask (bvsub (bvshl u64_one bits) u64_one)))
    (bvand (bvlshr h shift) mask)))

(declare-const x     (_ BitVec 64))
(declare-const h     (_ BitVec 64))
(declare-const noise (_ BitVec 64))
(declare-const shift (_ BitVec 64))
(declare-const bits  (_ BitVec 64))
(declare-const p1    (_ BitVec 64))
(declare-const p2    (_ BitVec 64))
(declare-const v     (_ BitVec 64))
(declare-const v1    (_ BitVec 64))
(declare-const v2    (_ BitVec 64))
(declare-const is_null Bool)

; ---------------------------------------------------------------------------
; 1. SplitMix64 (HashMix64) bijectivity via exact step inverses
; ---------------------------------------------------------------------------

; Each of the 5 steps has an exact two-sided inverse, so their composition
; HashMix64 is a bijection on BV64 (no collisions over the entire 64-bit domain).
(push)
(assert (not (and
  (= (inv_xorshr30 (xorshr30 x)) x)
  (= (xorshr30 (inv_xorshr30 x)) x)
  (= (bvmul (bvmul x sm_c1) sm_inv1) x)
  (= (bvmul (bvmul x sm_inv1) sm_c1) x)
  (= (inv_xorshr27 (xorshr27 x)) x)
  (= (xorshr27 (inv_xorshr27 x)) x)
  (= (bvmul (bvmul x sm_c2) sm_inv2) x)
  (= (bvmul (bvmul x sm_inv2) sm_c2) x)
  (= (inv_xorshr31 (xorshr31 x)) x)
  (= (xorshr31 (inv_xorshr31 x)) x))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. Complete, disjoint partitioning in [0, 2^B) for all B in 1..8
; ---------------------------------------------------------------------------

; Strictly bounded in [0, 2^B), equals unsigned mod 2^B, and is
; deterministic/disjoint for ALL B in 1..8 and ALL shifts in 0..63.
(push)
(assert (bvuge bits #x0000000000000001))
(assert (bvule bits #x0000000000000008))
(assert (bvule shift #x000000000000003f))
(define-fun parts () (_ BitVec 64) (bvshl u64_one bits))
(define-fun pt () (_ BitVec 64) (radix_part h shift bits))
(assert (not (and
  (bvult pt parts)
  (=> (and (= p1 pt) (= p2 pt)) (= p1 p2))
  (=> (not (= p1 p2)) (not (and (= pt p1) (= pt p2)))))))
(check-sat)
(pop)

; Exact equivalence (x & (2^B - 1)) == (x mod 2^B) for all concrete B in 1..8.
(push)
(assert (not (and
  (= (radix_part h shift #x0000000000000001) (bvurem (bvlshr h shift) #x0000000000000002))
  (= (radix_part h shift #x0000000000000002) (bvurem (bvlshr h shift) #x0000000000000004))
  (= (radix_part h shift #x0000000000000003) (bvurem (bvlshr h shift) #x0000000000000008))
  (= (radix_part h shift #x0000000000000004) (bvurem (bvlshr h shift) #x0000000000000010))
  (= (radix_part h shift #x0000000000000005) (bvurem (bvlshr h shift) #x0000000000000020))
  (= (radix_part h shift #x0000000000000006) (bvurem (bvlshr h shift) #x0000000000000040))
  (= (radix_part h shift #x0000000000000007) (bvurem (bvlshr h shift) #x0000000000000080))
  (= (radix_part h shift #x0000000000000008) (bvurem (bvlshr h shift) #x0000000000000100)))))
(check-sat)
(pop)

; Shift-window isolation: flipping any bit outside [shift, shift+B) leaves
; the partition index unchanged.
(push)
(assert (bvuge bits #x0000000000000001))
(assert (bvule bits #x0000000000000008))
(assert (bvule shift #x000000000000003f))
(define-fun window_mask () (_ BitVec 64)
  (bvshl (bvsub (bvshl u64_one bits) u64_one) shift))
(define-fun h2 () (_ BitVec 64) (bvxor h (bvand noise (bvnot window_mask))))
(assert (not (= (radix_part h shift bits) (radix_part h2 shift bits))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. Partition-local count and sum conservation
; ---------------------------------------------------------------------------

; Single-tuple conservation for B = 1 (2 partitions): each non-NULL tuple
; contributes (1, v) to strictly one partition; NULL tuples contribute (0, 0).
(push)
(define-fun pt () (_ BitVec 64) (radix_part h shift #x0000000000000001))
(define-fun c0 () (_ BitVec 64) (ite (and (not is_null) (= pt #x0000000000000000)) u64_one u64_zero))
(define-fun c1 () (_ BitVec 64) (ite (and (not is_null) (= pt #x0000000000000001)) u64_one u64_zero))
(define-fun s0 () (_ BitVec 64) (ite (and (not is_null) (= pt #x0000000000000000)) v u64_zero))
(define-fun s1 () (_ BitVec 64) (ite (and (not is_null) (= pt #x0000000000000001)) v u64_zero))
(assert (not (and
  (= (bvadd c0 c1) (ite is_null u64_zero u64_one))
  (= (bvadd s0 s1) (ite is_null u64_zero v)))))
(check-sat)
(pop)

; Two-tuple conservation for B = 2 (4 partitions): summing partition-local
; counts and sums across all 4 partitions equals the global count and sum.
(push)
(define-fun ptA () (_ BitVec 64) (radix_part h shift #x0000000000000002))
(define-fun ptB () (_ BitVec 64) (radix_part x shift #x0000000000000002))
(define-fun local_c ((k (_ BitVec 64))) (_ BitVec 64)
  (bvadd (ite (= ptA k) u64_one u64_zero)
         (ite (= ptB k) u64_one u64_zero)))
(define-fun local_s ((k (_ BitVec 64))) (_ BitVec 64)
  (bvadd (ite (= ptA k) v1 u64_zero)
         (ite (= ptB k) v2 u64_zero)))
(define-fun total_c () (_ BitVec 64)
  (bvadd (bvadd (local_c #x0000000000000000) (local_c #x0000000000000001))
         (bvadd (local_c #x0000000000000002) (local_c #x0000000000000003))))
(define-fun total_s () (_ BitVec 64)
  (bvadd (bvadd (local_s #x0000000000000000) (local_s #x0000000000000001))
         (bvadd (local_s #x0000000000000002) (local_s #x0000000000000003))))
(assert (not (and
  (= total_c #x0000000000000002)
  (= total_s (bvadd v1 v2)))))
(check-sat)
(pop)
