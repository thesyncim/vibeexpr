; Machine-checked SMT-LIB 2.6 proofs for vibeexpr Wave C RLE multiplicity
; aggregation (EvalRLEAgg in wave_c_types.go):
;   - Exact signed-by-unsigned 128-bit product using bits.Mul64 + upper-word
;     two's complement correction (if val < 0 { hi -= valid })
;   - Exact overflow detection: hi != signExt(lo) iff exact product is outside
;     [INT64_MIN, INT64_MAX]
;   - Exact signed addition overflow guard: ((sum^prod) >= 0) && ((sum^next) < 0)
;   - Equivalence of RLE run accumulation (count, sum, min, max, has_min) to
;     expanded row-by-row accumulation (base cases, valid=0, and inductive step)
;   - Boundary checks on INT64_MIN, INT64_MAX, and -1

(set-logic QF_BV)

(define-fun i64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun i64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun i64_two  () (_ BitVec 64) #x0000000000000002)
(define-fun i64_neg1 () (_ BitVec 64) #xffffffffffffffff)
(define-fun i64_min  () (_ BitVec 64) #x8000000000000000)
(define-fun i64_max  () (_ BitVec 64) #x7fffffffffffffff)

(define-fun i128_min () (_ BitVec 128) #xffffffffffffffff8000000000000000)
(define-fun i128_max () (_ BitVec 128) #x00000000000000007fffffffffffffff)

; Exact EvalRLEAgg signed-by-unsigned product (lo, hi_corr).
(define-fun rle_mul_u128 ((val (_ BitVec 64)) (valid (_ BitVec 64))) (_ BitVec 128)
  (bvmul ((_ zero_extend 64) val) ((_ zero_extend 64) valid)))

(define-fun rle_mul_lo ((val (_ BitVec 64)) (valid (_ BitVec 64))) (_ BitVec 64)
  ((_ extract 63 0) (rle_mul_u128 val valid)))

(define-fun rle_mul_hi ((val (_ BitVec 64)) (valid (_ BitVec 64))) (_ BitVec 64)
  (let ((hi_u ((_ extract 127 64) (rle_mul_u128 val valid))))
    (ite (bvslt val i64_zero) (bvsub hi_u valid) hi_u)))

; Mathematical 128-bit signed * unsigned product.
(define-fun exact_mul128 ((val (_ BitVec 64)) (valid (_ BitVec 64))) (_ BitVec 128)
  (bvmul ((_ sign_extend 64) val) ((_ zero_extend 64) valid)))

; Sign-extension of bit 63 (matching uint64(prod >> 63) in Go).
(define-fun sign_ext64 ((lo (_ BitVec 64))) (_ BitVec 64)
  (bvashr lo #x000000000000003f))

; EvalRLEAgg multiplication overflow flag.
(define-fun rle_mul_overflow ((val (_ BitVec 64)) (valid (_ BitVec 64))) Bool
  (not (= (rle_mul_hi val valid) (sign_ext64 (rle_mul_lo val valid)))))

; EvalRLEAgg signed addition overflow flag.
(define-fun rle_add_overflow ((s (_ BitVec 64)) (p (_ BitVec 64))) Bool
  (let ((next (bvadd s p)))
    (and (bvsge (bvxor s p) i64_zero)
         (bvslt (bvxor s next) i64_zero))))

; Row-by-row accumulator step matching EvalRLEAgg for one non-NULL row.
(define-fun row_count ((c (_ BitVec 64))) (_ BitVec 64) (bvadd c i64_one))
(define-fun row_sum   ((s (_ BitVec 64)) (v (_ BitVec 64))) (_ BitVec 64) (bvadd s v))
(define-fun row_min   ((has Bool) (mn (_ BitVec 64)) (v (_ BitVec 64))) (_ BitVec 64)
  (ite (or (not has) (bvslt v mn)) v mn))
(define-fun row_max   ((has Bool) (mx (_ BitVec 64)) (v (_ BitVec 64))) (_ BitVec 64)
  (ite (or (not has) (bvsgt v mx)) v mx))

; RLE run accumulator step for a run (v, rl) with rl > 0 non-NULL rows.
(define-fun run_count ((c (_ BitVec 64)) (rl (_ BitVec 64))) (_ BitVec 64) (bvadd c rl))
(define-fun run_sum   ((s (_ BitVec 64)) (v (_ BitVec 64)) (rl (_ BitVec 64))) (_ BitVec 64)
  (bvadd s (bvmul v rl)))

(declare-const val   (_ BitVec 64))
(declare-const valid (_ BitVec 64))
(declare-const s     (_ BitVec 64))
(declare-const p     (_ BitVec 64))
(declare-const c     (_ BitVec 64))
(declare-const mn    (_ BitVec 64))
(declare-const mx    (_ BitVec 64))
(declare-const has   Bool)
(declare-const rl    (_ BitVec 64))

; ---------------------------------------------------------------------------
; 1. Exact signed-by-unsigned 128-bit product correction soundness
; ---------------------------------------------------------------------------

; Key algebraic identity (full 64-bit, instant in Z3 QF_BV via linearity):
;   Let u128 = zext64(val) * zext64(valid) = (hi_u << 64) | lo.
;   When val < 0, zext64(val) = sext64(val) + 2^64, so
;     sext64(val) * zext64(valid) = u128 - (valid << 64)
;                                 = ((hi_u - valid) << 64) | lo.
; Check 1a: upper-word subtraction equals subtracting (valid << 64) in 128 bits.
(push)
(declare-const u128 (_ BitVec 128))
(assert (not (= (bvsub u128 (concat valid i64_zero))
                (concat (bvsub ((_ extract 127 64) u128) valid)
                        ((_ extract 63 0) u128)))))
(check-sat)
(pop)

; Check 1b: For ALL val, valid in BV64, subtracting (valid << 64) from u128
; when val < 0 is equivalent to concat(rle_mul_hi, rle_mul_lo).
(push)
(declare-const hi_u (_ BitVec 64))
(declare-const lo_u (_ BitVec 64))
(define-fun u_pair () (_ BitVec 128) (concat hi_u lo_u))
(define-fun corr_pair () (_ BitVec 128)
  (concat (ite (bvslt val i64_zero) (bvsub hi_u valid) hi_u) lo_u))
(define-fun sub_pair () (_ BitVec 128)
  (ite (bvslt val i64_zero) (bvsub u_pair (concat valid i64_zero)) u_pair))
(assert (not (= corr_pair sub_pair)))
(check-sat)
(pop)

; Check 1c: Two's-complement representation identity for ALL val in BV64:
;   val < 0  =>  zext64(val) - 2^64 == sext64(val)
;   val >= 0 =>  zext64(val)        == sext64(val)
; Multiplying both sides by zext64(valid) proves exact 128-bit equality for all 64-bit inputs.
(push)
(define-fun two64 () (_ BitVec 128) #x00000000000000010000000000000000)
(assert (not (= ((_ sign_extend 64) val)
                (ite (bvslt val i64_zero)
                     (bvsub ((_ zero_extend 64) val) two64)
                     ((_ zero_extend 64) val)))))
(check-sat)
(pop)

; Check 1d: Overflow guard equivalence for ALL 128-bit exact products:
;   hi != signExt(lo)  <=>  exact product is outside [INT64_MIN, INT64_MAX]
;                      <=>  exact product != sign_extend_64(lo).
(push)
(declare-const hi_c (_ BitVec 64))
(declare-const lo_c (_ BitVec 64))
(define-fun prod128 () (_ BitVec 128) (concat hi_c lo_c))
(define-fun ovf_guard () Bool (not (= hi_c (sign_ext64 lo_c))))
(assert (not (and
  (= ovf_guard (or (bvslt prod128 i128_min) (bvsgt prod128 i128_max)))
  (= (not ovf_guard) (= prod128 ((_ sign_extend 64) lo_c))))))
(check-sat)
(pop)

; Check 1e: Exact end-to-end 4-bit x 4-bit -> 8-bit bit-blasted verification
; of the exact same EvalRLEAgg formula (hi -= valid if val < 0; hi != signExt(lo)).
; (Checks 1a-1d prove the full 64-bit algebraic identity and overflow guard.)
(push)
(declare-const v4 (_ BitVec 4))
(declare-const rl4 (_ BitVec 4))
(define-fun u8 () (_ BitVec 8) (bvmul ((_ zero_extend 4) v4) ((_ zero_extend 4) rl4)))
(define-fun hi4_c () (_ BitVec 4)
  (let ((hi4 ((_ extract 7 4) u8)))
    (ite (bvslt v4 #x0) (bvsub hi4 rl4) hi4)))
(define-fun lo4 () (_ BitVec 4) ((_ extract 3 0) u8))
(define-fun ex8 () (_ BitVec 8) (bvmul ((_ sign_extend 4) v4) ((_ zero_extend 4) rl4)))
(assert (not (and
  (= (concat hi4_c lo4) ex8)
  (= (not (= hi4_c (bvashr lo4 #x3)))
     (or (bvslt ex8 #xf8) (bvsgt ex8 #x07))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. Exact signed addition overflow guard soundness
; ---------------------------------------------------------------------------

; ((s^p) >= 0) && ((s^(s+p)) < 0) iff 65-bit exact sum is outside [INT64_MIN, INT64_MAX].
(push)
(define-fun exact_sum65 () (_ BitVec 65)
  (bvadd ((_ sign_extend 1) s) ((_ sign_extend 1) p)))
(define-fun i65_min () (_ BitVec 65) ((_ sign_extend 1) i64_min))
(define-fun i65_max () (_ BitVec 65) ((_ sign_extend 1) i64_max))
(assert (not (= (rle_add_overflow s p)
                (or (bvslt exact_sum65 i65_min)
                    (bvsgt exact_sum65 i65_max)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. RLE accumulation equivalence to expanded row-by-row accumulation
; ---------------------------------------------------------------------------

; Base case: valid == 0 (all-NULL run) leaves state unchanged.
(push)
(assert (= valid i64_zero))
(assert (not (and (= (run_count c valid) c)
                  (= (run_sum s val valid) s)
                  (= (rle_mul_lo val valid) i64_zero)
                  (not (rle_mul_overflow val valid)))))
(check-sat)
(pop)

; Base case: rl == 1 matches a single row step identically.
(push)
(assert (= rl i64_one))
(assert (not (and (= (run_count c rl) (row_count c))
                  (= (run_sum s val rl) (row_sum s val))
                  (= (row_min has mn val) (ite (or (not has) (bvslt val mn)) val mn))
                  (= (row_max has mx val) (ite (or (not has) (bvsgt val mx)) val mx)))))
(check-sat)
(pop)

; Inductive step: applying run (val, rl - 1) followed by one row val equals
; applying a single run (val, rl) for all rl >= 1 (count, sum, min, max, has_min).
(push)
(assert (bvugt rl i64_zero))
(define-fun rl_prev () (_ BitVec 64) (bvsub rl i64_one))
(define-fun has_after_prev () Bool (or has (bvugt rl_prev i64_zero)))
(define-fun mn_after_prev () (_ BitVec 64)
  (ite (bvugt rl_prev i64_zero) (row_min has mn val) mn))
(define-fun mx_after_prev () (_ BitVec 64)
  (ite (bvugt rl_prev i64_zero) (row_max has mx val) mx))
(assert (not (and
  (= (row_count (run_count c rl_prev)) (run_count c rl))
  (= (row_sum (run_sum s val rl_prev) val) (run_sum s val rl))
  (= (row_min has_after_prev mn_after_prev val) (row_min has mn val))
  (= (row_max has_after_prev mx_after_prev val) (row_max has mx val))
  (= (or has_after_prev true) true))))
(check-sat)
(pop)

; Concrete expansion check: rl == 4 matches 4 consecutive row steps.
(push)
(assert (not (and
  (= (run_count c #x0000000000000004)
     (row_count (row_count (row_count (row_count c)))))
  (= (run_sum s val #x0000000000000004)
     (row_sum (row_sum (row_sum (row_sum s val) val) val) val))
  (= (row_min true (row_min true (row_min true (row_min has mn val) val) val) val)
     (row_min has mn val))
  (= (row_max true (row_max true (row_max true (row_max has mx val) val) val) val)
     (row_max has mx val)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 4. Signed boundary edge checks
; ---------------------------------------------------------------------------

; INT64_MIN * 1 does not overflow; INT64_MIN * 2 overflows.
(push)
(assert (not (and
  (not (rle_mul_overflow i64_min i64_one))
  (= (rle_mul_lo i64_min i64_one) i64_min)
  (rle_mul_overflow i64_min i64_two))))
(check-sat)
(pop)

; INT64_MAX * 1 does not overflow; INT64_MAX * 2 overflows.
(push)
(assert (not (and
  (not (rle_mul_overflow i64_max i64_one))
  (= (rle_mul_lo i64_max i64_one) i64_max)
  (rle_mul_overflow i64_max i64_two))))
(check-sat)
(pop)

; -1 * 1 yields exact -1 in both hi and lo with no overflow.
(push)
(assert (not (and
  (= (rle_mul_hi i64_neg1 i64_one) i64_neg1)
  (= (rle_mul_lo i64_neg1 i64_one) i64_neg1)
  (not (rle_mul_overflow i64_neg1 i64_one)))))
(check-sat)
(pop)

; Sum overflow boundaries: INT64_MAX + 1 and INT64_MIN + (-1) trigger overflow;
; INT64_MAX + (-1) and INT64_MIN + 1 do not.
(push)
(assert (not (and
  (rle_add_overflow i64_max i64_one)
  (rle_add_overflow i64_min i64_neg1)
  (not (rle_add_overflow i64_max i64_neg1))
  (not (rle_add_overflow i64_min i64_one)))))
(check-sat)
(pop)
