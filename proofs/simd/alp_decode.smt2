; Machine-checked SMT-LIB 2.6 proofs for vibeexpr ALP float64 column decoding
; (OpColRefALP in interp.go) and dictionary-code OpInBitset64 rewrites:
;   - Exception override equivalence: ite(excBit, excVal, decVal) == BSL mask blend
;     across all 2^64 IEEE-754 bit patterns (including NaN, Inf, -0.0, subnormals)
;   - Exception bitmap shift/mask equivalence & NULL propagation precedence
;   - Exact signed non-overflow & monotonicity for FOR addition (packed + base)
;     across all 5 widths {2, 4, 8, 16, 32} + tightness check
;   - 2-lane SIMD packed extraction + FOR + exception override equivalence vs scalar
;   - Dict-code OpInBitset64 rewrite soundness (len(dict) <= 64) and NULL propagation
;   - Counterexample sanity check: treating NULL dict entry as non-null FALSE under NOT

(set-logic QF_BV)

(define-fun i64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun i64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun i64_two  () (_ BitVec 64) #x0000000000000002)
(define-fun i64_3    () (_ BitVec 64) #x0000000000000003)
(define-fun i64_4    () (_ BitVec 64) #x0000000000000004)
(define-fun i64_5    () (_ BitVec 64) #x0000000000000005)
(define-fun i64_8    () (_ BitVec 64) #x0000000000000008)
(define-fun i64_16   () (_ BitVec 64) #x0000000000000010)
(define-fun i64_24   () (_ BitVec 64) #x0000000000000018)
(define-fun i64_63   () (_ BitVec 64) #x000000000000003f)
(define-fun i64_64   () (_ BitVec 64) #x0000000000000040)
(define-fun i64_max  () (_ BitVec 64) #x7fffffffffffffff)
(define-fun m1       () (_ BitVec 64) #xffffffffffffffff)

(define-fun mask_2   () (_ BitVec 64) #x0000000000000003)
(define-fun mask_4   () (_ BitVec 64) #x000000000000000f)
(define-fun mask_8   () (_ BitVec 64) #x00000000000000ff)
(define-fun mask_16  () (_ BitVec 64) #x000000000000ffff)
(define-fun mask_32  () (_ BitVec 64) #x00000000ffffffff)

(define-fun b2m ((b Bool)) (_ BitVec 64) (ite b m1 i64_zero))
(define-fun bsl ((sel (_ BitVec 64)) (t (_ BitVec 64)) (f (_ BitVec 64))) (_ BitVec 64)
  (bvor (bvand sel t) (bvand (bvnot sel) f)))

; Byte extraction helper from a 128-bit LSB-first packed buffer (16 bytes).
(define-fun buf_byte ((b (_ BitVec 128)) (idx (_ BitVec 128))) (_ BitVec 64)
  ((_ zero_extend 56) ((_ extract 7 0) (bvlshr b (bvshl idx #x00000000000000000000000000000003)))))

; Exact readPackedUint models matching interp.go across widths {2, 4, 8, 16, 32}.
(define-fun unpack_2 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (let ((byte_val (buf_byte b ((_ zero_extend 64) (bvlshr r i64_two))))
        (shift    (bvshl (bvand r i64_3) i64_one)))
    (bvand (bvlshr byte_val shift) mask_2)))

(define-fun unpack_4 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (let ((byte_val (buf_byte b ((_ zero_extend 64) (bvlshr r i64_one))))
        (shift    (bvshl (bvand r i64_one) i64_two)))
    (bvand (bvlshr byte_val shift) mask_4)))

(define-fun unpack_8 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (buf_byte b ((_ zero_extend 64) r)))

(define-fun unpack_16 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (let ((off ((_ zero_extend 64) (bvshl r i64_one))))
    (bvor (buf_byte b off)
          (bvshl (buf_byte b (bvadd off #x00000000000000000000000000000001)) i64_8))))

(define-fun unpack_32 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (let ((off ((_ zero_extend 64) (bvshl r i64_two))))
    (bvor (bvor (buf_byte b off)
                (bvshl (buf_byte b (bvadd off #x00000000000000000000000000000001)) i64_8))
          (bvor (bvshl (buf_byte b (bvadd off #x00000000000000000000000000000002)) i64_16)
                (bvshl (buf_byte b (bvadd off #x00000000000000000000000000000003)) i64_24)))))

; Scalar OpColRefALP override model matching interp.go:
;   if col_null { return 0, NULL }
;   if has_exc_bm && exc_bit { return exc_val, non-NULL }
;   return dec_val, non-NULL
(define-fun alp_scalar_v ((col_null Bool) (has_bm Bool) (exc_bit Bool)
                          (exc_val (_ BitVec 64)) (dec_val (_ BitVec 64))) (_ BitVec 64)
  (ite col_null i64_zero
       (ite (and has_bm exc_bit) exc_val dec_val)))

; SQL 3VL helpers
(define-fun eq_3vl_b ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

(define-fun is_true ((v Bool) (n Bool)) Bool (and (not n) v))

; OpInBitset64 model with base = 0 matching interp.go:413-416.
(define-fun in_bs0 ((code (_ BitVec 64)) (mask (_ BitVec 64))) Bool
  (and (bvult code i64_64)
       (not (= (bvand (bvlshr mask code) i64_one) i64_zero))))

; Valid length mask: bit i is 1 iff i < dict_len (for dict_len in [0, 64]).
(define-fun len_mask ((n (_ BitVec 64))) (_ BitVec 64)
  (ite (= n i64_64) m1 (bvsub (bvshl i64_one n) i64_one)))

(declare-const buf      (_ BitVec 128))
(declare-const r        (_ BitVec 64))
(declare-const u        (_ BitVec 64))
(declare-const base     (_ BitVec 64))
(declare-const max_u    (_ BitVec 64))
(declare-const exc_bm   (_ BitVec 64))
(declare-const exc_v0   (_ BitVec 64)) (declare-const exc_v1 (_ BitVec 64))
(declare-const dec_v0   (_ BitVec 64)) (declare-const dec_v1 (_ BitVec 64))
(declare-const col_null Bool) (declare-const has_bm Bool)
(declare-const cn0      Bool) (declare-const cn1 Bool)

(declare-const dict_len (_ BitVec 64))
(declare-const pvec     (_ BitVec 64))
(declare-const code     (_ BitVec 64))
(declare-const code_null Bool)
(declare-const d0 (_ BitVec 64)) (declare-const d1 (_ BitVec 64))
(declare-const d2 (_ BitVec 64)) (declare-const d3 (_ BitVec 64))
(declare-const lo (_ BitVec 64)) (declare-const hi (_ BitVec 64))
(declare-const entry_null Bool)

; ---------------------------------------------------------------------------
; 1. ALP FOR + exception override equivalence (all 2^64 IEEE-754 bit patterns)
; ---------------------------------------------------------------------------

; Exception bit extraction (shift-right & 1) == (mask & (1 << bit_idx)) != 0,
; and scalar ite(excBit, excVal, decVal) matches branchless SIMD BSL blend
; while NULL col precedence zeroes output cleanly.
(push)
(assert (not (let ((bit_idx (bvand r i64_63)))
               (let ((exc_shift (not (= (bvand (bvlshr exc_bm bit_idx) i64_one) i64_zero)))
                     (exc_mask  (not (= (bvand exc_bm (bvshl i64_one bit_idx)) i64_zero))))
                 (let ((eff_exc (and has_bm exc_mask)))
                   (and (= exc_shift exc_mask)
                        (= (alp_scalar_v col_null has_bm exc_shift exc_v0 dec_v0)
                           (bvand (bvnot (b2m col_null))
                                  (bsl (b2m eff_exc) exc_v0 dec_v0)))))))))
(check-sat)
(pop)

; Exception preservation: whenever !col_null, has_bm, and exc_bit is set,
; ANY non-zero exception bit pattern (including IEEE-754 NaN, +Inf, -Inf, -0.0)
; is emitted verbatim and never dropped or overwritten by dec_v0.
(push)
(assert (not col_null))
(assert has_bm)
(assert (let ((bit_idx (bvand r i64_63)))
          (not (= (bvand exc_bm (bvshl i64_one bit_idx)) i64_zero))))
(assert (not (let ((bit_idx (bvand r i64_63)))
               (let ((exc_shift (not (= (bvand (bvlshr exc_bm bit_idx) i64_one) i64_zero))))
                 (and (= (alp_scalar_v col_null has_bm exc_shift exc_v0 dec_v0) exc_v0)
                      (=> (not (= exc_v0 i64_zero))
                          (not (= (alp_scalar_v col_null has_bm exc_shift exc_v0 dec_v0) i64_zero))))))))
(check-sat)
(pop)

; Concrete IEEE-754 special exception bit patterns: qNaN, sNaN, +Inf, -Inf, -0.0.
(push)
(assert (not (and
  (= (alp_scalar_v false true true #x7ff8000000000001 dec_v0) #x7ff8000000000001) ; qNaN payload
  (= (alp_scalar_v false true true #x7ff0000000000001 dec_v0) #x7ff0000000000001) ; sNaN payload
  (= (alp_scalar_v false true true #x7ff0000000000000 dec_v0) #x7ff0000000000000) ; +Inf
  (= (alp_scalar_v false true true #xfff0000000000000 dec_v0) #xfff0000000000000) ; -Inf
  (= (alp_scalar_v false true true #x8000000000000000 dec_v0) #x8000000000000000)))); -0.0
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. Exact packed + base signed non-overflow check for widths {2, 4, 8, 16, 32}
; ---------------------------------------------------------------------------

; General 65-bit exactness: for 0 <= u <= max_u <= INT64_MAX and
; base <= INT64_MAX - max_u, 64-bit (u + base) never overflows signed int64
; and matches exact 65-bit signed addition with base <= u + base <= base + max_u.
(push)
(assert (bvule max_u i64_max))
(assert (bvule u max_u))
(assert (bvsle base (bvsub i64_max max_u)))
(assert (not (let ((sum64 (bvadd u base))
                   (hi64  (bvadd base max_u))
                   (sum65 (bvadd ((_ zero_extend 1) u)
                                 ((_ sign_extend 1) base))))
               (and (= ((_ sign_extend 1) sum64) sum65)
                    (bvsle base sum64)
                    (bvsle sum64 hi64)))))
(check-sat)
(pop)

; Width-specific exactness across all 5 ALP packed widths {2, 4, 8, 16, 32}.
(push)
(assert (not (and
  (=> (and (bvule u mask_2)  (bvsle base (bvsub i64_max mask_2)))
      (= ((_ sign_extend 1) (bvadd u base))
         (bvadd ((_ zero_extend 1) u) ((_ sign_extend 1) base))))
  (=> (and (bvule u mask_4)  (bvsle base (bvsub i64_max mask_4)))
      (= ((_ sign_extend 1) (bvadd u base))
         (bvadd ((_ zero_extend 1) u) ((_ sign_extend 1) base))))
  (=> (and (bvule u mask_8)  (bvsle base (bvsub i64_max mask_8)))
      (= ((_ sign_extend 1) (bvadd u base))
         (bvadd ((_ zero_extend 1) u) ((_ sign_extend 1) base))))
  (=> (and (bvule u mask_16) (bvsle base (bvsub i64_max mask_16)))
      (= ((_ sign_extend 1) (bvadd u base))
         (bvadd ((_ zero_extend 1) u) ((_ sign_extend 1) base))))
  (=> (and (bvule u mask_32) (bvsle base (bvsub i64_max mask_32)))
      (= ((_ sign_extend 1) (bvadd u base))
         (bvadd ((_ zero_extend 1) u) ((_ sign_extend 1) base)))))))
(check-sat)
(pop)

; Tightness: base = (INT64_MAX - mask_w) + 1 strictly overflows at u = mask_w.
(push)
(assert (not (and
  (bvslt (bvadd mask_2  (bvadd (bvsub i64_max mask_2)  i64_one)) (bvadd (bvsub i64_max mask_2)  i64_one))
  (bvslt (bvadd mask_4  (bvadd (bvsub i64_max mask_4)  i64_one)) (bvadd (bvsub i64_max mask_4)  i64_one))
  (bvslt (bvadd mask_8  (bvadd (bvsub i64_max mask_8)  i64_one)) (bvadd (bvsub i64_max mask_8)  i64_one))
  (bvslt (bvadd mask_16 (bvadd (bvsub i64_max mask_16) i64_one)) (bvadd (bvsub i64_max mask_16) i64_one))
  (bvslt (bvadd mask_32 (bvadd (bvsub i64_max mask_32) i64_one)) (bvadd (bvsub i64_max mask_32) i64_one)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. 2-lane SIMD packed extraction + FOR + exception override vs scalar
; ---------------------------------------------------------------------------

; 2-lane SIMD packed lane extraction matches independent scalar readPackedUint
; for adjacent rows (r, r+1) across all 5 widths {2, 4, 8, 16, 32}.
(push)
(assert (bvult r i64_63))
(assert (not (let ((r1 (bvadd r i64_one)))
               (let ((s0 (unpack_2 buf r))
                     (s1 (unpack_2 buf r1))
                     (v  (bvlshr buf ((_ zero_extend 64) (bvshl r i64_one)))))
                 (and (= ((_ zero_extend 62) ((_ extract 1 0) v)) s0)
                      (= ((_ zero_extend 62) ((_ extract 3 2) v)) s1))))))
(check-sat)
(pop)

(push)
(assert (bvult r #x000000000000001f))
(assert (not (let ((r1 (bvadd r i64_one)))
               (let ((s0 (unpack_4 buf r))
                     (s1 (unpack_4 buf r1))
                     (v  (bvlshr buf ((_ zero_extend 64) (bvshl r i64_two)))))
                 (and (= ((_ zero_extend 60) ((_ extract 3 0) v)) s0)
                      (= ((_ zero_extend 60) ((_ extract 7 4) v)) s1))))))
(check-sat)
(pop)

(push)
(assert (bvult r #x000000000000000f))
(assert (not (let ((r1 (bvadd r i64_one)))
               (let ((s0 (unpack_8 buf r))
                     (s1 (unpack_8 buf r1))
                     (v  (bvlshr buf ((_ zero_extend 64) (bvshl r i64_3)))))
                 (and (= ((_ zero_extend 56) ((_ extract  7 0) v)) s0)
                      (= ((_ zero_extend 56) ((_ extract 15 8) v)) s1))))))
(check-sat)
(pop)

(push)
(assert (bvult r #x0000000000000007))
(assert (not (let ((r1 (bvadd r i64_one)))
               (let ((s0 (unpack_16 buf r))
                     (s1 (unpack_16 buf r1))
                     (v  (bvlshr buf ((_ zero_extend 64) (bvshl r i64_4)))))
                 (and (= ((_ zero_extend 48) ((_ extract 15  0) v)) s0)
                      (= ((_ zero_extend 48) ((_ extract 31 16) v)) s1))))))
(check-sat)
(pop)

(push)
(assert (bvult r i64_3))
(assert (not (let ((r1 (bvadd r i64_one)))
               (let ((s0 (unpack_32 buf r))
                     (s1 (unpack_32 buf r1))
                     (v  (bvlshr buf ((_ zero_extend 64) (bvshl r i64_5)))))
                 (and (= ((_ zero_extend 32) ((_ extract 31  0) v)) s0)
                      (= ((_ zero_extend 32) ((_ extract 63 32) v)) s1))))))
(check-sat)
(pop)

; 2-lane SIMD packed FOR addition (with 64-bit lanes packed in 128-bit vector)
; and exception override BSL blend match independent scalar evaluations.
(push)
(assert (bvult r i64_3))
(assert (not (let ((r1 (bvadd r i64_one)))
               (let ((u0 (unpack_32 buf r))
                     (u1 (unpack_32 buf r1)))
                 (let ((sum_lo (bvadd u0 base))
                       (sum_hi (bvadd u1 base))
                       (exc0 (and has_bm (not (= (bvand exc_bm (bvshl i64_one r)) i64_zero))))
                       (exc1 (and has_bm (not (= (bvand exc_bm (bvshl i64_one r1)) i64_zero)))))
                   (let ((vec_sum (concat sum_hi sum_lo))
                         (vec_exc (concat (bvand (bvnot (b2m cn1)) (bsl (b2m exc1) exc_v1 dec_v1))
                                          (bvand (bvnot (b2m cn0)) (bsl (b2m exc0) exc_v0 dec_v0)))))
                     (and (= ((_ extract  63  0) vec_sum) (bvadd u0 base))
                          (= ((_ extract 127 64) vec_sum) (bvadd u1 base))
                          (= ((_ extract  63  0) vec_exc) (alp_scalar_v cn0 has_bm exc0 exc_v0 dec_v0))
                          (= ((_ extract 127 64) vec_exc) (alp_scalar_v cn1 has_bm exc1 exc_v1 dec_v1)))))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 4. Dict-code OpInBitset64 rewrite soundness (len(dict) <= 64) & NULLs
; ---------------------------------------------------------------------------

; General theorem for any dict_len in [0, 64] and any predicate truth bitvector
; pvec (bit i = 1 iff dict[i] satisfies pred):
;   mask = len_mask(dict_len) & pvec
;   1. NULL code -> SQL NULL for both OpInBitset64 and rewritten predicate.
;   2. Non-NULL code < dict_len:
;        in_bs0(code, mask) <=> (code < dict_len && ((mask >> code) & 1) != 0)
;                           <=> ((pvec >> code) & 1) != 0
;   3. Non-NULL code >= dict_len (including code >= 64):
;        in_bs0(code, mask) == false (never hits out-of-bounds dict entry).
(push)
(assert (bvule dict_len i64_64))
(assert (let ((mask (bvand (len_mask dict_len) pvec)))
          (not (and
            (= (and (bvult code dict_len)
                    (not (= (bvand (bvlshr mask code) i64_one) i64_zero)))
               (in_bs0 code mask))
            (=> (not code_null)
                (and (=> (bvult code dict_len)
                         (= (in_bs0 code mask)
                            (not (= (bvand (bvlshr pvec code) i64_one) i64_zero))))
                     (=> (bvuge code dict_len)
                         (not (in_bs0 code mask)))))
            (eq_3vl_b (in_bs0 code mask) code_null
                      (and (bvult code dict_len)
                           (not (= (bvand (bvlshr mask code) i64_one) i64_zero)))
                      code_null)))))
(check-sat)
(pop)

; Shift-right vs shift-left bit test equivalence for OpInBitset64 when code < 64.
(push)
(assert (bvult code i64_64))
(assert (not (= (not (= (bvand (bvlshr pvec code) i64_one) i64_zero))
                (not (= (bvand pvec (bvshl i64_one code)) i64_zero)))))
(check-sat)
(pop)

; Concrete 4-entry dictionary rewrite for range predicate (lo <= dict[code] <= hi):
; OpInBitset64(code, 0, mask) matches exact 3VL evaluation of pred(dict[code])
; for all code in [0, 3] and returns non-NULL false for all code >= 4.
(push)
(assert (let ((m (bvor (bvor (ite (and (bvsge d0 lo) (bvsle d0 hi)) #x0000000000000001 i64_zero)
                             (ite (and (bvsge d1 lo) (bvsle d1 hi)) #x0000000000000002 i64_zero))
                       (bvor (ite (and (bvsge d2 lo) (bvsle d2 hi)) #x0000000000000004 i64_zero)
                             (ite (and (bvsge d3 lo) (bvsle d3 hi)) #x0000000000000008 i64_zero)))))
          (let ((dv (ite (= code #x0000000000000000) d0
                    (ite (= code #x0000000000000001) d1
                    (ite (= code #x0000000000000002) d2 d3)))))
            (not (and
              (=> (bvult code i64_4)
                  (eq_3vl_b (in_bs0 code m) code_null
                            (and (bvsge dv lo) (bvsle dv hi)) code_null))
              (=> (bvuge code i64_4)
                  (eq_3vl_b (in_bs0 code m) code_null
                            false code_null)))))))
(check-sat)
(pop)

; Dict-entry NULL safety: if a dict entry is NULL, its mask bit MUST be 0,
; ensuring WHERE-filter acceptance is_true(...) is preserved exactly.
(push)
(assert (bvule dict_len i64_64))
(assert entry_null)
(assert (bvult code dict_len))
(assert (= (bvand (bvlshr pvec code) i64_one) i64_zero)) ; NULL entry cleared in mask
(assert (let ((mask (bvand (len_mask dict_len) pvec)))
          (not (= (is_true (in_bs0 code mask) code_null)
                  (is_true false (or code_null entry_null))))))
(check-sat)
(pop)

; Counterexample sanity check: when dict[code] is SQL NULL (entry_null = true)
; and code is non-NULL, NOT(in_bs0(code, mask)) yields non-null TRUE (because
; its bit was cleared to 0), which is NOT 3VL-equal to NOT(pred(NULL)) = NULL.
; Therefore dict-to-bitset lowering with a NULL dict entry requires either
; WHERE-position (is_true) or explicit NULL-bit preservation.
(push)
(assert (not code_null))
(assert entry_null)
(assert (bvult code dict_len))
(assert (bvule dict_len i64_64))
(assert (= (bvand (bvlshr pvec code) i64_one) i64_zero))
(assert (let ((mask (bvand (len_mask dict_len) pvec)))
          (eq_3vl_b (not (in_bs0 code mask)) code_null
                    false (or code_null entry_null))))
(check-sat)
(pop)
