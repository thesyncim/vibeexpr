; Machine-checked SMT-LIB 2.6 proofs for vibeexpr hash-probe opcodes
; (OpHashProbeExists, OpHashProbeI64, evalHashProbe, BuildHashProbeTable)
; from ir.go and interp.go:
;   - SQL 3VL semantics for NULL input key, missing key, and ProbeCap == 0
;   - Equivalence OpHashProbeExists(k) == (OpHashProbeI64(k) IS NOT NULL) when k non-NULL
;   - Counterexample sanity check when k IS NULL
;   - Power-of-2 index masking & linear-probing wraparound (general + k in 0..16)
;   - Occupancy bitset word/bit addressing, reconstruction, bounds, and isolation

(set-logic QF_BV)

(define-fun i64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun i64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun i64_six  () (_ BitVec 64) #x0000000000000006)
(define-fun i64_63   () (_ BitVec 64) #x000000000000003f)
(define-fun i64_64   () (_ BitVec 64) #x0000000000000040)
(define-fun i64_max  () (_ BitVec 64) #x7fffffffffffffff)

(define-fun eq_3vl_b ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

(define-fun eq_3vl_i ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

; Abstract model of OpHashProbeExists and OpHashProbeI64 matching interp.go
(define-fun probe_exists_v ((key_null Bool) (cap (_ BitVec 64)) (ok Bool)) Bool
  (ite key_null false (ite (= cap i64_zero) false ok)))

(define-fun probe_exists_n ((key_null Bool) (cap (_ BitVec 64)) (ok Bool)) Bool
  key_null)

(define-fun probe_i64_v ((key_null Bool) (cap (_ BitVec 64)) (ok Bool) (payload (_ BitVec 64))) (_ BitVec 64)
  (ite (or key_null (= cap i64_zero) (not ok)) i64_zero payload))

(define-fun probe_i64_n ((key_null Bool) (cap (_ BitVec 64)) (ok Bool) (payload (_ BitVec 64))) Bool
  (or key_null (= cap i64_zero) (not ok)))

; Non-zero power-of-2 predicate
(define-fun is_pow2 ((c (_ BitVec 64))) Bool
  (and (not (= c i64_zero))
       (= (bvand c (bvsub c i64_one)) i64_zero)))

; Power-of-2 slot mask property helper (no division — instant for symbolic cap)
(define-fun pow2_mask_bounds_ok ((c (_ BitVec 64)) (h (_ BitVec 64))) Bool
  (let ((mask (bvsub c i64_one)))
    (let ((slot (bvand h mask)))
      (let ((next (bvand (bvadd slot i64_one) mask)))
        (and (bvult slot c)
             (bvult next c)
             (= next (ite (= (bvadd slot i64_one) c) i64_zero (bvadd slot i64_one))))))))

; Power-of-2 slot mask property helper with exact bvurem equivalence (for constant 2^k)
(define-fun pow2_mask_ok ((c (_ BitVec 64)) (h (_ BitVec 64))) Bool
  (let ((mask (bvsub c i64_one)))
    (let ((slot (bvand h mask)))
      (let ((next (bvand (bvadd slot i64_one) mask)))
        (and (bvult slot c)
             (= slot (bvurem h c))
             (bvult next c)
             (= next (bvurem (bvadd slot i64_one) c))
             (= next (ite (= (bvadd slot i64_one) c) i64_zero (bvadd slot i64_one))))))))

(declare-const key_null Bool)
(declare-const ok       Bool)
(declare-const cap      (_ BitVec 64))
(declare-const payload  (_ BitVec 64))
(declare-const hash     (_ BitVec 64))
(declare-const slot     (_ BitVec 64))
(declare-const slot2    (_ BitVec 64))
(declare-const occ      (_ BitVec 64))

; ---------------------------------------------------------------------------
; 1. SQL 3VL semantics for OpHashProbeExists and OpHashProbeI64
; ---------------------------------------------------------------------------

; NULL input key ALWAYS yields NULL for OpHashProbeExists (regardless of cap/ok)
(push)
(assert key_null)
(assert (not (probe_exists_n key_null cap ok)))
(check-sat)
(pop)

; NULL input key ALWAYS yields NULL for OpHashProbeI64 (regardless of cap/ok/payload)
(push)
(assert key_null)
(assert (not (and (probe_i64_n key_null cap ok payload)
                  (= (probe_i64_v key_null cap ok payload) i64_zero))))
(check-sat)
(pop)

; Missing key (not ok) in OpHashProbeI64 ALWAYS yields NULL
(push)
(assert (not ok))
(assert (not (eq_3vl_i (probe_i64_v key_null cap ok payload)
                       (probe_i64_n key_null cap ok payload)
                       i64_zero true)))
(check-sat)
(pop)

; Missing key (not ok) in OpHashProbeExists with non-NULL key yields FALSE (non-NULL)
(push)
(assert (not key_null))
(assert (not ok))
(assert (not (eq_3vl_b (probe_exists_v key_null cap ok)
                       (probe_exists_n key_null cap ok)
                       false false)))
(check-sat)
(pop)

; ProbeCap == 0 never wraps/divides-by-zero: yields FALSE (non-NULL) for Exists
; and NULL for I64 when input key is non-NULL; NULL for both when key is NULL.
(push)
(assert (= cap i64_zero))
(assert (not (and (=> (not key_null)
                      (and (eq_3vl_b (probe_exists_v key_null cap ok)
                                     (probe_exists_n key_null cap ok)
                                     false false)
                           (eq_3vl_i (probe_i64_v key_null cap ok payload)
                                     (probe_i64_n key_null cap ok payload)
                                     i64_zero true)))
                  (=> key_null
                      (and (probe_exists_n key_null cap ok)
                           (probe_i64_n key_null cap ok payload))))))
(check-sat)
(pop)

; OpHashProbeExists(k) == (OpHashProbeI64(k) IS NOT NULL) whenever k is non-NULL
(push)
(assert (not key_null))
(assert (not (eq_3vl_b (probe_exists_v key_null cap ok)
                       (probe_exists_n key_null cap ok)
                       (not (probe_i64_n key_null cap ok payload))
                       false)))
(check-sat)
(pop)

; Counterexample sanity check: when input key k IS NULL, OpHashProbeExists(k)
; is NULL while (OpHashProbeI64(k) IS NOT NULL) is non-null FALSE (NOT 3VL-equal).
(push)
(assert key_null)
(assert (eq_3vl_b (probe_exists_v key_null cap ok)
                  (probe_exists_n key_null cap ok)
                  (not (probe_i64_n key_null cap ok payload))
                  false))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. Power-of-2 index masking and linear-probing wraparound
; ---------------------------------------------------------------------------

; General theorem for any non-zero power-of-2 capacity in 64-bit domain
(push)
(assert (is_pow2 cap))
(assert (not (pow2_mask_bounds_ok cap hash)))
(check-sat)
(pop)

; Explicit verification for cap = 2^k, k in {0..8}
(push)
(assert (not (and
  (pow2_mask_ok #x0000000000000001 hash)
  (pow2_mask_ok #x0000000000000002 hash)
  (pow2_mask_ok #x0000000000000004 hash)
  (pow2_mask_ok #x0000000000000008 hash)
  (pow2_mask_ok #x0000000000000010 hash)
  (pow2_mask_ok #x0000000000000020 hash)
  (pow2_mask_ok #x0000000000000040 hash)
  (pow2_mask_ok #x0000000000000080 hash)
  (pow2_mask_ok #x0000000000000100 hash))))
(check-sat)
(pop)

; Explicit verification for cap = 2^k, k in {9..16}
(push)
(assert (not (and
  (pow2_mask_ok #x0000000000000200 hash)
  (pow2_mask_ok #x0000000000000400 hash)
  (pow2_mask_ok #x0000000000000800 hash)
  (pow2_mask_ok #x0000000000001000 hash)
  (pow2_mask_ok #x0000000000002000 hash)
  (pow2_mask_ok #x0000000000004000 hash)
  (pow2_mask_ok #x0000000000008000 hash)
  (pow2_mask_ok #x0000000000010000 hash))))
(check-sat)
(pop)

; Full-cycle wraparound: advancing by cap steps returns to original slot
(push)
(assert (is_pow2 cap))
(assert (bvult slot cap))
(assert (not (= (bvand (bvadd slot cap) (bvsub cap i64_one)) slot)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. Occupancy bitset addressing (word = slot >> 6, bit = slot & 63)
; ---------------------------------------------------------------------------

; Reconstruction identity: (word << 6) | bit == slot, and bit < 64
(push)
(assert (bvult slot cap))
(assert (not (let ((word (bvlshr slot i64_six))
                   (bit  (bvand slot i64_63)))
               (and (bvult bit i64_64)
                    (= (bvor (bvshl word i64_six) bit) slot)))))
(check-sat)
(pop)

; Word bounds: for 1 <= cap <= 2^16 (and in fact any cap <= INT64_MAX),
; slot < cap implies word < ((cap + 63) >> 6).
(push)
(assert (bvugt cap i64_zero))
(assert (bvule cap i64_max))
(assert (bvult slot cap))
(assert (not (bvult (bvlshr slot i64_six)
                    (bvlshr (bvadd cap i64_63) i64_six))))
(check-sat)
(pop)

; Setting bit (1 << bit) marks slot occupied in occupancy word
(push)
(assert (bvult slot cap))
(assert (not (let ((bit  (bvand slot i64_63)))
               (let ((mask (bvshl i64_one bit)))
                 (and (not (= mask i64_zero))
                      (not (= (bvand (bvor occ mask) mask) i64_zero))
                      (= (bvand (bvlshr (bvor occ mask) bit) i64_one) i64_one))))))
(check-sat)
(pop)

; Distinct slots within the same occupancy word map to disjoint bit masks
(push)
(assert (not (= slot slot2)))
(assert (= (bvlshr slot i64_six) (bvlshr slot2 i64_six)))
(assert (not (= (bvand (bvshl i64_one (bvand slot i64_63))
                       (bvshl i64_one (bvand slot2 i64_63)))
                i64_zero)))
(check-sat)
(pop)

; Boundary word-count tightness: needOcc = (cap + 63) >> 6 has
; needOcc * 64 >= cap and (needOcc - 1) * 64 < cap for 1 <= cap <= 2^16
(push)
(assert (bvugt cap i64_zero))
(assert (bvule cap #x0000000000010000))
(assert (not (let ((need (bvlshr (bvadd cap i64_63) i64_six)))
               (and (bvuge need i64_one)
                    (bvuge (bvshl need i64_six) cap)
                    (bvult (bvshl (bvsub need i64_one) i64_six) cap)))))
(check-sat)
(pop)
