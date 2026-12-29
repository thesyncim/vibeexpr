; Machine-checked SMT-LIB 2.6 proofs for vibeexpr Wave C ByteSlice MSB-first
; encoding and early-exit range evaluation (wave_c_types.go):
;   - Order-preserving int64 ^ (1<<63) bijection:
;       a <s b  <=>  (a ^ sign) <u (b ^ sign)
;       a <=s b <=>  (a ^ sign) <=u (b ^ sign)
;   - MSB-first 8-byte plane decomposition and round-trip reconstruction
;     (both signed and unsigned)
;   - Inclusive bound normalization (!loIncl -> lo+1, !hiIncl -> hi-1)
;   - Early-exit block state machine (eqLo, eqHi, hit) soundness:
;     breaking when (eqLo | eqHi) == 0 produces zero false positives and zero
;     false negatives regardless of lower byte planes
;   - Full 8-plane equivalence to (lo <=u u && u <=u hi)

(set-logic QF_BV)

(define-fun sign_bit () (_ BitVec 64) #x8000000000000000)
(define-fun u64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun u64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun u64_max  () (_ BitVec 64) #xffffffffffffffff)
(define-fun i64_min  () (_ BitVec 64) #x8000000000000000)
(define-fun i64_max  () (_ BitVec 64) #x7fffffffffffffff)

(define-fun flip ((x (_ BitVec 64))) (_ BitVec 64)
  (bvxor x sign_bit))

; Plane extraction matching EncodeByteSlice{Int64,Uint64}: Planes[p] = byte(u >> (p*8)).
(define-fun plane_byte ((u (_ BitVec 64)) (p (_ BitVec 4))) (_ BitVec 8)
  (ite (= p #x0) ((_ extract 7 0) u)
  (ite (= p #x1) ((_ extract 15 8) u)
  (ite (= p #x2) ((_ extract 23 16) u)
  (ite (= p #x3) ((_ extract 31 24) u)
  (ite (= p #x4) ((_ extract 39 32) u)
  (ite (= p #x5) ((_ extract 47 40) u)
  (ite (= p #x6) ((_ extract 55 48) u)
                 ((_ extract 63 56) u)))))))))

; Reconstruction matching ByteSliceCol.DecodeRow (unsigned).
(define-fun decode_planes ((p7 (_ BitVec 8)) (p6 (_ BitVec 8))
                           (p5 (_ BitVec 8)) (p4 (_ BitVec 8))
                           (p3 (_ BitVec 8)) (p2 (_ BitVec 8))
                           (p1 (_ BitVec 8)) (p0 (_ BitVec 8))) (_ BitVec 64)
  (bvor
    (bvshl ((_ zero_extend 56) p7) #x0000000000000038)
    (bvor (bvshl ((_ zero_extend 56) p6) #x0000000000000030)
    (bvor (bvshl ((_ zero_extend 56) p5) #x0000000000000028)
    (bvor (bvshl ((_ zero_extend 56) p4) #x0000000000000020)
    (bvor (bvshl ((_ zero_extend 56) p3) #x0000000000000018)
    (bvor (bvshl ((_ zero_extend 56) p2) #x0000000000000010)
    (bvor (bvshl ((_ zero_extend 56) p1) #x0000000000000008)
          ((_ zero_extend 56) p0)))))))))

; Exact single-plane state transition matching EvalByteSliceRange (wave_c_types.go).
; Returns next eqLo, eqHi, hit encoded via helper functions.
(define-fun active_step ((eqLo Bool) (eqHi Bool)) Bool (or eqLo eqHi))

(define-fun next_eqLo ((eqLo Bool) (eqHi Bool) (b (_ BitVec 8)) (lb (_ BitVec 8)) (hb (_ BitVec 8))) Bool
  (ite (not (active_step eqLo eqHi)) eqLo
  (ite (and eqLo (bvult b lb)) false
  (ite (and eqHi (bvugt b hb)) false
       (and eqLo (= b lb))))))

(define-fun next_eqHi ((eqLo Bool) (eqHi Bool) (b (_ BitVec 8)) (lb (_ BitVec 8)) (hb (_ BitVec 8))) Bool
  (ite (not (active_step eqLo eqHi)) eqHi
  (ite (and eqLo (bvult b lb)) false
  (ite (and eqHi (bvugt b hb)) false
       (and eqHi (= b hb))))))

(define-fun next_hit ((eqLo Bool) (eqHi Bool) (hit Bool) (b (_ BitVec 8)) (lb (_ BitVec 8)) (hb (_ BitVec 8))) Bool
  (ite (not (active_step eqLo eqHi)) hit
  (ite (and eqLo (bvult b lb)) hit
  (ite (and eqHi (bvugt b hb)) hit
       (or hit (and (or (not eqLo) (bvugt b lb))
                    (or (not eqHi) (bvult b hb))))))))

(declare-const a    (_ BitVec 64))
(declare-const b    (_ BitVec 64))
(declare-const u    (_ BitVec 64))
(declare-const lo   (_ BitVec 64))
(declare-const hi   (_ BitVec 64))
(declare-const eqLo Bool)
(declare-const eqHi Bool)
(declare-const hit  Bool)
(declare-const by   (_ BitVec 8))
(declare-const lb   (_ BitVec 8))
(declare-const hb   (_ BitVec 8))

; ---------------------------------------------------------------------------
; 1. Order-preserving int64 ^ (1<<63) bijection
; ---------------------------------------------------------------------------

; Involution and injectivity (bijection).
(push)
(assert (not (and
  (= (flip (flip a)) a)
  (= (= (flip a) (flip b)) (= a b)))))
(check-sat)
(pop)

; Strict signed order preservation: a <s b <=> flip(a) <u flip(b).
(push)
(assert (not (= (bvslt a b) (bvult (flip a) (flip b)))))
(check-sat)
(pop)

; Non-strict signed order and range preservation.
(push)
(assert (not (and
  (= (bvsle a b) (bvule (flip a) (flip b)))
  (= (and (bvsle lo u) (bvsle u hi))
     (and (bvule (flip lo) (flip u)) (bvule (flip u) (flip hi)))))))
(check-sat)
(pop)

; Boundary values map strictly monotonically: INT64_MIN -> 0, 0 -> 1<<63, INT64_MAX -> UINT64_MAX.
(push)
(assert (not (and
  (= (flip i64_min) u64_zero)
  (= (flip u64_zero) sign_bit)
  (= (flip i64_max) u64_max))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. MSB-first 8-plane decomposition round-trip (unsigned and signed)
; ---------------------------------------------------------------------------

(push)
(assert (not (and
  (= (decode_planes
       (plane_byte u #x7) (plane_byte u #x6) (plane_byte u #x5) (plane_byte u #x4)
       (plane_byte u #x3) (plane_byte u #x2) (plane_byte u #x1) (plane_byte u #x0))
     u)
  (= (flip (decode_planes
       (plane_byte (flip a) #x7) (plane_byte (flip a) #x6) (plane_byte (flip a) #x5) (plane_byte (flip a) #x4)
       (plane_byte (flip a) #x3) (plane_byte (flip a) #x2) (plane_byte (flip a) #x1) (plane_byte (flip a) #x0)))
     a))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. Inclusive bound normalization (strict bounds -> inclusive bounds)
; ---------------------------------------------------------------------------

; When lo < UINT64_MAX, (lo <u u) <=> (lo+1 <=u u).
(push)
(assert (bvult lo u64_max))
(assert (not (= (bvult lo u) (bvule (bvadd lo u64_one) u))))
(check-sat)
(pop)

; When hi > 0, (u <u hi) <=> (u <=u hi-1).
(push)
(assert (bvugt hi u64_zero))
(assert (not (= (bvult u hi) (bvule u (bvsub hi u64_one)))))
(check-sat)
(pop)

; Degenerate strict bounds yield empty set (no false positives).
(push)
(assert (or (bvult u64_max u) (= lo u64_max)))
(assert (bvult lo u))
(check-sat)
(pop)

(push)
(assert (= hi u64_zero))
(assert (bvult u hi))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 4. Early-exit state stability (decided rows stay decided forever)
; ---------------------------------------------------------------------------

; Once neither eqLo nor eqHi holds, no subsequent byte plane can change hit,
; eqLo, or eqHi — so breaking when (eqLo | eqHi) == 0 is exact.
(push)
(assert (not eqLo))
(assert (not eqHi))
(assert (not (and
  (= (next_eqLo eqLo eqHi by lb hb) false)
  (= (next_eqHi eqLo eqHi by lb hb) false)
  (= (next_hit eqLo eqHi hit by lb hb) hit))))
(check-sat)
(pop)

; Reachable invariant: hit == true implies eqLo == false && eqHi == false
; (a strictly in-range row is never also equal to a bound).
(push)
(assert (=> hit (and (not eqLo) (not eqHi))))
(assert (let ((nl (next_eqLo eqLo eqHi by lb hb))
              (nh (next_eqHi eqLo eqHi by lb hb))
              (ht (next_hit eqLo eqHi hit by lb hb)))
          (and ht (or nl nh))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 5. End-to-end 8-plane EvalByteSliceRange equivalence (no FP, no FN)
; ---------------------------------------------------------------------------

(push)
(assert (bvule lo hi))
(define-fun eL7 () Bool true)
(define-fun eH7 () Bool true)
(define-fun ht7 () Bool false)

(define-fun eL6 () Bool (next_eqLo eL7 eH7 (plane_byte u #x7) (plane_byte lo #x7) (plane_byte hi #x7)))
(define-fun eH6 () Bool (next_eqHi eL7 eH7 (plane_byte u #x7) (plane_byte lo #x7) (plane_byte hi #x7)))
(define-fun ht6 () Bool (next_hit  eL7 eH7 ht7 (plane_byte u #x7) (plane_byte lo #x7) (plane_byte hi #x7)))

(define-fun eL5 () Bool (next_eqLo eL6 eH6 (plane_byte u #x6) (plane_byte lo #x6) (plane_byte hi #x6)))
(define-fun eH5 () Bool (next_eqHi eL6 eH6 (plane_byte u #x6) (plane_byte lo #x6) (plane_byte hi #x6)))
(define-fun ht5 () Bool (next_hit  eL6 eH6 ht6 (plane_byte u #x6) (plane_byte lo #x6) (plane_byte hi #x6)))

(define-fun eL4 () Bool (next_eqLo eL5 eH5 (plane_byte u #x5) (plane_byte lo #x5) (plane_byte hi #x5)))
(define-fun eH4 () Bool (next_eqHi eL5 eH5 (plane_byte u #x5) (plane_byte lo #x5) (plane_byte hi #x5)))
(define-fun ht4 () Bool (next_hit  eL5 eH5 ht5 (plane_byte u #x5) (plane_byte lo #x5) (plane_byte hi #x5)))

(define-fun eL3 () Bool (next_eqLo eL4 eH4 (plane_byte u #x4) (plane_byte lo #x4) (plane_byte hi #x4)))
(define-fun eH3 () Bool (next_eqHi eL4 eH4 (plane_byte u #x4) (plane_byte lo #x4) (plane_byte hi #x4)))
(define-fun ht3 () Bool (next_hit  eL4 eH4 ht4 (plane_byte u #x4) (plane_byte lo #x4) (plane_byte hi #x4)))

(define-fun eL2 () Bool (next_eqLo eL3 eH3 (plane_byte u #x3) (plane_byte lo #x3) (plane_byte hi #x3)))
(define-fun eH2 () Bool (next_eqHi eL3 eH3 (plane_byte u #x3) (plane_byte lo #x3) (plane_byte hi #x3)))
(define-fun ht2 () Bool (next_hit  eL3 eH3 ht3 (plane_byte u #x3) (plane_byte lo #x3) (plane_byte hi #x3)))

(define-fun eL1 () Bool (next_eqLo eL2 eH2 (plane_byte u #x2) (plane_byte lo #x2) (plane_byte hi #x2)))
(define-fun eH1 () Bool (next_eqHi eL2 eH2 (plane_byte u #x2) (plane_byte lo #x2) (plane_byte hi #x2)))
(define-fun ht1 () Bool (next_hit  eL2 eH2 ht2 (plane_byte u #x2) (plane_byte lo #x2) (plane_byte hi #x2)))

(define-fun eL0 () Bool (next_eqLo eL1 eH1 (plane_byte u #x1) (plane_byte lo #x1) (plane_byte hi #x1)))
(define-fun eH0 () Bool (next_eqHi eL1 eH1 (plane_byte u #x1) (plane_byte lo #x1) (plane_byte hi #x1)))
(define-fun ht0 () Bool (next_hit  eL1 eH1 ht1 (plane_byte u #x1) (plane_byte lo #x1) (plane_byte hi #x1)))

(define-fun eLf () Bool (next_eqLo eL0 eH0 (plane_byte u #x0) (plane_byte lo #x0) (plane_byte hi #x0)))
(define-fun eHf () Bool (next_eqHi eL0 eH0 (plane_byte u #x0) (plane_byte lo #x0) (plane_byte hi #x0)))
(define-fun htf () Bool (next_hit  eL0 eH0 ht0 (plane_byte u #x0) (plane_byte lo #x0) (plane_byte hi #x0)))

(define-fun final_match () Bool (or htf eLf eHf))
(assert (not (= final_match (and (bvule lo u) (bvule u hi)))))
(check-sat)
(pop)
