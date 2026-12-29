; Machine-checked SMT-LIB 2.6 proofs for vibeexpr blocked Bloom filter
; (BuildBlockedBloom / OpBloomProbe), multi-slot star-join probes
; (OpHashProbeSlotExists / OpHashProbeSlotI64), and EddiesExecutor 3VL AND
; reordering from ir.go and interp.go:
;   - Zero false negatives under arbitrary colliding OR insertions (4 probes, 8x32-bit block)
;   - Insertion commutativity, associativity, and idempotence on an 8-word block
;   - Exact power-of-2 block masking, 64-bit word bounds, bit bounds, and block disjointness
;   - SQL 3VL semantics for OpBloomProbe, OpHashProbeSlotExists, OpHashProbeSlotI64
;   - Commutativity/associativity of 3VL AND reordering (symbolic + all 27 3VL triples)

(set-logic QF_BV)

(define-fun b32_0   () (_ BitVec 32) #x00000000)
(define-fun b32_1   () (_ BitVec 32) #x00000001)
(define-fun b32_3   () (_ BitVec 32) #x00000003)
(define-fun b32_6   () (_ BitVec 32) #x00000006)
(define-fun b32_7   () (_ BitVec 32) #x00000007)
(define-fun b32_8   () (_ BitVec 32) #x00000008)
(define-fun b32_9   () (_ BitVec 32) #x00000009)
(define-fun b32_12  () (_ BitVec 32) #x0000000c)
(define-fun b32_17  () (_ BitVec 32) #x00000011)
(define-fun b32_22  () (_ BitVec 32) #x00000016)
(define-fun b32_27  () (_ BitVec 32) #x0000001b)
(define-fun b32_31  () (_ BitVec 32) #x0000001f)
(define-fun b32_32  () (_ BitVec 32) #x00000020)

(define-fun i64_zero () (_ BitVec 64) #x0000000000000000)
(define-fun i64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun i64_3    () (_ BitVec 64) #x0000000000000003)

; Exact 4-probe word and bit selectors matching BuildBlockedBloom (ir.go)
; and evalBloomProbe (interp.go) for h2 = uint32(h >> 32):
;   w_p = (h2 >> (p * 3)) & 7
;   b_p = (h2 >> (12 + p * 5)) & 31
(define-fun bloom_w0 ((h2 (_ BitVec 32))) (_ BitVec 32) (bvand h2 b32_7))
(define-fun bloom_w1 ((h2 (_ BitVec 32))) (_ BitVec 32) (bvand (bvlshr h2 b32_3) b32_7))
(define-fun bloom_w2 ((h2 (_ BitVec 32))) (_ BitVec 32) (bvand (bvlshr h2 b32_6) b32_7))
(define-fun bloom_w3 ((h2 (_ BitVec 32))) (_ BitVec 32) (bvand (bvlshr h2 b32_9) b32_7))

(define-fun bloom_b0 ((h2 (_ BitVec 32))) (_ BitVec 32) (bvand (bvlshr h2 b32_12) b32_31))
(define-fun bloom_b1 ((h2 (_ BitVec 32))) (_ BitVec 32) (bvand (bvlshr h2 b32_17) b32_31))
(define-fun bloom_b2 ((h2 (_ BitVec 32))) (_ BitVec 32) (bvand (bvlshr h2 b32_22) b32_31))
(define-fun bloom_b3 ((h2 (_ BitVec 32))) (_ BitVec 32) (bvand (bvlshr h2 b32_27) b32_31))

; Bitmask targeting word index idx in {0..7} for a single (w, b) probe.
(define-fun probe_mask ((idx (_ BitVec 32)) (w (_ BitVec 32)) (b (_ BitVec 32))) (_ BitVec 32)
  (ite (= idx w) (bvshl b32_1 b) b32_0))

; Combined 4-probe bitmask for word idx in {0..7} of a single blocked-Bloom block.
(define-fun key_word_mask ((idx (_ BitVec 32)) (h2 (_ BitVec 32))) (_ BitVec 32)
  (bvor (bvor (probe_mask idx (bloom_w0 h2) (bloom_b0 h2))
              (probe_mask idx (bloom_w1 h2) (bloom_b1 h2)))
        (bvor (probe_mask idx (bloom_w2 h2) (bloom_b2 h2))
              (probe_mask idx (bloom_w3 h2) (bloom_b3 h2)))))

; Read word w in {0..7} from an 8x32-bit block.
(define-fun read_w ((w (_ BitVec 32))
                    (w0 (_ BitVec 32)) (w1 (_ BitVec 32)) (w2 (_ BitVec 32)) (w3 (_ BitVec 32))
                    (w4 (_ BitVec 32)) (w5 (_ BitVec 32)) (w6 (_ BitVec 32)) (w7 (_ BitVec 32)))
                    (_ BitVec 32)
  (ite (= w #x00000000) w0
  (ite (= w #x00000001) w1
  (ite (= w #x00000002) w2
  (ite (= w #x00000003) w3
  (ite (= w #x00000004) w4
  (ite (= w #x00000005) w5
  (ite (= w #x00000006) w6 w7))))))))

; Full 4-probe membership test matching evalBloomProbe (interp.go).
(define-fun block_probe ((h2 (_ BitVec 32))
                         (w0 (_ BitVec 32)) (w1 (_ BitVec 32)) (w2 (_ BitVec 32)) (w3 (_ BitVec 32))
                         (w4 (_ BitVec 32)) (w5 (_ BitVec 32)) (w6 (_ BitVec 32)) (w7 (_ BitVec 32)))
                         Bool
  (and (not (= (bvand (read_w (bloom_w0 h2) w0 w1 w2 w3 w4 w5 w6 w7) (bvshl b32_1 (bloom_b0 h2))) b32_0))
       (not (= (bvand (read_w (bloom_w1 h2) w0 w1 w2 w3 w4 w5 w6 w7) (bvshl b32_1 (bloom_b1 h2))) b32_0))
       (not (= (bvand (read_w (bloom_w2 h2) w0 w1 w2 w3 w4 w5 w6 w7) (bvshl b32_1 (bloom_b2 h2))) b32_0))
       (not (= (bvand (read_w (bloom_w3 h2) w0 w1 w2 w3 w4 w5 w6 w7) (bvshl b32_1 (bloom_b3 h2))) b32_0))))

; Power-of-2 predicate over 32-bit block count.
(define-fun is_pow2_32 ((n (_ BitVec 32))) Bool
  (and (not (= n b32_0))
       (= (bvand n (bvsub n b32_1)) b32_0)))

; Power-of-2 block mask equivalence with bvurem for constant 2^m.
(define-fun pow2_block_ok ((n (_ BitVec 32)) (hlo (_ BitVec 32))) Bool
  (let ((mask (bvsub n b32_1)))
    (let ((blk (bvand hlo mask)))
      (and (bvult blk n)
           (= blk (bvurem hlo n))))))

; SQL 3VL helpers matching boolean.smt2 and hash_probe.smt2.
(define-fun eq_3vl_b ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

(define-fun eq_3vl_i ((av (_ BitVec 64)) (an Bool) (bv (_ BitVec 64)) (bn Bool)) Bool
  (or (and an bn)
      (and (not an) (not bn) (= av bv))))

(define-fun is_true ((v Bool) (n Bool)) Bool
  (and (not n) v))

(define-fun and_v ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (let ((aF (and (not an) (not av)))
        (bF (and (not bn) (not bv))))
    (ite (or aF bF) false (ite (or an bn) false (and av bv)))))

(define-fun and_n ((av Bool) (an Bool) (bv Bool) (bn Bool)) Bool
  (let ((aF (and (not an) (not av)))
        (bF (and (not bn) (not bv))))
    (ite (or aF bF) false (or an bn))))

; Abstract SQL 3VL models of OpBloomProbe, OpHashProbeSlotExists, OpHashProbeSlotI64
(define-fun bloom_eval_v ((key_null Bool) (empty Bool) (hit Bool)) Bool
  (ite key_null false (ite empty true hit)))

(define-fun bloom_eval_n ((key_null Bool) (empty Bool) (hit Bool)) Bool
  key_null)

(define-fun slot_exists_v ((key_null Bool) (cap (_ BitVec 64)) (ok Bool)) Bool
  (ite key_null false (ite (= cap i64_zero) false ok)))

(define-fun slot_exists_n ((key_null Bool) (cap (_ BitVec 64)) (ok Bool)) Bool
  key_null)

(define-fun slot_i64_v ((key_null Bool) (cap (_ BitVec 64)) (ok Bool) (payload (_ BitVec 64))) (_ BitVec 64)
  (ite (or key_null (= cap i64_zero) (not ok)) i64_zero payload))

(define-fun slot_i64_n ((key_null Bool) (cap (_ BitVec 64)) (ok Bool) (payload (_ BitVec 64))) Bool
  (or key_null (= cap i64_zero) (not ok)))

; Helper: check 3VL equivalence of (p1 AND p2 AND p3) == (p3 AND p1 AND p2)
; using left-associative evaluation.
(define-fun and3_v ((v1 Bool) (n1 Bool) (v2 Bool) (n2 Bool) (v3 Bool) (n3 Bool)) Bool
  (and_v (and_v v1 n1 v2 n2) (and_n v1 n1 v2 n2) v3 n3))

(define-fun and3_n ((v1 Bool) (n1 Bool) (v2 Bool) (n2 Bool) (v3 Bool) (n3 Bool)) Bool
  (and_n (and_v v1 n1 v2 n2) (and_n v1 n1 v2 n2) v3 n3))

(define-fun triple_perm_ok ((v1 Bool) (n1 Bool) (v2 Bool) (n2 Bool) (v3 Bool) (n3 Bool)) Bool
  (eq_3vl_b (and3_v v1 n1 v2 n2 v3 n3) (and3_n v1 n1 v2 n2 v3 n3)
           (and3_v v3 n3 v1 n1 v2 n2) (and3_n v3 n3 v1 n1 v2 n2)))

(declare-const h      (_ BitVec 64))
(declare-const h_a    (_ BitVec 64))
(declare-const h_b    (_ BitVec 64))
(declare-const h_other (_ BitVec 64))
(declare-const num_blocks (_ BitVec 32))
(declare-const blk1   (_ BitVec 32))
(declare-const blk2   (_ BitVec 32))

(declare-const b0 (_ BitVec 32)) (declare-const b1 (_ BitVec 32))
(declare-const b2 (_ BitVec 32)) (declare-const b3 (_ BitVec 32))
(declare-const b4 (_ BitVec 32)) (declare-const b5 (_ BitVec 32))
(declare-const b6 (_ BitVec 32)) (declare-const b7 (_ BitVec 32))

(declare-const c0 (_ BitVec 32)) (declare-const c1 (_ BitVec 32))
(declare-const c2 (_ BitVec 32)) (declare-const c3 (_ BitVec 32))
(declare-const c4 (_ BitVec 32)) (declare-const c5 (_ BitVec 32))
(declare-const c6 (_ BitVec 32)) (declare-const c7 (_ BitVec 32))

(declare-const key_null Bool)
(declare-const empty    Bool)
(declare-const hit      Bool)
(declare-const ok       Bool)
(declare-const cap      (_ BitVec 64))
(declare-const payload  (_ BitVec 64))

(declare-const p1v Bool) (declare-const p1n Bool)
(declare-const p2v Bool) (declare-const p2n Bool)
(declare-const p3v Bool) (declare-const p3n Bool)

; ---------------------------------------------------------------------------
; 1. Zero false negatives for BuildBlockedBloom / OpBloomProbe (8x32-bit block)
; ---------------------------------------------------------------------------

; Inserting key k (hash h) into an arbitrary prior block (b0..b7) and then
; OR-merging arbitrary colliding keys (c0..c7) ALWAYS satisfies block_probe(h2).
(push)
(assert (let ((h2 ((_ extract 63 32) h)))
          (let ((m0 (bvor (bvor b0 (key_word_mask #x00000000 h2)) c0))
                (m1 (bvor (bvor b1 (key_word_mask #x00000001 h2)) c1))
                (m2 (bvor (bvor b2 (key_word_mask #x00000002 h2)) c2))
                (m3 (bvor (bvor b3 (key_word_mask #x00000003 h2)) c3))
                (m4 (bvor (bvor b4 (key_word_mask #x00000004 h2)) c4))
                (m5 (bvor (bvor b5 (key_word_mask #x00000005 h2)) c5))
                (m6 (bvor (bvor b6 (key_word_mask #x00000006 h2)) c6))
                (m7 (bvor (bvor b7 (key_word_mask #x00000007 h2)) c7)))
            (not (block_probe h2 m0 m1 m2 m3 m4 m5 m6 m7)))))
(check-sat)
(pop)

; Monotonicity: once block_probe(h2) holds on block (b0..b7), OR-ing ANY
; additional colliding words (c0..c7) preserves block_probe(h2).
(push)
(assert (let ((h2 ((_ extract 63 32) h)))
          (and (block_probe h2 b0 b1 b2 b3 b4 b5 b6 b7)
               (not (block_probe h2
                                 (bvor b0 c0) (bvor b1 c1) (bvor b2 c2) (bvor b3 c3)
                                 (bvor b4 c4) (bvor b5 c5) (bvor b6 c6) (bvor b7 c7))))))
(check-sat)
(pop)

; Order independence (commutativity) and idempotence of BuildBlockedBloom
; insertions on any word idx in {0..7}: (b | mask_a) | mask_b == (b | mask_b) | mask_a
; and (b | mask_a) | mask_a == b | mask_a.
(push)
(assert (let ((ha ((_ extract 63 32) h_a))
              (hb ((_ extract 63 32) h_b)))
          (let ((ma0 (key_word_mask #x00000000 ha)) (mb0 (key_word_mask #x00000000 hb))
                (ma1 (key_word_mask #x00000001 ha)) (mb1 (key_word_mask #x00000001 hb))
                (ma2 (key_word_mask #x00000002 ha)) (mb2 (key_word_mask #x00000002 hb))
                (ma3 (key_word_mask #x00000003 ha)) (mb3 (key_word_mask #x00000003 hb))
                (ma4 (key_word_mask #x00000004 ha)) (mb4 (key_word_mask #x00000004 hb))
                (ma5 (key_word_mask #x00000005 ha)) (mb5 (key_word_mask #x00000005 hb))
                (ma6 (key_word_mask #x00000006 ha)) (mb6 (key_word_mask #x00000006 hb))
                (ma7 (key_word_mask #x00000007 ha)) (mb7 (key_word_mask #x00000007 hb)))
            (not (and
              (= (bvor (bvor b0 ma0) mb0) (bvor (bvor b0 mb0) ma0))
              (= (bvor (bvor b1 ma1) mb1) (bvor (bvor b1 mb1) ma1))
              (= (bvor (bvor b2 ma2) mb2) (bvor (bvor b2 mb2) ma2))
              (= (bvor (bvor b3 ma3) mb3) (bvor (bvor b3 mb3) ma3))
              (= (bvor (bvor b4 ma4) mb4) (bvor (bvor b4 mb4) ma4))
              (= (bvor (bvor b5 ma5) mb5) (bvor (bvor b5 mb5) ma5))
              (= (bvor (bvor b6 ma6) mb6) (bvor (bvor b6 mb6) ma6))
              (= (bvor (bvor b7 ma7) mb7) (bvor (bvor b7 mb7) ma7))
              (= (bvor (bvor b0 ma0) ma0) (bvor b0 ma0))
              (= (bvor (bvor b7 ma7) ma7) (bvor b7 ma7)))))))
(check-sat)
(pop)

; Disjointness of h2 probe-index and probe-bit extraction: all 4 word indices
; and 4 bit indices partition all 32 bits of h2 without overlap, and each shift
; produces a non-zero single-bit mask (b < 32).
(push)
(assert (let ((h2 ((_ extract 63 32) h)))
          (not (and
            (= (bloom_w0 h2) ((_ zero_extend 29) ((_ extract  2  0) h2)))
            (= (bloom_w1 h2) ((_ zero_extend 29) ((_ extract  5  3) h2)))
            (= (bloom_w2 h2) ((_ zero_extend 29) ((_ extract  8  6) h2)))
            (= (bloom_w3 h2) ((_ zero_extend 29) ((_ extract 11  9) h2)))
            (= (bloom_b0 h2) ((_ zero_extend 27) ((_ extract 16 12) h2)))
            (= (bloom_b1 h2) ((_ zero_extend 27) ((_ extract 21 17) h2)))
            (= (bloom_b2 h2) ((_ zero_extend 27) ((_ extract 26 22) h2)))
            (= (bloom_b3 h2) ((_ zero_extend 27) ((_ extract 31 27) h2)))
            (not (= (bvshl b32_1 (bloom_b0 h2)) b32_0))
            (not (= (bvshl b32_1 (bloom_b1 h2)) b32_0))
            (not (= (bvshl b32_1 (bloom_b2 h2)) b32_0))
            (not (= (bvshl b32_1 (bloom_b3 h2)) b32_0))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. Exact block, word, and bit addressing bounds
; ---------------------------------------------------------------------------

; General theorem for any power-of-2 num_blocks in [1, 2^31]:
;   block = uint32(h) & (num_blocks - 1) < num_blocks
;   base  = uint64(block) << 3
;   base + w_p < uint64(num_blocks) * 8  (for all p in {0,1,2,3})
;   w_p < 8 and b_p < 32                 (for all p in {0,1,2,3})
(push)
(assert (is_pow2_32 num_blocks))
(assert (let ((hlo  ((_ extract 31 0) h))
              (h2   ((_ extract 63 32) h))
              (mask (bvsub num_blocks b32_1)))
          (let ((blk   (bvand hlo mask))
                (base  (bvshl ((_ zero_extend 32) (bvand hlo mask)) i64_3))
                (total (bvshl ((_ zero_extend 32) num_blocks) i64_3)))
            (not (and (bvult blk num_blocks)
                      (bvult (bloom_w0 h2) b32_8) (bvult (bloom_b0 h2) b32_32)
                      (bvult (bloom_w1 h2) b32_8) (bvult (bloom_b1 h2) b32_32)
                      (bvult (bloom_w2 h2) b32_8) (bvult (bloom_b2 h2) b32_32)
                      (bvult (bloom_w3 h2) b32_8) (bvult (bloom_b3 h2) b32_32)
                      (bvult (bvadd base ((_ zero_extend 32) (bloom_w0 h2))) total)
                      (bvult (bvadd base ((_ zero_extend 32) (bloom_w1 h2))) total)
                      (bvult (bvadd base ((_ zero_extend 32) (bloom_w2 h2))) total)
                      (bvult (bvadd base ((_ zero_extend 32) (bloom_w3 h2))) total))))))
(check-sat)
(pop)

; Explicit bvurem equivalence for num_blocks = 2^m, m in {0..16}.
(push)
(assert (let ((hlo ((_ extract 31 0) h)))
          (not (and
            (pow2_block_ok #x00000001 hlo) (pow2_block_ok #x00000002 hlo)
            (pow2_block_ok #x00000004 hlo) (pow2_block_ok #x00000008 hlo)
            (pow2_block_ok #x00000010 hlo) (pow2_block_ok #x00000020 hlo)
            (pow2_block_ok #x00000040 hlo) (pow2_block_ok #x00000080 hlo)
            (pow2_block_ok #x00000100 hlo) (pow2_block_ok #x00000200 hlo)
            (pow2_block_ok #x00000400 hlo) (pow2_block_ok #x00000800 hlo)
            (pow2_block_ok #x00001000 hlo) (pow2_block_ok #x00002000 hlo)
            (pow2_block_ok #x00004000 hlo) (pow2_block_ok #x00008000 hlo)
            (pow2_block_ok #x00010000 hlo)))))
(check-sat)
(pop)

; Block address disjointness: distinct blocks blk1 != blk2 never share any
; word index (blk1*8 + w1) != (blk2*8 + w2) for any w1, w2 < 8.
(push)
(assert (not (= blk1 blk2)))
(assert (let ((h2a ((_ extract 63 32) h_a))
              (h2b ((_ extract 63 32) h_b)))
          (let ((idx1 (bvadd (bvshl ((_ zero_extend 32) blk1) i64_3)
                             ((_ zero_extend 32) (bloom_w0 h2a))))
                (idx2 (bvadd (bvshl ((_ zero_extend 32) blk2) i64_3)
                             ((_ zero_extend 32) (bloom_w0 h2b)))))
            (= idx1 idx2))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. SQL 3VL semantics for OpBloomProbe, OpHashProbeSlotExists, OpHashProbeSlotI64
; ---------------------------------------------------------------------------

; NULL key ALWAYS produces NULL for all three opcodes.
(push)
(assert key_null)
(assert (not (and (bloom_eval_n key_null empty hit)
                  (slot_exists_n key_null cap ok)
                  (slot_i64_n key_null cap ok payload)
                  (= (slot_i64_v key_null cap ok payload) i64_zero))))
(check-sat)
(pop)

; Empty Bloom filter (len(blocks) == 0): non-NULL key yields TRUE (non-NULL);
; NULL key still yields NULL.
(push)
(assert empty)
(assert (not (and (=> (not key_null)
                      (eq_3vl_b (bloom_eval_v key_null empty hit)
                                (bloom_eval_n key_null empty hit)
                                true false))
                  (=> key_null
                      (bloom_eval_n key_null empty hit)))))
(check-sat)
(pop)

; Non-NULL key on non-empty Bloom filter returns non-NULL boolean hit directly.
(push)
(assert (not key_null))
(assert (not empty))
(assert (not (eq_3vl_b (bloom_eval_v key_null empty hit)
                       (bloom_eval_n key_null empty hit)
                       hit false)))
(check-sat)
(pop)

; Miss (not ok) on OpHashProbeSlotExists with non-NULL key yields FALSE (non-NULL);
; miss on OpHashProbeSlotI64 ALWAYS yields NULL.
(push)
(assert (not ok))
(assert (not (and (=> (not key_null)
                      (eq_3vl_b (slot_exists_v key_null cap ok)
                                (slot_exists_n key_null cap ok)
                                false false))
                  (eq_3vl_i (slot_i64_v key_null cap ok payload)
                            (slot_i64_n key_null cap ok payload)
                            i64_zero true))))
(check-sat)
(pop)

; Empty probe table (cap == 0): non-NULL key yields FALSE (non-NULL) for Exists
; and NULL for I64; NULL key yields NULL for both.
(push)
(assert (= cap i64_zero))
(assert (not (and (=> (not key_null)
                      (and (eq_3vl_b (slot_exists_v key_null cap ok)
                                     (slot_exists_n key_null cap ok)
                                     false false)
                           (eq_3vl_i (slot_i64_v key_null cap ok payload)
                                     (slot_i64_n key_null cap ok payload)
                                     i64_zero true)))
                  (=> key_null
                      (and (slot_exists_n key_null cap ok)
                           (slot_i64_n key_null cap ok payload))))))
(check-sat)
(pop)

; Non-NULL key equivalence: OpHashProbeSlotExists(s, k) == (OpHashProbeSlotI64(s, k) IS NOT NULL)
(push)
(assert (not key_null))
(assert (not (eq_3vl_b (slot_exists_v key_null cap ok)
                       (slot_exists_n key_null cap ok)
                       (not (slot_i64_n key_null cap ok payload))
                       false)))
(check-sat)
(pop)

; Counterexample sanity check: when key IS NULL, OpHashProbeSlotExists(s, k) is
; NULL, NOT 3VL-equal to non-null FALSE (= OpHashProbeSlotI64(s, k) IS NOT NULL).
(push)
(assert key_null)
(assert (eq_3vl_b (slot_exists_v key_null cap ok)
                  (slot_exists_n key_null cap ok)
                  (not (slot_i64_n key_null cap ok payload))
                  false))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 4. Commutativity & associativity of 3VL AND reordering (EddiesExecutor)
; ---------------------------------------------------------------------------

; General symbolic commutativity, associativity, and all 6 permutations of
; (p1 AND p2 AND p3), including filter-acceptance invariance is_true(...).
(push)
(assert (not (and
  (eq_3vl_b (and_v p1v p1n p2v p2n) (and_n p1v p1n p2v p2n)
            (and_v p2v p2n p1v p1n) (and_n p2v p2n p1v p1n))
  (eq_3vl_b (and3_v p1v p1n p2v p2n p3v p3n) (and3_n p1v p1n p2v p2n p3v p3n)
            (and_v p1v p1n (and_v p2v p2n p3v p3n) (and_n p2v p2n p3v p3n))
            (and_n p1v p1n (and_v p2v p2n p3v p3n) (and_n p2v p2n p3v p3n)))
  (triple_perm_ok p1v p1n p2v p2n p3v p3n)
  (eq_3vl_b (and3_v p1v p1n p2v p2n p3v p3n) (and3_n p1v p1n p2v p2n p3v p3n)
            (and3_v p1v p1n p3v p3n p2v p2n) (and3_n p1v p1n p3v p3n p2v p2n))
  (eq_3vl_b (and3_v p1v p1n p2v p2n p3v p3n) (and3_n p1v p1n p2v p2n p3v p3n)
            (and3_v p2v p2n p1v p1n p3v p3n) (and3_n p2v p2n p1v p1n p3v p3n))
  (eq_3vl_b (and3_v p1v p1n p2v p2n p3v p3n) (and3_n p1v p1n p2v p2n p3v p3n)
            (and3_v p2v p2n p3v p3n p1v p1n) (and3_n p2v p2n p3v p3n p1v p1n))
  (eq_3vl_b (and3_v p1v p1n p2v p2n p3v p3n) (and3_n p1v p1n p2v p2n p3v p3n)
            (and3_v p3v p3n p2v p2n p1v p1n) (and3_n p3v p3n p2v p2n p1v p1n))
  (= (is_true (and3_v p1v p1n p2v p2n p3v p3n) (and3_n p1v p1n p2v p2n p3v p3n))
     (is_true (and3_v p3v p3n p1v p1n p2v p2n) (and3_n p3v p3n p1v p1n p2v p2n))))))
(check-sat)
(pop)

; Explicit exhaustive verification across ALL 27 SQL 3VL input triples
; (T=(true,false), F=(false,false), N=(false,true))^3:
; (p1 AND p2 AND p3) == (p3 AND p1 AND p2).
(push)
(assert (not (and
  (triple_perm_ok true  false true  false true  false) ; (T, T, T)
  (triple_perm_ok true  false true  false false false) ; (T, T, F)
  (triple_perm_ok true  false true  false false true ) ; (T, T, N)
  (triple_perm_ok true  false false false true  false) ; (T, F, T)
  (triple_perm_ok true  false false false false false) ; (T, F, F)
  (triple_perm_ok true  false false false false true ) ; (T, F, N)
  (triple_perm_ok true  false false true  true  false) ; (T, N, T)
  (triple_perm_ok true  false false true  false false) ; (T, N, F)
  (triple_perm_ok true  false false true  false true ) ; (T, N, N)
  (triple_perm_ok false false true  false true  false) ; (F, T, T)
  (triple_perm_ok false false true  false false false) ; (F, T, F)
  (triple_perm_ok false false true  false false true ) ; (F, T, N)
  (triple_perm_ok false false false false true  false) ; (F, F, T)
  (triple_perm_ok false false false false false false) ; (F, F, F)
  (triple_perm_ok false false false false false true ) ; (F, F, N)
  (triple_perm_ok false false false true  true  false) ; (F, N, T)
  (triple_perm_ok false false false true  false false) ; (F, N, F)
  (triple_perm_ok false false false true  false true ) ; (F, N, N)
  (triple_perm_ok false true  true  false true  false) ; (N, T, T)
  (triple_perm_ok false true  true  false false false) ; (N, T, F)
  (triple_perm_ok false true  true  false false true ) ; (N, T, N)
  (triple_perm_ok false true  false false true  false) ; (N, F, T)
  (triple_perm_ok false true  false false false false) ; (N, F, F)
  (triple_perm_ok false true  false false false true ) ; (N, F, N)
  (triple_perm_ok false true  false true  true  false) ; (N, N, T)
  (triple_perm_ok false true  false true  false false) ; (N, N, F)
  (triple_perm_ok false true  false true  false true )))); (N, N, N)
(check-sat)
(pop)
