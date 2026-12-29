; Machine-checked SMT-LIB 2.6 proofs for vibeexpr compressed column decoding
; (readPackedUint, OpColRefZigZagW, OpColRefFOR) and SIMD lane-parallel checks:
;   - Byte-index / bit-shift extraction equivalence for widths {2, 4, 8, 16, 32}
;     across boundary row indices and symbolic row indices
;   - Branchless zigzag decode (u>>1) ^ -(u&1) vs signed branch decode over 64 bits
;   - 2-lane packed zigzag decode equivalence
;   - FOR range-check pushdown to unsigned packed-lane comparisons & 2-lane masks

(set-logic QF_BV)

(define-fun m0       () (_ BitVec 64) #x0000000000000000)
(define-fun m1       () (_ BitVec 64) #xffffffffffffffff)
(define-fun i64_one  () (_ BitVec 64) #x0000000000000001)
(define-fun i64_two  () (_ BitVec 64) #x0000000000000002)
(define-fun i64_3    () (_ BitVec 64) #x0000000000000003)
(define-fun i64_4    () (_ BitVec 64) #x0000000000000004)
(define-fun i64_max  () (_ BitVec 64) #x7fffffffffffffff)

(define-fun b2m ((b Bool)) (_ BitVec 64) (ite b m1 m0))
(define-fun bsl ((sel (_ BitVec 64)) (t (_ BitVec 64)) (f (_ BitVec 64))) (_ BitVec 64)
  (bvor (bvand sel t) (bvand (bvnot sel) f)))

; Byte extraction helper from a 128-bit LSB-first packed buffer (16 bytes)
(define-fun buf_byte ((b (_ BitVec 128)) (idx (_ BitVec 128))) (_ BitVec 64)
  ((_ zero_extend 56) ((_ extract 7 0) (bvlshr b (bvshl idx #x00000000000000000000000000000003)))))

; Exact readPackedUint models matching interp.go
(define-fun unpack_2 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (let ((byte_val (buf_byte b ((_ zero_extend 64) (bvlshr r i64_two))))
        (shift    (bvshl (bvand r i64_3) i64_one)))
    (bvand (bvlshr byte_val shift) i64_3)))

(define-fun unpack_4 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (let ((byte_val (buf_byte b ((_ zero_extend 64) (bvlshr r i64_one))))
        (shift    (bvshl (bvand r i64_one) i64_two)))
    (bvand (bvlshr byte_val shift) #x000000000000000f)))

(define-fun unpack_8 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (buf_byte b ((_ zero_extend 64) r)))

(define-fun unpack_16 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (let ((off ((_ zero_extend 64) (bvshl r i64_one))))
    (bvor (buf_byte b off)
          (bvshl (buf_byte b (bvadd off #x00000000000000000000000000000001))
                 #x0000000000000008))))

(define-fun unpack_32 ((b (_ BitVec 128)) (r (_ BitVec 64))) (_ BitVec 64)
  (let ((off ((_ zero_extend 64) (bvshl r i64_two))))
    (bvor (bvor (buf_byte b off)
                (bvshl (buf_byte b (bvadd off #x00000000000000000000000000000001))
                       #x0000000000000008))
          (bvor (bvshl (buf_byte b (bvadd off #x00000000000000000000000000000002))
                       #x0000000000000010)
                (bvshl (buf_byte b (bvadd off #x00000000000000000000000000000003))
                       #x0000000000000018)))))

; ZigZag decode variants
(define-fun zz_branchless ((u (_ BitVec 64))) (_ BitVec 64)
  (bvxor (bvlshr u i64_one) (bvneg (bvand u i64_one))))

(define-fun zz_branch_sub ((u (_ BitVec 64))) (_ BitVec 64)
  (ite (= (bvand u i64_one) m0)
       (bvlshr u i64_one)
       (bvsub (bvneg (bvlshr u i64_one)) i64_one)))

(define-fun zz_branch_not ((u (_ BitVec 64))) (_ BitVec 64)
  (ite (= (bvand u i64_one) m0)
       (bvlshr u i64_one)
       (bvnot (bvlshr u i64_one))))

(define-fun zz_simd_bsl ((u (_ BitVec 64))) (_ BitVec 64)
  (let ((half (bvlshr u i64_one))
        (odd  (b2m (= (bvand u i64_one) i64_one))))
    (bsl odd (bvnot half) half)))

(declare-const buf  (_ BitVec 128))
(declare-const r    (_ BitVec 64))
(declare-const u    (_ BitVec 64))
(declare-const u0   (_ BitVec 64))
(declare-const u1   (_ BitVec 64))
(declare-const base (_ BitVec 64))
(declare-const lo   (_ BitVec 64))
(declare-const hi   (_ BitVec 64))

; ---------------------------------------------------------------------------
; 1. Byte-index / bit-shift extraction equivalence for all 5 widths
; ---------------------------------------------------------------------------

; 2-bit: concrete byte & 64-bit word boundary rows (0, 1, 2, 3, 4, 7, 31, 32, 63)
(push)
(assert (not (and
  (= (unpack_2 buf #x0000000000000000) ((_ zero_extend 62) ((_ extract   1   0) buf)))
  (= (unpack_2 buf #x0000000000000001) ((_ zero_extend 62) ((_ extract   3   2) buf)))
  (= (unpack_2 buf #x0000000000000002) ((_ zero_extend 62) ((_ extract   5   4) buf)))
  (= (unpack_2 buf #x0000000000000003) ((_ zero_extend 62) ((_ extract   7   6) buf)))
  (= (unpack_2 buf #x0000000000000004) ((_ zero_extend 62) ((_ extract   9   8) buf)))
  (= (unpack_2 buf #x0000000000000007) ((_ zero_extend 62) ((_ extract  15  14) buf)))
  (= (unpack_2 buf #x000000000000001f) ((_ zero_extend 62) ((_ extract  63  62) buf)))
  (= (unpack_2 buf #x0000000000000020) ((_ zero_extend 62) ((_ extract  65  64) buf)))
  (= (unpack_2 buf #x000000000000003f) ((_ zero_extend 62) ((_ extract 127 126) buf))))))
(check-sat)
(pop)

; 2-bit: symbolic row r in [0, 63] matches contiguous LSB-first bitfield slice
(push)
(assert (bvult r #x0000000000000040))
(assert (not (= (unpack_2 buf r)
                ((_ zero_extend 62)
                 ((_ extract 1 0) (bvlshr buf ((_ zero_extend 64) (bvshl r i64_one))))))))
(check-sat)
(pop)

; 4-bit: concrete byte & 64-bit word boundary rows (0, 1, 2, 3, 14, 15, 16, 31)
(push)
(assert (not (and
  (= (unpack_4 buf #x0000000000000000) ((_ zero_extend 60) ((_ extract   3   0) buf)))
  (= (unpack_4 buf #x0000000000000001) ((_ zero_extend 60) ((_ extract   7   4) buf)))
  (= (unpack_4 buf #x0000000000000002) ((_ zero_extend 60) ((_ extract  11   8) buf)))
  (= (unpack_4 buf #x0000000000000003) ((_ zero_extend 60) ((_ extract  15  12) buf)))
  (= (unpack_4 buf #x000000000000000e) ((_ zero_extend 60) ((_ extract  59  56) buf)))
  (= (unpack_4 buf #x000000000000000f) ((_ zero_extend 60) ((_ extract  63  60) buf)))
  (= (unpack_4 buf #x0000000000000010) ((_ zero_extend 60) ((_ extract  67  64) buf)))
  (= (unpack_4 buf #x000000000000001f) ((_ zero_extend 60) ((_ extract 127 124) buf))))))
(check-sat)
(pop)

; 4-bit: symbolic row r in [0, 31] matches contiguous LSB-first bitfield slice
(push)
(assert (bvult r #x0000000000000020))
(assert (not (= (unpack_4 buf r)
                ((_ zero_extend 60)
                 ((_ extract 3 0) (bvlshr buf ((_ zero_extend 64) (bvshl r i64_two))))))))
(check-sat)
(pop)

; 8-bit: concrete boundary rows (0, 1, 7, 8, 15)
(push)
(assert (not (and
  (= (unpack_8 buf #x0000000000000000) ((_ zero_extend 56) ((_ extract   7   0) buf)))
  (= (unpack_8 buf #x0000000000000001) ((_ zero_extend 56) ((_ extract  15   8) buf)))
  (= (unpack_8 buf #x0000000000000007) ((_ zero_extend 56) ((_ extract  63  56) buf)))
  (= (unpack_8 buf #x0000000000000008) ((_ zero_extend 56) ((_ extract  71  64) buf)))
  (= (unpack_8 buf #x000000000000000f) ((_ zero_extend 56) ((_ extract 127 120) buf))))))
(check-sat)
(pop)

; 8-bit: symbolic row r in [0, 15]
(push)
(assert (bvult r #x0000000000000010))
(assert (not (= (unpack_8 buf r)
                ((_ zero_extend 56)
                 ((_ extract 7 0) (bvlshr buf ((_ zero_extend 64) (bvshl r i64_3))))))))
(check-sat)
(pop)

; 16-bit LE: concrete boundary rows (0, 1, 3, 4, 7)
(push)
(assert (not (and
  (= (unpack_16 buf #x0000000000000000) ((_ zero_extend 48) ((_ extract  15   0) buf)))
  (= (unpack_16 buf #x0000000000000001) ((_ zero_extend 48) ((_ extract  31  16) buf)))
  (= (unpack_16 buf #x0000000000000003) ((_ zero_extend 48) ((_ extract  63  48) buf)))
  (= (unpack_16 buf #x0000000000000004) ((_ zero_extend 48) ((_ extract  79  64) buf)))
  (= (unpack_16 buf #x0000000000000007) ((_ zero_extend 48) ((_ extract 127 112) buf))))))
(check-sat)
(pop)

; 16-bit LE: symbolic row r in [0, 7]
(push)
(assert (bvult r #x0000000000000008))
(assert (not (= (unpack_16 buf r)
                ((_ zero_extend 48)
                 ((_ extract 15 0) (bvlshr buf ((_ zero_extend 64) (bvshl r i64_4))))))))
(check-sat)
(pop)

; 32-bit LE: concrete boundary rows (0, 1, 2, 3) spanning all 16 bytes
(push)
(assert (not (and
  (= (unpack_32 buf #x0000000000000000) ((_ zero_extend 32) ((_ extract  31   0) buf)))
  (= (unpack_32 buf #x0000000000000001) ((_ zero_extend 32) ((_ extract  63  32) buf)))
  (= (unpack_32 buf #x0000000000000002) ((_ zero_extend 32) ((_ extract  95  64) buf)))
  (= (unpack_32 buf #x0000000000000003) ((_ zero_extend 32) ((_ extract 127  96) buf))))))
(check-sat)
(pop)

; 32-bit LE: symbolic row r in [0, 3]
(push)
(assert (bvult r i64_4))
(assert (not (= (unpack_32 buf r)
                ((_ zero_extend 32)
                 ((_ extract 31 0) (bvlshr buf ((_ zero_extend 64) (bvshl r #x0000000000000005))))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. Lane-parallel zigzag decode equivalence over full 64-bit domain
; ---------------------------------------------------------------------------

; Branchless (u >> 1) ^ -(u & 1) == ite(u&1 == 0, u>>1, -(u>>1) - 1)
(push)
(assert (not (= (zz_branchless u) (zz_branch_sub u))))
(check-sat)
(pop)

; Branchless == ite(u&1 == 0, u>>1, ~(u>>1)) == SIMD BSL form
(push)
(assert (not (and (= (zz_branchless u) (zz_branch_not u))
                  (= (zz_branchless u) (zz_simd_bsl u)))))
(check-sat)
(pop)

; 2-lane packed 128-bit parallel zigzag decode equals independent scalar decodes
(push)
(assert (not (let ((vec (concat u1 u0)))
               (let ((half (bvand (bvlshr vec #x00000000000000000000000000000001)
                                  #x7fffffffffffffff7fffffffffffffff))
                     (l0 (zz_branch_sub u0))
                     (l1 (zz_branch_sub u1)))
                 (let ((odd0 (bvneg (bvand u0 i64_one)))
                       (odd1 (bvneg (bvand u1 i64_one))))
                   (let ((res (bvxor half (concat odd1 odd0))))
                     (and (= ((_ extract  63  0) res) l0)
                          (= ((_ extract 127 64) res) l1))))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. FOR range checks on packed lanes match scalar checks (zero decompression)
; ---------------------------------------------------------------------------

(declare-const lo_u (_ BitVec 64))
(declare-const hi_u (_ BitVec 64))

; Normalization lemma: any lo in [base, base + 0xFFFFFFFF] (with non-overflowing
; base <= INT64_MAX - 0xFFFFFFFF) satisfies lo_u = lo - base <= 0xFFFFFFFF and
; lo == base + lo_u.
(push)
(assert (bvsle base (bvsub i64_max #x00000000ffffffff)))
(assert (bvsle base lo))
(assert (bvsle lo (bvadd base #x00000000ffffffff)))
(assert (not (and (bvule (bvsub lo base) #x00000000ffffffff)
                  (= (bvadd base (bvsub lo base)) lo))))
(check-sat)
(pop)

; bvsge(base + u, base + lo_u) == bvuge(u, lo_u) for all u, lo_u in [0, 0xFFFFFFFF]
(push)
(assert (bvule u #x00000000ffffffff))
(assert (bvule lo_u #x00000000ffffffff))
(assert (bvsle base (bvsub i64_max #x00000000ffffffff)))
(assert (= lo (bvadd base lo_u)))
(assert (not (= (bvsge (bvadd base u) lo)
                (bvuge u lo_u))))
(check-sat)
(pop)

; bvsle(base + u, base + hi_u) == bvule(u, hi_u) for all u, hi_u in [0, 0xFFFFFFFF]
(push)
(assert (bvule u #x00000000ffffffff))
(assert (bvule hi_u #x00000000ffffffff))
(assert (bvsle base (bvsub i64_max #x00000000ffffffff)))
(assert (= hi (bvadd base hi_u)))
(assert (not (= (bvsle (bvadd base u) hi)
                (bvule u hi_u))))
(check-sat)
(pop)

; Cancellation lemma: (base + hi_u) - (base + lo_u) == hi_u - lo_u (exact mod 2^64)
(push)
(assert (= lo (bvadd base lo_u)))
(assert (= hi (bvadd base hi_u)))
(assert (not (= (bvsub hi lo) (bvsub hi_u lo_u))))
(check-sat)
(pop)

; Combined BETWEEN pushdown on packed lane:
; (u >= lo_u && u <= hi_u) == (u - lo_u <= hi_u - lo_u) (unsigned)
(push)
(assert (bvule u #x00000000ffffffff))
(assert (bvule lo_u hi_u))
(assert (bvule hi_u #x00000000ffffffff))
(assert (not (= (and (bvuge u lo_u) (bvule u hi_u))
                (bvule (bvsub u lo_u) (bvsub hi_u lo_u)))))
(check-sat)
(pop)

; 2-lane SIMD FOR BETWEEN mask composition: given lane-wise scalar/unsigned
; equivalence (proved above), packing two lanes into a 128-bit mask word equals
; the independent scalar lane masks for both lane 0 and lane 1.
(declare-const ge0 Bool)
(declare-const le0 Bool)
(declare-const ge1 Bool)
(declare-const le1 Bool)
(declare-const u_rng0 Bool)
(declare-const u_rng1 Bool)
(push)
(assert (= u_rng0 (and ge0 le0)))
(assert (= u_rng1 (and ge1 le1)))
(assert (not (= (concat (b2m u_rng1) (b2m u_rng0))
                (concat (bvand (b2m ge1) (b2m le1))
                        (bvand (b2m ge0) (b2m le0))))))
(check-sat)
(pop)
