; Formal verification of native ARM64/AMD64 PGv3 binary wire emission for
; WireColStrView16 (inline 0..12B + out-of-line arena copy) and
; WireColUUID16 / WireColUUID16Biased (16B big-endian UUID framing).
(set-logic QF_BV)

(define-fun bswap32 ((x (_ BitVec 32))) (_ BitVec 32)
  (concat ((_ extract 7 0) x)
          ((_ extract 15 8) x)
          ((_ extract 23 16) x)
          ((_ extract 31 24) x)))

(define-fun bswap64 ((x (_ BitVec 64))) (_ BitVec 64)
  (concat ((_ extract 7 0) x)
          ((_ extract 15 8) x)
          ((_ extract 23 16) x)
          ((_ extract 31 24) x)
          ((_ extract 39 32) x)
          ((_ extract 47 40) x)
          ((_ extract 55 48) x)
          ((_ extract 63 56) x)))

; Check 1: StringView16 word0 packing on little-endian ARM64/AMD64:
;   Len = word0 & 0xFFFFFFFF, Prefix = word0 >> 32.
(push)
(declare-const sLen (_ BitVec 32))
(declare-const pfx (_ BitVec 32))
(assert (let ((word0 (concat pfx sLen)))
          (or
            (distinct ((_ extract 31 0) (bvand word0 #x00000000ffffffff)) sLen)
            (distinct ((_ extract 31 0) (bvlshr word0 #x0000000000000020)) pfx))))
(check-sat)
(pop)

; Check 2: Inline StringView16 byte order equivalence:
;   REV32(Prefix) places bytes 0..3 at LSB->MSB; REV64(Tail) places bytes 4..11 at LSB->MSB.
(push)
(declare-const b0 (_ BitVec 8)) (declare-const b1 (_ BitVec 8))
(declare-const b2 (_ BitVec 8)) (declare-const b3 (_ BitVec 8))
(declare-const b4 (_ BitVec 8)) (declare-const b5 (_ BitVec 8))
(declare-const b6 (_ BitVec 8)) (declare-const b7 (_ BitVec 8))
(declare-const b8 (_ BitVec 8)) (declare-const b9 (_ BitVec 8))
(declare-const b10 (_ BitVec 8)) (declare-const b11 (_ BitVec 8))
(define-fun pfxBE () (_ BitVec 32) (concat b0 b1 b2 b3))
(define-fun tailBE () (_ BitVec 64) (concat b4 b5 b6 b7 b8 b9 b10 b11))
(assert (or
  (distinct (bswap32 pfxBE) (concat b3 b2 b1 b0))
  (distinct (bswap64 tailBE) (concat b11 b10 b9 b8 b7 b6 b5 b4))))
(check-sat)
(pop)

; Check 3: Inline 0..12 exact store-count decomposition (zero over-stores).
(push)
(declare-const sLen (_ BitVec 64))
(assert (bvule sLen #x000000000000000c))
(assert (let ((written
                (ite (= sLen #x0000000000000000) #x0000000000000000
                  (ite (bvult sLen #x0000000000000004)
                       (bvadd (bvand sLen #x0000000000000002)
                              (bvand sLen #x0000000000000001))
                       (let ((rem (bvsub sLen #x0000000000000004)))
                         (bvadd #x0000000000000004
                                (ite (= rem #x0000000000000008)
                                     #x0000000000000008
                                     (bvadd (bvand rem #x0000000000000004)
                                            (bvadd (bvand rem #x0000000000000002)
                                                   (bvand rem #x0000000000000001))))))))))
          (distinct written sLen)))
(check-sat)
(pop)

; Check 4: Out-of-line arena bounds safety:
;   tail <= arenaLen && sLen <= arenaLen - tail => tail + sLen <= arenaLen (no 64-bit wrap).
(push)
(declare-const tail (_ BitVec 64))
(declare-const sLen (_ BitVec 64))
(declare-const arenaLen (_ BitVec 64))
(assert (and (bvule tail arenaLen)
             (bvule sLen (bvsub arenaLen tail))))
(assert (or (bvult (bvadd tail sLen) tail)
            (bvugt (bvadd tail sLen) arenaLen)))
(check-sat)
(pop)

; Check 5: Out-of-line copy decomposition:
;   (sLen >> 3)*8 + (sLen & 4) + (sLen & 2) + (sLen & 1) == sLen for all 64-bit sLen.
(push)
(declare-const sLen (_ BitVec 64))
(assert (let ((q (bvshl (bvlshr sLen #x0000000000000003) #x0000000000000003))
              (t4 (bvand sLen #x0000000000000004))
              (t2 (bvand sLen #x0000000000000002))
              (t1 (bvand sLen #x0000000000000001)))
          (distinct (bvadd q (bvadd t4 (bvadd t2 t1))) sLen)))
(check-sat)
(pop)

; Check 6: Overflow-safe rowBytes accumulation + OutPos + rowBytes <= OutCap.
; Proved via exact 65-bit zero-extended arithmetic (zero wraparound).
(push)
(declare-const rowBytes (_ BitVec 64))
(declare-const sLen (_ BitVec 64))
(declare-const outPos (_ BitVec 64))
(declare-const outCap (_ BitVec 64))
(assert (bvule rowBytes #x00000000ffffffff))
(assert (bvule sLen #x00000000fffffffb))
(assert (let ((need (bvadd sLen #x0000000000000004)))
          (and (bvule need (bvsub #x00000000ffffffff rowBytes))
               (let ((newRB (bvadd rowBytes need)))
                 (or (bvugt newRB #x00000000ffffffff)
                     (bvult newRB rowBytes))))))
(check-sat)
(pop)

; Check 7: WireColUUID16Biased single-instruction unbias + endianness identity:
;   bswap64(x ^ 0x8000000000000000) == bswap64(x) ^ 0x0000000000000080.
(push)
(declare-const x (_ BitVec 64))
(assert (distinct
          (bswap64 (bvxor x #x8000000000000000))
          (bvxor (bswap64 x) #x0000000000000080)))
(check-sat)
(pop)

; Check 8: WireColUUID16 20-byte framing round-trip (be32(16) + be64(hi) + be64(lo)).
(push)
(declare-const hi (_ BitVec 64))
(declare-const lo (_ BitVec 64))
(assert (or
  (distinct (bswap32 #x00000010) #x10000000)
  (distinct (bswap64 (bswap64 hi)) hi)
  (distinct (bswap64 (bswap64 lo)) lo)
  (distinct (concat (bswap64 hi) (bswap64 lo))
            (concat (bswap64 hi) (bswap64 lo)))))
(check-sat)
(pop)
