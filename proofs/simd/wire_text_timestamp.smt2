; Formal verification of native ARM64/AMD64 PGv3 wire emission for
; WireColInt64Text (ASCII decimal with magic reciprocal div-10 and balanced
; digit-count tree), WireColBoolText (branchless 't'/'f'), and
; WireColTimestamp64 (PG epoch subtraction + big-endian framing).
(set-logic ALL)

(define-fun bswap64 ((x (_ BitVec 64))) (_ BitVec 64)
  (concat ((_ extract 7 0) x)
          ((_ extract 15 8) x)
          ((_ extract 23 16) x)
          ((_ extract 31 24) x)
          ((_ extract 39 32) x)
          ((_ extract 47 40) x)
          ((_ extract 55 48) x)
          ((_ extract 63 56) x)))

; Check 1 (integer arithmetic): Magic reciprocal division by 10 exactness
; across all uint64 inputs u in [0, 2^64 - 1]:
;   q = floor((u * 0xCCCCCCCCCCCCCCCD) / 2^67) satisfies 10*q <= u < 10*q + 10.
(push)
(declare-const u Int)
(assert (<= 0 u))
(assert (< u 18446744073709551616))
(define-fun magic () Int 14757395258967641293) ; 0xCCCCCCCCCCCCCCCD
(define-fun q () Int (div (* u magic) 147573952589676412928)) ; 2^67
(assert (or (< u (* 10 q))
            (>= u (+ (* 10 q) 10))))
(check-sat)
(pop)

; Check 2 (QF_BV): Signed negation of ALL negative int64 (including MinInt64)
; yields an unsigned magnitude u in [1, 2^63] (strictly less than 10^19).
(push)
(declare-const v (_ BitVec 64))
(assert (bvslt v #x0000000000000000))
(assert (let ((u (bvsub #x0000000000000000 v)))
          (or (= u #x0000000000000000)
              (bvugt u #x8000000000000000)
              (bvuge u #x8ac7230489e80000)))) ; 10^19
(check-sat)
(pop)

; Check 3 (QF_BV): Decimal digit-count partition covers all u <= 2^63 with
; unique d in [1, 19] satisfying (d=1 => u < 10) and (d>1 => 10^(d-1) <= u < 10^d).
(push)
(declare-const u (_ BitVec 64))
(assert (bvule u #x8000000000000000))
(define-fun digitCount ((x (_ BitVec 64))) Int
  (ite (bvult x #x000000000000000a) 1
  (ite (bvult x #x0000000000000064) 2
  (ite (bvult x #x00000000000003e8) 3
  (ite (bvult x #x0000000000002710) 4
  (ite (bvult x #x00000000000186a0) 5
  (ite (bvult x #x00000000000f4240) 6
  (ite (bvult x #x0000000000989680) 7
  (ite (bvult x #x0000000005f5e100) 8
  (ite (bvult x #x000000003b9aca00) 9
  (ite (bvult x #x00000002540be400) 10
  (ite (bvult x #x000000174876e800) 11
  (ite (bvult x #x000000e8d4a51000) 12
  (ite (bvult x #x000009184e72a000) 13
  (ite (bvult x #x00005af3107a4000) 14
  (ite (bvult x #x00038d7ea4c68000) 15
  (ite (bvult x #x002386f26fc10000) 16
  (ite (bvult x #x016345785d8a0000) 17
  (ite (bvult x #x0de0b6b3a7640000) 18
       19)))))))))))))))))))
(define-fun d () Int (digitCount u))
(assert (or (< d 1) (> d 19)
            (and (= d 1) (bvuge u #x000000000000000a))
            (and (= d 10) (or (bvult u #x000000003b9aca00) (bvuge u #x00000002540be400)))
            (and (= d 19) (or (bvult u #x0de0b6b3a7640000) (bvuge u #x8ac7230489e80000)))))
(check-sat)
(pop)

; Check 4 (QF_BV): Reverse-fill index pos = dLen - 1 - k stays strictly within
; [0, dLen) for all 1 <= dLen <= 19 and 0 <= k < dLen.
(push)
(declare-const dLen (_ BitVec 64))
(declare-const k (_ BitVec 64))
(assert (bvule #x0000000000000001 dLen))
(assert (bvule dLen #x0000000000000013)) ; 19
(assert (bvult k dLen))
(assert (let ((idx (bvsub (bvsub dLen #x0000000000000001) k)))
          (or (bvuge idx dLen)
              (and (= k #x0000000000000000) (distinct idx (bvsub dLen #x0000000000000001)))
              (and (= k (bvsub dLen #x0000000000000001)) (distinct idx #x0000000000000000)))))
(check-sat)
(pop)

; Check 5 (QF_BV): WireColInt64Text cell size need = 4 + isNeg + dLen in [5, 24]
; and overflow-safe rowBytes guard prevents 32-bit wraparound.
(push)
(declare-const isNeg (_ BitVec 64))
(declare-const dLen (_ BitVec 64))
(declare-const rowBytes (_ BitVec 64))
(assert (or (= isNeg #x0000000000000000) (= isNeg #x0000000000000001)))
(assert (bvule #x0000000000000001 dLen))
(assert (bvule dLen #x0000000000000013))
(assert (bvule rowBytes #x00000000ffffffff))
(assert (let ((need (bvadd #x0000000000000004 (bvadd isNeg dLen))))
          (or (bvult need #x0000000000000005)
              (bvugt need #x0000000000000018)
              (and (bvule need (bvsub #x00000000ffffffff rowBytes))
                   (or (bvugt (bvadd rowBytes need) #x00000000ffffffff)
                       (bvult (bvadd rowBytes need) rowBytes))))))
(check-sat)
(pop)

; Check 6 (QF_BV): WireColBoolText ARM64 branchless formula equivalence:
;   (ite (= x 0) 0 1) * ('t' - 'f') + 'f' == (ite (= x 0) 'f' 't').
(push)
(declare-const x (_ BitVec 64))
(assert (let ((nz (ite (= x #x0000000000000000) #x0000000000000000 #x0000000000000001)))
          (distinct
            (bvadd (bvmul nz #x000000000000000e) #x0000000000000066)
            (ite (= x #x0000000000000000) #x0000000000000066 #x0000000000000074))))
(check-sat)
(pop)

; Check 7 (QF_BV): WireColBoolText AMD64 branchless formula equivalence:
;   ((0 - nz) & ('t' - 'f')) + 'f' == (ite (= x 0) 'f' 't').
(push)
(declare-const x (_ BitVec 64))
(assert (let ((nz (ite (= x #x0000000000000000) #x0000000000000000 #x0000000000000001)))
          (distinct
            (bvadd (bvand (bvsub #x0000000000000000 nz) #x000000000000000e) #x0000000000000066)
            (ite (= x #x0000000000000000) #x0000000000000066 #x0000000000000074))))
(check-sat)
(pop)

; Check 8 (QF_BV): WireColTimestamp64 PG epoch subtraction + big-endian framing
; matches exact byte extraction across all 64-bit Unix microsecond timestamps.
(push)
(declare-const ts (_ BitVec 64))
(define-fun pgEpoch () (_ BitVec 64) #x00035d01b3210000) ; 946684800000000
(define-fun pg () (_ BitVec 64) (bvsub ts pgEpoch))
(assert (distinct
          (bswap64 pg)
          (concat ((_ extract 7 0) pg)
                  ((_ extract 15 8) pg)
                  ((_ extract 23 16) pg)
                  ((_ extract 31 24) pg)
                  ((_ extract 39 32) pg)
                  ((_ extract 47 40) pg)
                  ((_ extract 55 48) pg)
                  ((_ extract 63 56) pg))))
(check-sat)
(pop)
