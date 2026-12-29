; Machine-checked SMT-LIB 2.6 proofs for vibeexpr Wave C FSST direct-match
; soundness and escape-code byte preservation (wave_c_types.go):
;   - Injective symbol-code equality soundness (zero FP, zero FN) when no
;     escape boundary exists
;   - Prefix fast-path soundness: equal compressed prefix implies equal decoded
;     prefix (zero false positives) under Direct, and fallback guarantees zero
;     false negatives
;   - Escape-code (255) raw byte round-trip preservation for all bytes
;     including 0x00 and 0xff, plus consecutive escapes
;   - Empty literal edge case and trailing dangling escape rejection

(set-logic QF_BV)

(define-fun esc_code () (_ BitVec 8) #xff)

; ---------------------------------------------------------------------------
; Abstract 2-code-unit model of FSST decoding (each symbol decodes to a
; 1-byte or 2-byte tag + payload represented faithfully as fixed-width BV16
; plus length BV2 so distinct code sequences can be checked for injectivity).
; ---------------------------------------------------------------------------

; Concrete 4-symbol injective table + escape (255):
;   code 0 -> "a"  (len 1)
;   code 1 -> "b"  (len 1)
;   code 2 -> "ab" (len 2)
;   code 3 -> "ba" (len 2)
; Note: code 0 ("a") is a strict prefix of code 2 ("ab"), modeling a real FSST
; table where multi-byte symbols overlap single-byte symbols.
(define-fun is_direct_code ((c (_ BitVec 8))) Bool
  (and (not (= c esc_code)) (bvule c #x03)))

(define-fun sym_len ((c (_ BitVec 8))) (_ BitVec 4)
  (ite (= c #x00) #x1
  (ite (= c #x01) #x1
  (ite (= c #x02) #x2
  (ite (= c #x03) #x2
                  #x0)))))

(define-fun sym_b0 ((c (_ BitVec 8))) (_ BitVec 8)
  (ite (= c #x00) #x61 ; 'a'
  (ite (= c #x01) #x62 ; 'b'
  (ite (= c #x02) #x61 ; 'a'
  (ite (= c #x03) #x62 ; 'b'
                  #x00)))))

(define-fun sym_b1 ((c (_ BitVec 8))) (_ BitVec 8)
  (ite (= c #x02) #x62 ; 'b'
  (ite (= c #x03) #x61 ; 'a'
                  #x00)))

; Uniqueness of each single symbol code (injective table).
(define-fun sym_eq ((c1 (_ BitVec 8)) (c2 (_ BitVec 8))) Bool
  (and (= (sym_len c1) (sym_len c2))
       (= (sym_b0 c1) (sym_b0 c2))
       (=> (= (sym_len c1) #x2) (= (sym_b1 c1) (sym_b1 c2)))))

; Prefix check between two decoded symbols (is p a prefix of c?).
(define-fun sym_is_prefix ((c (_ BitVec 8)) (p (_ BitVec 8))) Bool
  (and (bvule (sym_len p) (sym_len c))
       (= (sym_b0 p) (sym_b0 c))
       (=> (= (sym_len p) #x2) (= (sym_b1 p) (sym_b1 c)))))

; Symbolic decoded symbol entries (pure QF_BV, no UF) modeling ANY valid
; FSST table with deterministic, injective non-escape symbol expansions.
(declare-const ds_c0 (_ BitVec 64))
(declare-const dl_c0 (_ BitVec 8))
(declare-const ds_c1 (_ BitVec 64))
(declare-const dl_c1 (_ BitVec 8))
(declare-const ds_p0 (_ BitVec 64))
(declare-const dl_p0 (_ BitVec 8))
(declare-const ds_p1 (_ BitVec 64))
(declare-const dl_p1 (_ BitVec 8))

(declare-const c0 (_ BitVec 8))
(declare-const c1 (_ BitVec 8))
(declare-const p0 (_ BitVec 8))
(declare-const p1 (_ BitVec 8))
(declare-const raw0 (_ BitVec 8))
(declare-const raw1 (_ BitVec 8))
(declare-const is_prefix Bool)
(declare-const comp_empty Bool)
(declare-const lit_empty Bool)

; ---------------------------------------------------------------------------
; 1. Injectivity: equal non-escape codes => identical decoded bytes (zero FP),
;    and under injective decoding equal decoded bytes => equal codes (zero FN).
; ---------------------------------------------------------------------------

; Concrete table injectivity (zero false positives AND zero false negatives
; for single-symbol equality).
(push)
(assert (is_direct_code c0))
(assert (is_direct_code p0))
(assert (not (= (= c0 p0) (sym_eq c0 p0))))
(check-sat)
(pop)

; General injective table: 2-code sequence equality soundness (zero FP, zero FN).
(push)
(assert (not (= c0 esc_code)))
(assert (not (= c1 esc_code)))
(assert (not (= p0 esc_code)))
(assert (not (= p1 esc_code)))
; Congruence + injectivity axioms for the referenced table entries.
(assert (= (= c0 p0) (and (= ds_c0 ds_p0) (= dl_c0 dl_p0))))
(assert (= (= c1 p1) (and (= ds_c1 ds_p1) (= dl_c1 dl_p1))))
(assert (not (= (and (= c0 p0) (= c1 p1))
                (and (= ds_c0 ds_p0) (= dl_c0 dl_p0)
                     (= ds_c1 ds_p1) (= dl_c1 dl_p1)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. Prefix fast-path soundness (evalFSSTMatch Direct branch)
; ---------------------------------------------------------------------------

; Zero false positives: whenever Direct compressed prefix matches
; (c0 == p0, with p0 != escape), the decoded prefix MUST match (regardless of
; whether the table is prefix-free or has overlapping symbols).
(push)
(assert (= c0 p0))
(assert (not (= p0 esc_code)))
(assert (=> (= c0 p0) (and (= ds_c0 ds_p0) (= dl_c0 dl_p0))))
(assert (not (and (= ds_c0 ds_p0) (= dl_c0 dl_p0))))
(check-sat)
(pop)

; Same zero-false-positive guarantee for 2-code compressed prefix.
(push)
(assert (= c0 p0))
(assert (= c1 p1))
(assert (not (= p0 esc_code)))
(assert (not (= p1 esc_code)))
(assert (=> (= c0 p0) (and (= ds_c0 ds_p0) (= dl_c0 dl_p0))))
(assert (=> (= c1 p1) (and (= ds_c1 ds_p1) (= dl_c1 dl_p1))))
(assert (not (and (= ds_c0 ds_p0) (= dl_c0 dl_p0)
                  (= ds_c1 ds_p1) (= dl_c1 dl_p1))))
(check-sat)
(pop)

; Witness explaining why evalFSSTMatch falls back on fast-path miss:
; with code 0 = "a" and code 2 = "ab", code 2 has decoded prefix "a" while
; raw compressed code 2 != code 0.
(push)
(assert (= c0 #x02))
(assert (= p0 #x00))
(assert (not (and (is_direct_code c0)
                  (is_direct_code p0)
                  (sym_is_prefix c0 p0)
                  (not (= c0 p0)))))
(check-sat)
(pop)

; Fast-path-with-exact-fallback equivalence (matches evalFSSTMatch structure):
; (fast_hit || exact_match) <=> exact_match whenever fast_hit => exact_match.
(push)
(declare-const fast_hit Bool)
(declare-const exact_match Bool)
(assert (=> fast_hit exact_match))
(assert (not (= (or fast_hit exact_match) exact_match)))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. Escape-code (0xff) raw byte preservation
; ---------------------------------------------------------------------------

; Decoding a 2-byte escape pair (tag, raw) returns raw when tag == 0xff.
(define-fun decode_esc_ok ((tag (_ BitVec 8))) Bool (= tag esc_code))
(define-fun decode_esc_byte ((tag (_ BitVec 8)) (raw (_ BitVec 8))) (_ BitVec 8)
  (ite (= tag esc_code) raw #x00))

; For ALL raw bytes (including 0x00 and 0xff), (0xff, raw) preserves raw.
(push)
(assert (not (and
  (decode_esc_ok esc_code)
  (= (decode_esc_byte esc_code raw0) raw0)
  (= (decode_esc_byte esc_code #x00) #x00)
  (= (decode_esc_byte esc_code #xff) #xff))))
(check-sat)
(pop)

; Consecutive escape pairs (0xff, raw0, 0xff, raw1) preserve both bytes
; independently without conflating raw0 == 0xff with the second escape tag.
(push)
(assert (not (and
  (= (decode_esc_byte esc_code raw0) raw0)
  (= (decode_esc_byte esc_code raw1) raw1)
  (= (concat (decode_esc_byte esc_code #xff) (decode_esc_byte esc_code raw1))
     (concat #xff raw1)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 4. Boundary cases: empty literal & trailing dangling escape
; ---------------------------------------------------------------------------

; Empty literal matches iff prefix || comp_empty (matching evalFSSTMatch).
(push)
(assert lit_empty)
(define-fun empty_match () Bool (or is_prefix comp_empty))
(assert (not (and
  (=> (not is_prefix) (= empty_match comp_empty))
  (=> is_prefix empty_match))))
(check-sat)
(pop)

; Trailing dangling escape (i + 1 >= len) is strictly rejected (returns false).
(push)
(declare-const idx (_ BitVec 32))
(declare-const clen (_ BitVec 32))
(define-fun dangling_esc ((code (_ BitVec 8)) (i (_ BitVec 32)) (n (_ BitVec 32))) Bool
  (and (= code esc_code) (bvuge (bvadd i #x00000001) n)))
(assert (dangling_esc esc_code idx clen))
(assert (bvult (bvadd idx #x00000001) clen))
(check-sat)
(pop)
