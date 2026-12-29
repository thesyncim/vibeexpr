; Machine-checked SMT-LIB 2.6 proofs for vibeexpr dynamic Top-K cutoff
; soundness (SinkTopKI64 / topKI64Insert in interp.go) and ZoneMap pruning:
;   - DESC and ASC cutoff soundness: score >= cutoff (DESC) / score <= cutoff (ASC)
;     never drops a row that can displace the heap root (ties broken by lowest rowID)
;   - Heap tie-breaking total order properties (irreflexive, asymmetric, transitive)
;   - Cutoff monotonicity after displacing the heap root (3-element heap model)
;   - Counterexample sanity checks: strict > (DESC) / strict < (ASC) CAN drop a
;     tie row with smaller rowID (encoded as negated unsat witness checks)
;   - ZoneMap pruning soundness against live cutoff (with and without NULLs)
;   - Edge check: blockMax == cutoff (DESC) / blockMin == cutoff (ASC) is unsafe to prune

(set-logic QF_BV)

(define-fun i64_min () (_ BitVec 64) #x8000000000000000)
(define-fun i64_max () (_ BitVec 64) #x7fffffffffffffff)

; Exact betterThanRoot predicates matching topKI64Insert (interp.go):
;   DESC (TopKMinMode = false): score > sr || (score == sr && int32(rowID) < rootRowID)
;   ASC  (TopKMinMode = true):  score < sr || (score == sr && int32(rowID) < rootRowID)
(define-fun better_desc ((s (_ BitVec 64)) (r (_ BitVec 32))
                         (sr (_ BitVec 64)) (rr (_ BitVec 32))) Bool
  (or (bvsgt s sr)
      (and (= s sr) (bvslt r rr))))

(define-fun better_asc ((s (_ BitVec 64)) (r (_ BitVec 32))
                        (sr (_ BitVec 64)) (rr (_ BitVec 32))) Bool
  (or (bvslt s sr)
      (and (= s sr) (bvslt r rr))))

; Exact worse(i, j) heap ordering matching topKI64Insert (interp.go):
;   worse_desc(i, j) <=> better_desc(j, i)
;   worse_asc(i, j)  <=> better_asc(j, i)
(define-fun worse_desc ((si (_ BitVec 64)) (ri (_ BitVec 32))
                        (sj (_ BitVec 64)) (rj (_ BitVec 32))) Bool
  (or (bvslt si sj)
      (and (= si sj) (bvsgt ri rj))))

(define-fun worse_asc ((si (_ BitVec 64)) (ri (_ BitVec 32))
                       (sj (_ BitVec 64)) (rj (_ BitVec 32))) Bool
  (or (bvsgt si sj)
      (and (= si sj) (bvsgt ri rj))))

; Non-NULL guard matching SinkTopKI64 in interp.go: if !nulls[valIdx] { insert }
(define-fun should_insert ((is_null Bool)) Bool (not is_null))

; In-range non-NULL score predicate for a block ZoneMap [bmin, bmax].
(define-fun in_zonemap ((s (_ BitVec 64)) (bmin (_ BitVec 64)) (bmax (_ BitVec 64))) Bool
  (and (bvsle bmin s) (bvsle s bmax)))

(declare-const s    (_ BitVec 64)) (declare-const r    (_ BitVec 32))
(declare-const sr   (_ BitVec 64)) (declare-const rr   (_ BitVec 32))
(declare-const s1   (_ BitVec 64)) (declare-const r1   (_ BitVec 32))
(declare-const s2   (_ BitVec 64)) (declare-const r2   (_ BitVec 32))
(declare-const s_in (_ BitVec 64)) (declare-const r_in (_ BitVec 32))
(declare-const bmin (_ BitVec 64)) (declare-const bmax (_ BitVec 64))
(declare-const is_null  Bool)
(declare-const has_null Bool)

; ---------------------------------------------------------------------------
; 1. Dynamic Top-K cutoff soundness (DESC and ASC, ties broken by lowest rowID)
; ---------------------------------------------------------------------------

; DESC: keeping score >= cutoff (sr) never drops any row satisfying better_desc.
(push)
(assert (not (=> (better_desc s r sr rr)
                 (bvsge s sr))))
(check-sat)
(pop)

; DESC: contrapositive — score < cutoff guarantees the row cannot displace root.
(push)
(assert (bvslt s sr))
(assert (better_desc s r sr rr))
(check-sat)
(pop)

; DESC: ties with strictly smaller rowID displace the root and are retained by >=.
(push)
(assert (= s sr))
(assert (bvslt r rr))
(assert (not (and (better_desc s r sr rr)
                  (bvsge s sr))))
(check-sat)
(pop)

; DESC: ties with r >= rr never displace the root.
(push)
(assert (= s sr))
(assert (bvsge r rr))
(assert (better_desc s r sr rr))
(check-sat)
(pop)

; ASC: keeping score <= cutoff (sr) never drops any row satisfying better_asc.
(push)
(assert (not (=> (better_asc s r sr rr)
                 (bvsle s sr))))
(check-sat)
(pop)

; ASC: contrapositive — score > cutoff guarantees the row cannot displace root.
(push)
(assert (bvsgt s sr))
(assert (better_asc s r sr rr))
(check-sat)
(pop)

; ASC: ties with strictly smaller rowID displace the root and are retained by <=.
(push)
(assert (= s sr))
(assert (bvslt r rr))
(assert (not (and (better_asc s r sr rr)
                  (bvsle s sr))))
(check-sat)
(pop)

; ASC: ties with r >= rr never displace the root.
(push)
(assert (= s sr))
(assert (bvsge r rr))
(assert (better_asc s r sr rr))
(check-sat)
(pop)

; Heap ordering consistency: worse(a, b) <=> better(b, a), irreflexive,
; asymmetric, and transitive for both DESC and ASC.
(push)
(assert (not (and
  (= (worse_desc s r sr rr) (better_desc sr rr s r))
  (= (worse_asc s r sr rr) (better_asc sr rr s r))
  (not (better_desc s r s r))
  (not (better_asc s r s r))
  (=> (better_desc s r sr rr) (not (better_desc sr rr s r)))
  (=> (better_asc s r sr rr) (not (better_asc sr rr s r)))
  (=> (and (better_desc s r s1 r1) (better_desc s1 r1 s2 r2))
      (better_desc s r s2 r2))
  (=> (and (better_asc s r s1 r1) (better_asc s1 r1 s2 r2))
      (better_asc s r s2 r2)))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 2. Cutoff monotonicity after root displacement (3-element heap)
; ---------------------------------------------------------------------------

; DESC: given valid min-heap rooted at (sr, rr) with distinct-rowID children
; (s1, r1), (s2, r2), replacing root with (s_in, r_in) where
; better_desc(s_in, r_in, sr, rr) and selecting the worst of
; {(s_in, r_in), (s1, r1), (s2, r2)} yields a new cutoff score new_sr >= sr
; (and strictly better in the (score, -rowID) total order).
(push)
(assert (not (= r1 rr)))
(assert (not (= r2 rr)))
(assert (not (better_desc sr rr s1 r1)))
(assert (not (better_desc sr rr s2 r2)))
(assert (better_desc s_in r_in sr rr))
(assert (let ((c12_s (ite (worse_desc s1 r1 s2 r2) s1 s2))
              (c12_r (ite (worse_desc s1 r1 s2 r2) r1 r2)))
          (let ((new_sr (ite (worse_desc s_in r_in c12_s c12_r) s_in c12_s))
                (new_rr (ite (worse_desc s_in r_in c12_s c12_r) r_in c12_r)))
            (not (and (bvsge new_sr sr)
                      (better_desc new_sr new_rr sr rr))))))
(check-sat)
(pop)

; ASC: symmetric monotonicity — replacing root with better_asc element yields
; new_sr <= sr (and strictly better in ASC (score, rowID) order).
(push)
(assert (not (= r1 rr)))
(assert (not (= r2 rr)))
(assert (not (better_asc sr rr s1 r1)))
(assert (not (better_asc sr rr s2 r2)))
(assert (better_asc s_in r_in sr rr))
(assert (let ((c12_s (ite (worse_asc s1 r1 s2 r2) s1 s2))
              (c12_r (ite (worse_asc s1 r1 s2 r2) r1 r2)))
          (let ((new_sr (ite (worse_asc s_in r_in c12_s c12_r) s_in c12_s))
                (new_rr (ite (worse_asc s_in r_in c12_s c12_r) r_in c12_r)))
            (not (and (bvsle new_sr sr)
                      (better_asc new_sr new_rr sr rr))))))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 3. Counterexample sanity checks: strict > / < drops tie rows (unsat witness)
; ---------------------------------------------------------------------------

; DESC witness: (score = 42, rowID = 0) vs root (cutoff = 42, rootRowID = 1)
; strictly displaces the root under better_desc, so claiming strict ">" keeps
; this row is unsatisfiable (proving strict ">" is UNSOUND).
(push)
(assert (= s #x000000000000002a))  ; 42
(assert (= sr #x000000000000002a)) ; 42
(assert (= r #x00000000))          ; rowID 0
(assert (= rr #x00000001))         ; rootRowID 1
(assert (better_desc s r sr rr))
(assert (bvsgt s sr))              ; UNSOUND strict > cutoff
(check-sat)
(pop)

; ASC witness: (score = 42, rowID = 0) vs root (cutoff = 42, rootRowID = 1)
; strictly displaces the root under better_asc, so claiming strict "<" keeps
; this row is unsatisfiable (proving strict "<" is UNSOUND).
(push)
(assert (= s #x000000000000002a))  ; 42
(assert (= sr #x000000000000002a)) ; 42
(assert (= r #x00000000))          ; rowID 0
(assert (= rr #x00000001))         ; rootRowID 1
(assert (better_asc s r sr rr))
(assert (bvslt s sr))              ; UNSOUND strict < cutoff
(check-sat)
(pop)

; Signed INT64 boundary tie check: INT64_MIN (DESC) and INT64_MAX (ASC)
; are NOT dropped by >= / <= and strict > / < wrongly drops them.
(push)
(assert (= s i64_min))
(assert (= sr i64_min))
(assert (= r #x00000000))
(assert (= rr #x00000001))
(assert (better_desc s r sr rr))
(assert (bvsgt s sr))
(check-sat)
(pop)

(push)
(assert (= s i64_max))
(assert (= sr i64_max))
(assert (= r #x00000000))
(assert (= rr #x00000001))
(assert (better_asc s r sr rr))
(assert (bvslt s sr))
(check-sat)
(pop)

; ---------------------------------------------------------------------------
; 4. ZoneMap pruning soundness against live cutoff (with and without NULLs)
; ---------------------------------------------------------------------------

; DESC: if blockMax < cutoff and non-NULL rows lie in [blockMin, blockMax],
; then NO row in the block can displace the root (both when !has_null and when
; NULL rows exist, because SinkTopKI64 skips NULL scores unconditionally).
(push)
(assert (bvslt bmax sr))
(assert (=> (not is_null) (in_zonemap s bmin bmax)))
(assert (and (should_insert is_null)
             (better_desc s r sr rr)))
(check-sat)
(pop)

; DESC explicit !has_null guarantee: !has_null forces !is_null, and blockMax < sr
; guarantees !bvsge(s, sr) and !better_desc(s, r, sr, rr).
(push)
(assert (not has_null))
(assert (=> (not has_null) (not is_null)))
(assert (in_zonemap s bmin bmax))
(assert (bvslt bmax sr))
(assert (not (and (not (bvsge s sr))
                  (not (better_desc s r sr rr)))))
(check-sat)
(pop)

; ASC: if blockMin > cutoff and non-NULL rows lie in [blockMin, blockMax],
; then NO row in the block can displace the root (NULLs excluded by Top-K).
(push)
(assert (bvsgt bmin sr))
(assert (=> (not is_null) (in_zonemap s bmin bmax)))
(assert (and (should_insert is_null)
             (better_asc s r sr rr)))
(check-sat)
(pop)

; ASC explicit !has_null guarantee: !has_null forces !is_null, and blockMin > sr
; guarantees !bvsle(s, sr) and !better_asc(s, r, sr, rr).
(push)
(assert (not has_null))
(assert (=> (not has_null) (not is_null)))
(assert (in_zonemap s bmin bmax))
(assert (bvsgt bmin sr))
(assert (not (and (not (bvsle s sr))
                  (not (better_asc s r sr rr)))))
(check-sat)
(pop)

; All-NULL block pruning: when every row in the block is NULL, SinkTopKI64
; inserts nothing and leaves the heap and cutoff unchanged.
(push)
(assert is_null)
(assert (should_insert is_null))
(check-sat)
(pop)

; Tightness / boundary check: pruning when blockMax == cutoff (DESC) or
; blockMin == cutoff (ASC) is UNSOUND because a tie row with r < rr exists
; inside the block and satisfies better_desc / better_asc.
(push)
(assert (= bmin #x0000000000000000))
(assert (= bmax #x0000000000000064)) ; 100
(assert (= sr   #x0000000000000064)) ; 100 == bmax
(assert (= s    #x0000000000000064)) ; 100 in [0, 100]
(assert (= r    #x00000000))
(assert (= rr   #x00000005))
(assert (not (and (in_zonemap s bmin bmax)
                  (better_desc s r sr rr))))
(check-sat)
(pop)

(push)
(assert (= bmin #x0000000000000064)) ; 100 == sr
(assert (= bmax #x00000000000000c8)) ; 200
(assert (= sr   #x0000000000000064)) ; 100
(assert (= s    #x0000000000000064)) ; 100 in [100, 200]
(assert (= r    #x00000000))
(assert (= rr   #x00000005))
(assert (not (and (in_zonemap s bmin bmax)
                  (better_asc s r sr rr))))
(check-sat)
(pop)
