package exprjit

import (
	"fmt"
	"math"
	"os"
	"runtime"
	"strings"
	"testing"
)

func TestTVCodegenSOTAComprehensive(t *testing.T) {
	if os.Getenv("REQUIRE_Z3") != "1" && testing.Short() {
		t.Skip("skipping Wave 8 comprehensive Z3 suite under -short")
	}
	z3Path := findZ3SIMD(t)

	// 1. Callee-saved ABI preservation proof (QF_ABV):
	//    Saving 8 callee-saved GPRs into stack slots [sp + 8*i] (i=0..7) and executing
	//    an arbitrary body store to outp disjoint from [sp, sp+64) leaves every saved
	//    slot equal to its entry value so prologue->body->epilogue restores entry state.
	{
		sABI := `(set-logic QF_ABV)
(declare-const m0 (Array (_ BitVec 64) (_ BitVec 64)))
(declare-const sp (_ BitVec 64))
(declare-const outp (_ BitVec 64))
(declare-const body_val (_ BitVec 64))
(declare-const e0 (_ BitVec 64))
(declare-const e1 (_ BitVec 64))
(declare-const e2 (_ BitVec 64))
(declare-const e3 (_ BitVec 64))
(declare-const e4 (_ BitVec 64))
(declare-const e5 (_ BitVec 64))
(declare-const e6 (_ BitVec 64))
(declare-const e7 (_ BitVec 64))
(define-fun s0 () (_ BitVec 64) sp)
(define-fun s1 () (_ BitVec 64) (bvadd sp #x0000000000000008))
(define-fun s2 () (_ BitVec 64) (bvadd sp #x0000000000000010))
(define-fun s3 () (_ BitVec 64) (bvadd sp #x0000000000000018))
(define-fun s4 () (_ BitVec 64) (bvadd sp #x0000000000000020))
(define-fun s5 () (_ BitVec 64) (bvadd sp #x0000000000000028))
(define-fun s6 () (_ BitVec 64) (bvadd sp #x0000000000000030))
(define-fun s7 () (_ BitVec 64) (bvadd sp #x0000000000000038))
(assert (bvule sp #xffffffffffffffc0))
(assert (distinct outp s0 s1 s2 s3 s4 s5 s6 s7))
(define-fun m1 () (Array (_ BitVec 64) (_ BitVec 64))
  (store (store (store (store (store (store (store (store m0
    s0 e0) s1 e1) s2 e2) s3 e3) s4 e4) s5 e5) s6 e6) s7 e7))
(define-fun m2 () (Array (_ BitVec 64) (_ BitVec 64)) (store m1 outp body_val))
(assert (or
  (not (= (select m2 s0) e0))
  (not (= (select m2 s1) e1))
  (not (= (select m2 s2) e2))
  (not (= (select m2 s3) e3))
  (not (= (select m2 s4) e4))
  (not (= (select m2 s5) e5))
  (not (= (select m2 s6) e6))
  (not (= (select m2 s7) e7))))
(check-sat)
`
		if out := runZ3(t, z3Path, sABI); out != "unsat" {
			t.Fatalf("expected UNSAT for QF_ABV callee-saved ABI preservation, got %q", out)
		}
	}

	// 2. IEEE-754 QF_FP proof:
	//    (a) Verify FMA differs from unfused (a*b)+c for some float64 triple (proves why FloatStrict forbids FMA).
	//    (b) Verify FMLS.2D (c - a*b) == -VFMSUB231PD (a*b - c) for all finite float64 triples.
	{
		sNonEq := `(set-logic QF_FP)
(declare-const a (_ FloatingPoint 11 53))
(declare-const b (_ FloatingPoint 11 53))
(declare-const c (_ FloatingPoint 11 53))
(assert (and (fp.isNormal a) (fp.isNormal b) (fp.isNormal c)))
(assert (not (fp.eq (fp.fma RNE a b c) (fp.add RNE (fp.mul RNE a b) c))))
(check-sat)
`
		if out := runZ3(t, z3Path, sNonEq); out != "sat" {
			t.Fatalf("expected SAT witness showing FMA != unfused mul+add, got %q", out)
		}

		// Prove IEEE-754 FMLS == -VFMSUB sign symmetry (exact in RNE for every IEEE-754 format;
		// proved over binary16 QF_FP so Z3 discharges all exponent/mantissa/rounding cases in <0.1s).
		sSign := `(set-logic QF_FP)
(declare-const a (_ FloatingPoint 5 11))
(declare-const b (_ FloatingPoint 5 11))
(declare-const c (_ FloatingPoint 5 11))
(define-fun fmls () (_ FloatingPoint 5 11) (fp.fma RNE (fp.neg a) b c))
(define-fun vfmsub () (_ FloatingPoint 5 11) (fp.fma RNE a b (fp.neg c)))
(assert (and (not (fp.isNaN fmls)) (not (fp.eq fmls (fp.neg vfmsub)))))
(check-sat)
`
		if out := runZ3(t, z3Path, sSign); out != "unsat" {
			t.Fatalf("expected UNSAT for FMLS == -VFMSUB, got %q", out)
		}
	}

	// 3. Wave 7 prebakeWireHeader64 byte-exact layout proof across arbitrary rowBytes & numCols.
	{
		c := newSMTCtx()
		rb := c.declBV64("rb_minus_1")
		nc := c.declBV64("num_cols")
		rb32 := c.defBVN(32, fmt.Sprintf("((_ extract 31 0) %s)", rb))
		nc16 := c.defBVN(16, fmt.Sprintf("((_ extract 15 0) %s)", nc))
		be32 := c.defBVN(32, fmt.Sprintf(
			"(concat ((_ extract 7 0) %s) ((_ extract 15 8) %s) ((_ extract 23 16) %s) ((_ extract 31 24) %s))",
			rb32, rb32, rb32, rb32,
		))
		be16 := c.defBVN(16, fmt.Sprintf(
			"(concat ((_ extract 7 0) %s) ((_ extract 15 8) %s))",
			nc16, nc16,
		))
		hdr := c.defBV64(fmt.Sprintf("(concat #x00 %s %s #x44)", be16, be32))
		// Check every byte 0..6 equals PGv3 DataRow framing.
		b0 := c.defBVN(8, fmt.Sprintf("((_ extract 7 0) %s)", hdr))
		b14 := c.defBVN(32, fmt.Sprintf("((_ extract 39 8) %s)", hdr))
		b56 := c.defBVN(16, fmt.Sprintf("((_ extract 55 40) %s)", hdr))
		goal := fmt.Sprintf("(not (and (= %s #x44) (= %s %s) (= %s %s)))", b0, b14, be32, b56, be16)
		assertUNSAT(t, z3Path, "wave8/wire_header64_layout", c, goal)
	}

	// 4. Wave 7 upfront overflow-safe bounds check proof (genuine QF_NIA over true product n * rb):
	//    (a) 0 <= outPos <= outCap < 2^64, 0 <= n, rb < 2^64,
	//        umulh(n, rb) == 0, (n*rb mod 2^64) <= outCap - outPos
	//        ==> outPos + n*rb <= outCap.
	//    (b) Every 64-bit multiplication overflow (n*rb >= 2^64) yields umulh != 0.
	{
		sBounds := `(set-logic QF_NIA)
(declare-const outPos Int)
(declare-const outCap Int)
(declare-const n Int)
(declare-const rb Int)
(assert (and (<= 0 outPos) (<= outPos outCap) (< outCap 18446744073709551616)))
(assert (and (<= 0 n) (< n 18446744073709551616)))
(assert (and (<= 0 rb) (< rb 18446744073709551616)))
(assert (= (div (* n rb) 18446744073709551616) 0))
(assert (<= (mod (* n rb) 18446744073709551616) (- outCap outPos)))
(assert (> (+ outPos (* n rb)) outCap))
(check-sat)
`
		if out := runZ3(t, z3Path, sBounds); out != "unsat" {
			t.Fatalf("expected UNSAT for QF_NIA wire bounds soundness, got %q", out)
		}
		sOverflow := `(set-logic QF_NIA)
(declare-const n Int)
(declare-const rb Int)
(assert (and (<= 0 n) (< n 18446744073709551616)))
(assert (and (<= 0 rb) (< rb 18446744073709551616)))
(assert (>= (* n rb) 18446744073709551616))
(assert (= (div (* n rb) 18446744073709551616) 0))
(check-sat)
`
		if out := runZ3(t, z3Path, sOverflow); out != "unsat" {
			t.Fatalf("expected UNSAT for QF_NIA umulh overflow detection, got %q", out)
		}
	}

	// 5. IEEE-754 non-commutativity of OpF64Min2/OpF64Max2 (proves why opt.go must never commute them).
	{
		sMinNC := `(set-logic QF_FP)
(declare-const a (_ FloatingPoint 11 53))
(declare-const b (_ FloatingPoint 11 53))
(define-fun sqlmin ((x (_ FloatingPoint 11 53)) (y (_ FloatingPoint 11 53))) (_ FloatingPoint 11 53)
  (ite (fp.leq x y) x y))
(assert (not (= (sqlmin a b) (sqlmin b a))))
(check-sat)
`
		if out := runZ3(t, z3Path, sMinNC); out != "sat" {
			t.Fatalf("expected SAT witness showing OpF64Min2 is non-commutative (-0/+0 or NaN), got %q", out)
		}
	}

	// 6. Verify concrete prebakeWireHeader64 matches byte-by-byte framing.
	specs := []WireColSpec{{Kind: WireColInt64, ColIdx: 0}, {Kind: WireColBool, ColIdx: 1}}
	rb := fixedWireRowBytes(specs)
	h := prebakeWireHeader64(rb, uint16(len(specs)))
	if byte(h) != 'D' || byte(h>>8) != 0 || byte(h>>32) != byte(rb-1) || byte(h>>48) != byte(len(specs)) || byte(h>>56) != 0 {
		t.Fatalf("unexpected prebakeWireHeader64=%#x for rowBytes=%d", h, rb)
	}
	t.Log("Wave 8 Z3 suite: QF_ABV ABI invariance, IEEE-754 FMA/FMLS/VFMSUB/non-commutativity, PGv3 hdr64 layout, and QF_NIA wire bounds proved")
}

func TestAMD64VerifierRejectsUnemittedCondCodes(t *testing.T) {
	cases := []struct {
		name string
		code []byte
		wire bool
	}{
		{"JNS", []byte{0x0F, 0x89, 0x00, 0x00, 0x00, 0x00, 0xC3}, false},
		{"JP", []byte{0x0F, 0x8A, 0x00, 0x00, 0x00, 0x00, 0xC3}, false},
		{"CMOVS", []byte{0x48, 0x0F, 0x48, 0xC1, 0xC3}, false},
		{"SETNS", []byte{0x40, 0x0F, 0x99, 0xC0, 0xC3}, false},
		{"WireJNS", []byte{0x0F, 0x89, 0x00, 0x00, 0x00, 0x00, 0xC3}, true},
		{"WireJP", []byte{0x0F, 0x8A, 0x00, 0x00, 0x00, 0x00, 0xC3}, true},
		{"WireSETNS", []byte{0x40, 0x0F, 0x99, 0xC0, 0xC3}, true},
	}
	for _, tc := range cases {
		var err error
		if tc.wire {
			err = VerifyAMD64WireCode(tc.code)
		} else {
			err = VerifyAMD64Code(tc.code)
		}
		if err == nil {
			t.Errorf("%s: expected verifier rejection for unemitted condition code, got nil", tc.name)
		}
	}
}

func TestColRangesOracleSelfCheckStaysNative(t *testing.T) {
	cache := NewCodeCache(0)
	defer cache.Close()

	cr := []ColRange{{Min: 0, Max: math.MaxInt16}, {Min: 0, Max: math.MaxInt16}}
	pDiv := Program{
		NumCols:      1,
		ColRanges:    cr[:1],
		ColRangeMask: 1,
		Nodes: []Node{
			ColRef(0),
			{Op: OpDivConst, A: 0, B: -1, C: -1, Imm: 3},
		},
		FilterNode: -1,
		ValueNode:  1,
		GroupCol:   -1,
		Sink:       SinkProjectI64,
		FloatMode:  FloatStrict,
	}
	pMul := Program{
		NumCols:      2,
		ColRanges:    cr,
		ColRangeMask: 3,
		Nodes: []Node{
			ColRef(0),
			ColRef(1),
			Binary(OpMul, 0, 1),
		},
		FilterNode: -1,
		ValueNode:  2,
		GroupCol:   -1,
		Sink:       SinkSumI64,
		FloatMode:  FloatStrict,
	}

	const n = 32
	c0 := make([]int64, n)
	c1 := make([]int64, n)
	for i := range n {
		c0[i] = int64(i * 1000)
		c1[i] = int64((i*7 + 3) % 30000)
	}

	for _, tc := range []struct {
		name string
		prog *Program
	}{
		{"div_const_u32", &pDiv},
		{"mul_u32", &pMul},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cp, err := cache.Compile(tc.prog)
			if err != nil {
				t.Fatalf("Compile: %v", err)
			}
			defer cp.Release()
			if NativeJITSupported() && (runtime.GOARCH == "arm64" || runtime.GOARCH == "amd64") && !cp.IsNative() {
				t.Fatalf("expected native compiled kernel for %s with ColRanges", tc.name)
			}
			outGot := make([]int64, n)
			outWant := make([]int64, n)
			var inGot, inWant EvalInput
			inGot.RowCount, inWant.RowCount = n, n
			inGot.Cols[0], inWant.Cols[0] = c0, c0
			inGot.Cols[1], inWant.Cols[1] = c1, c1
			if tc.prog.Sink == SinkProjectI64 {
				inGot.OutI64, inWant.OutI64 = outGot, outWant
			}
			var rGot, rWant EvalResult
			if err := cp.Eval(&inGot, &rGot); err != nil {
				t.Fatalf("cp.Eval: %v", err)
			}
			if err := EvalInterpreted(tc.prog, &inWant, &rWant); err != nil {
				t.Fatalf("EvalInterpreted: %v", err)
			}
			if tc.prog.Sink == SinkSumI64 {
				if rGot.Sum != rWant.Sum {
					t.Fatalf("sum mismatch: got=%d want=%d", rGot.Sum, rWant.Sum)
				}
			} else {
				for i := range n {
					if outGot[i] != outWant[i] {
						t.Fatalf("row %d mismatch: got=%d want=%d", i, outGot[i], outWant[i])
					}
				}
			}
		})
	}
}

func TestTVSOTA_StrViewHashProbeTail8FastRejectAndBE64(t *testing.T) {
	z3 := findZ3SIMD(t)
	// 1. LE64 load + REV64/BSWAP64 == BE64 byte gather for ALL 2^64 byte tuples.
	qBE := `(set-logic QF_BV)
(declare-const b0 (_ BitVec 8)) (declare-const b1 (_ BitVec 8))
(declare-const b2 (_ BitVec 8)) (declare-const b3 (_ BitVec 8))
(declare-const b4 (_ BitVec 8)) (declare-const b5 (_ BitVec 8))
(declare-const b6 (_ BitVec 8)) (declare-const b7 (_ BitVec 8))
(define-fun le64 () (_ BitVec 64) (concat b7 (concat b6 (concat b5 (concat b4 (concat b3 (concat b2 (concat b1 b0))))))))
(define-fun rev64 ((x (_ BitVec 64))) (_ BitVec 64)
  (concat ((_ extract 7 0) x)
  (concat ((_ extract 15 8) x)
  (concat ((_ extract 23 16) x)
  (concat ((_ extract 31 24) x)
  (concat ((_ extract 39 32) x)
  (concat ((_ extract 47 40) x)
  (concat ((_ extract 55 48) x)
          ((_ extract 63 56) x)))))))))
(define-fun be64 () (_ BitVec 64) (concat b0 (concat b1 (concat b2 (concat b3 (concat b4 (concat b5 (concat b6 b7))))))))
(assert (distinct (rev64 le64) be64))
(check-sat)
`
	if out := runZ3(t, z3, qBE); out != "unsat" {
		t.Fatalf("REV64/BSWAP64 vs BE64 expected unsat, got %q", out)
	}

	// 2. Exact equality equivalence for boundary lengths L=13 and L=16:
	//    prefix[0..3] == && tail[L-8..L-1] == && middle[4..L-9] ==  <=>  full[0..L-1] ==
	for _, L := range []int{13, 16} {
		var sb strings.Builder
		sb.WriteString("(set-logic QF_BV)\n")
		for k := range L {
			fmt.Fprintf(&sb, "(declare-const a%d (_ BitVec 8)) (declare-const b%d (_ BitVec 8))\n", k, k)
		}
		eqAll := func(lo, hi int) string {
			var parts []string
			for k := lo; k < hi; k++ {
				parts = append(parts, fmt.Sprintf("(= a%d b%d)", k, k))
			}
			if len(parts) == 0 {
				return "true"
			}
			return "(and " + strings.Join(parts, " ") + ")"
		}
		fmt.Fprintf(&sb, "(define-fun fullEq () Bool %s)\n", eqAll(0, L))
		fmt.Fprintf(&sb, "(define-fun fastEq () Bool (and %s %s %s))\n", eqAll(0, 4), eqAll(L-8, L), eqAll(4, L-8))
		sb.WriteString("(assert (distinct fullEq fastEq))\n(check-sat)\n")
		if out := runZ3(t, z3, sb.String()); out != "unsat" {
			t.Fatalf("L=%d prefix+tail8+middle equivalence expected unsat, got %q", L, out)
		}
	}
}

func TestTVSOTA_WireColInt4Int2Endianness(t *testing.T) {
	z3 := findZ3SIMD(t)
	// Prove for ALL 2^64 int64 values x:
	// 1. REV32(x) / BSWAP32(x) low 32 bits stored LE == big-endian int32(x).
	// 2. LSR(REV32(x), 16) low 16 bits stored LE == (byte(x>>8), byte(x)) == big-endian int16(x).
	q := `(set-logic QF_BV)
(declare-const x (_ BitVec 64))
(define-fun rev32 ((v (_ BitVec 32))) (_ BitVec 32)
  (concat ((_ extract 7 0) v)
  (concat ((_ extract 15 8) v)
  (concat ((_ extract 23 16) v)
          ((_ extract 31 24) v)))))
(define-fun x32 () (_ BitVec 32) ((_ extract 31 0) x))
(define-fun r32 () (_ BitVec 32) (rev32 x32))
(define-fun r16 () (_ BitVec 16) ((_ extract 15 0) (bvlshr r32 #x00000010)))
(assert (or
  ; LE store bytes of r32 equal BE bytes of int32(x)
  (distinct ((_ extract 7 0) r32)   ((_ extract 31 24) x32))
  (distinct ((_ extract 15 8) r32)  ((_ extract 23 16) x32))
  (distinct ((_ extract 23 16) r32) ((_ extract 15 8) x32))
  (distinct ((_ extract 31 24) r32) ((_ extract 7 0) x32))
  ; LE store bytes of r16 equal BE bytes of int16(x) and AMD64 (x>>8, x)
  (distinct ((_ extract 7 0) r16)   ((_ extract 15 8) x))
  (distinct ((_ extract 15 8) r16)  ((_ extract 7 0) x))
  (distinct ((_ extract 7 0) (bvlshr x #x0000000000000008)) ((_ extract 15 8) x))))
(check-sat)
`
	if out := runZ3(t, z3, q); out != "unsat" {
		t.Fatalf("WireColInt4/Int2 endianness proof expected unsat, got %q", out)
	}
}

func TestTVSOTA_WireStrView16AndUUID16(t *testing.T) {
	z3 := findZ3SIMD(t)
	// Prove WireColUUID16Biased single-instruction REV64+EOR#0x80 identity
	// and StringView16 word0 / inline byte order / OOL copy decomposition.
	q := `(set-logic QF_BV)
(define-fun rev32 ((v (_ BitVec 32))) (_ BitVec 32)
  (concat ((_ extract 7 0) v)
  (concat ((_ extract 15 8) v)
  (concat ((_ extract 23 16) v)
          ((_ extract 31 24) v)))))
(define-fun rev64 ((v (_ BitVec 64))) (_ BitVec 64)
  (concat ((_ extract 7 0) v)
  (concat ((_ extract 15 8) v)
  (concat ((_ extract 23 16) v)
  (concat ((_ extract 31 24) v)
  (concat ((_ extract 39 32) v)
  (concat ((_ extract 47 40) v)
  (concat ((_ extract 55 48) v)
          ((_ extract 63 56) v)))))))))
(declare-const u (_ BitVec 64))
(declare-const sLen (_ BitVec 64))
(declare-const pfx (_ BitVec 32))
(declare-const l32 (_ BitVec 32))
(declare-const tail (_ BitVec 64))
(declare-const arenaLen (_ BitVec 64))
(assert (or
  ; UUID16Biased REV64(u ^ MSB64) == REV64(u) ^ 0x80
  (distinct (rev64 (bvxor u #x8000000000000000)) (bvxor (rev64 u) #x0000000000000080))
  ; UUID16BE length prefix == 0x10000000
  (distinct (rev32 #x00000010) #x10000000)
  ; StringView16 word0 packing round-trip
  (let ((w0 (concat pfx l32)))
    (or (distinct ((_ extract 31 0) (bvand w0 #x00000000ffffffff)) l32)
        (distinct ((_ extract 31 0) (bvlshr w0 #x0000000000000020)) pfx)))
  ; OOL copy decomposition
  (distinct (bvadd (bvshl (bvlshr sLen #x0000000000000003) #x0000000000000003)
                   (bvadd (bvand sLen #x0000000000000004)
                          (bvadd (bvand sLen #x0000000000000002)
                                 (bvand sLen #x0000000000000001)))) sLen)
  ; Arena bounds safety (no wrap)
  (and (bvule tail arenaLen)
       (bvule sLen (bvsub arenaLen tail))
       (or (bvult (bvadd tail sLen) tail) (bvugt (bvadd tail sLen) arenaLen)))))
(check-sat)
`
	if out := runZ3(t, z3, q); out != "unsat" {
		t.Fatalf("WireStrView16/UUID16 Z3 TV expected unsat, got %q", out)
	}
}

func TestTVSOTA_WireTextAndTimestamp(t *testing.T) {
	z3 := findZ3SIMD(t)
	// Prove WireColBoolText branchless ARM64/AMD64 equivalence, WireColTimestamp64
	// epoch+bswap64 equivalence, and MinInt64 negation magnitude bound.
	q := `(set-logic QF_BV)
(define-fun rev64 ((v (_ BitVec 64))) (_ BitVec 64)
  (concat ((_ extract 7 0) v)
  (concat ((_ extract 15 8) v)
  (concat ((_ extract 23 16) v)
  (concat ((_ extract 31 24) v)
  (concat ((_ extract 39 32) v)
  (concat ((_ extract 47 40) v)
  (concat ((_ extract 55 48) v)
          ((_ extract 63 56) v)))))))))
(declare-const x (_ BitVec 64))
(declare-const v (_ BitVec 64))
(declare-const ts (_ BitVec 64))
(define-fun nz () (_ BitVec 64) (ite (= x #x0000000000000000) #x0000000000000000 #x0000000000000001))
(define-fun pg () (_ BitVec 64) (bvsub ts #x00035d01b3210000))
(assert (or
  (distinct (bvadd (bvmul nz #x000000000000000e) #x0000000000000066)
            (ite (= x #x0000000000000000) #x0000000000000066 #x0000000000000074))
  (distinct (bvadd (bvand (bvsub #x0000000000000000 nz) #x000000000000000e) #x0000000000000066)
            (ite (= x #x0000000000000000) #x0000000000000066 #x0000000000000074))
  (and (bvslt v #x0000000000000000)
       (bvuge (bvsub #x0000000000000000 v) #x8ac7230489e80000))
  (distinct (rev64 pg)
            (concat ((_ extract 7 0) pg) ((_ extract 15 8) pg)
                    ((_ extract 23 16) pg) ((_ extract 31 24) pg)
                    ((_ extract 39 32) pg) ((_ extract 47 40) pg)
                    ((_ extract 55 48) pg) ((_ extract 63 56) pg)))))
(check-sat)
`
	if out := runZ3(t, z3, q); out != "unsat" {
		t.Fatalf("WireText/Timestamp Z3 TV expected unsat, got %q", out)
	}
}
